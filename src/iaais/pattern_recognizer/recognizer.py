"""DBSCAN discovery, isolation-forest novelty scores, and PCA inspection."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from uuid import uuid4

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from ..classifier.preprocessing import CONTEXT_FEATURES, EXCLUDED_FEATURES
from .audit import audit_flagging
from .models import (
    ClusterProfile,
    FlaggingAudit,
    PatternDeploymentReport,
    PatternResult,
    PatternWindow,
)

# Five feature families; cross-axis correlation contributes three values.
DEFAULT_FEATURES = (
    "gyroscope_magnitude_rms",
    "gyroscope_dominant_frequency_hz",
    "gyroscope_autocorrelation_peak",
    "accelerometer_magnitude_variance",
    "gyroscope_correlation_xy",
    "gyroscope_correlation_xz",
    "gyroscope_correlation_yz",
)
AUDIT_DIMENSIONS = frozenset({"age", "gender", "race_ethnicity", "disability"})
FORBIDDEN_FEATURES = EXCLUDED_FEATURES | {
    "race_ethnicity",
    "disability",
    "adaptive_movement",
    "income",
}


def feature_fingerprint(
    features: Mapping[str, object], names: Sequence[str]
) -> str | None:
    """Bind a result to the actual selected numeric inputs, not just a window ID."""
    values = []
    for name in names:
        value = features.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
        ):
            return None
        values.append((name, float(value)))
    return hashlib.sha256(
        json.dumps(values, separators=(",", ":")).encode()
    ).hexdigest()


class PatternRecognizer:
    """One normality baseline per supported sensor/placement and feature version.

    No exercise label is supplied to either estimator. Clustering is exploratory;
    DBSCAN noise is not an anomaly decision. Scores are negative score_samples,
    so larger values are more unusual. They are never probabilities.
    """

    def __init__(
        self,
        *,
        sensor_profile: str,
        feature_version: str = "inertial_milestone6",
        feature_names: Sequence[str] = DEFAULT_FEATURES,
        eps: float = 0.8,
        min_samples: int = 5,
        n_estimators: int = 200,
        max_windows_per_participant: int = 100,
        max_windows_per_session: int = 50,
        random_state: int = 0,
    ) -> None:
        for name, value in (
            ("sensor_profile", sensor_profile),
            ("feature_version", feature_version),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if isinstance(eps, bool) or not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        for name, value in (
            ("min_samples", min_samples),
            ("n_estimators", n_estimators),
            ("max_windows_per_participant", max_windows_per_participant),
            ("max_windows_per_session", max_windows_per_session),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(feature_names, str):
            raise ValueError("feature_names must be a sequence of predictor names")
        names = tuple(feature_names)
        if (
            not names
            or len(set(names)) != len(names)
            or any(not isinstance(name, str) or not name.strip() for name in names)
        ):
            raise ValueError("feature_names must contain distinct nonempty names")
        if any(
            name.strip().lower().replace("-", "_") in FORBIDDEN_FEATURES
            for name in names
        ):
            raise ValueError(
                "Demographic, proxy, and context fields cannot be predictors"
            )
        self.sensor_profile, self.feature_version = sensor_profile, feature_version
        self.feature_names_ = names
        self.eps, self.min_samples = float(eps), min_samples
        self.n_estimators, self.random_state = n_estimators, random_state
        self.max_windows_per_participant = max_windows_per_participant
        self.max_windows_per_session = max_windows_per_session
        self._scaler = self._detector = self._clusters = self._pca = None
        self._core_points = np.empty((0, len(names)))
        self._core_labels = np.empty(0, dtype=int)
        self._training_people = self._training_sessions = self._training_entities = (
            frozenset()
        )
        self._calibration_people = self._calibration_sessions = (
            self._calibration_entities
        ) = frozenset()
        self._test_people = self._test_sessions = self._test_entities = frozenset()
        self._evaluated_cohorts = ({}, {}, {})
        self.model_version = self.baseline_id = ""
        self.threshold = self.threshold_version = None
        self.cluster_profiles: tuple[ClusterProfile, ...] = ()
        self.reference_windows: tuple[PatternWindow, ...] = ()
        self.fit_summary: dict[str, int] = {}
        self.explained_variance_ratio_: tuple[float, ...] = ()
        self.projection_loadings_: tuple[tuple[float, ...], ...] = ()
        self._deployment_report = None
        self._required_subgroups: dict[str, tuple[str, ...]] = {}

    def _quality_reasons(self, window: PatternWindow) -> tuple[str, ...]:
        forbidden = {
            name
            for name in window.features
            if name.strip().lower().replace("-", "_")
            in FORBIDDEN_FEATURES - CONTEXT_FEATURES
        }
        if forbidden:
            raise ValueError(
                f"Protected or proxy fields belong in audit metadata: {sorted(forbidden)}"
            )
        reasons = []
        if window.context.sensor_profile != self.sensor_profile:
            reasons.append("unsupported_sensor_profile")
        if window.feature_version != self.feature_version:
            reasons.append("unsupported_feature_version")
        if window.context.age is None:
            reasons.append("age_not_declared")
        elif window.context.age < 18:
            reasons.append("minor")
        else:
            age_group = (
                "18-39"
                if window.context.age < 40
                else "40-64"
                if window.context.age < 65
                else "65+"
            )
            if window.context.subgroups.get("age") not in (None, age_group):
                reasons.append("conflicting_age_group")
        if window.context.missing_sample_fraction > 0.10:
            reasons.append("excessive_missing_samples")
        reasons.extend(f"quality:{flag}" for flag in window.context.quality_flags)
        if feature_fingerprint(window.features, self.feature_names_) is None:
            reasons.append("unscorable_features")
        return tuple(reasons)

    @staticmethod
    def _check_rows(windows: Iterable[PatternWindow]) -> tuple[PatternWindow, ...]:
        rows = tuple(windows)
        if not rows or any(not isinstance(row, PatternWindow) for row in rows):
            raise ValueError("Supply nonempty PatternWindow records")
        if len({w.entity_id for w in rows}) != len(rows):
            raise ValueError("Window IDs must be unique")
        session_owners = {}
        for row in rows:
            owner = session_owners.setdefault(row.session_id, row.participant_id)
            if owner != row.participant_id:
                raise ValueError("A session cannot belong to different participants")
        return rows

    def _reference_sample(
        self, rows: Sequence[PatternWindow]
    ) -> tuple[PatternWindow, ...]:
        by_session = defaultdict(list)
        for row in rows:
            by_session[row.session_id].append(row)
        by_person = defaultdict(list)
        rng = np.random.default_rng(self.random_state)
        for session in sorted(by_session):
            end = -math.inf
            nonoverlapping = []
            for row in sorted(
                by_session[session], key=lambda w: (w.interval, repr(w.entity_id))
            ):
                if row.interval[0] >= end:
                    nonoverlapping.append(row)
                    end = row.interval[1]
            if len(nonoverlapping) > self.max_windows_per_session:
                indices = sorted(
                    rng.choice(
                        len(nonoverlapping), self.max_windows_per_session, replace=False
                    )
                )
                nonoverlapping = [nonoverlapping[i] for i in indices]
            by_person[nonoverlapping[0].participant_id].extend(nonoverlapping)
        selected = []
        for person in sorted(by_person):
            values = by_person[person]
            if len(values) > self.max_windows_per_participant:
                indices = sorted(
                    rng.choice(
                        len(values), self.max_windows_per_participant, replace=False
                    )
                )
                values = [values[i] for i in indices]
            selected.extend(values)
        return tuple(selected)

    def _matrix(self, rows: Sequence[PatternWindow]) -> np.ndarray:
        return np.asarray(
            [[float(w.features[n]) for n in self.feature_names_] for w in rows]
        )

    def fit(self, windows: Iterable[PatternWindow]) -> PatternRecognizer:
        """Fit only reviewed legitimate reference windows, without class labels."""
        rows = self._check_rows(windows)
        if any(w.reviewed_normal is not True or w.context.force_review for w in rows):
            raise ValueError(
                "Baseline windows require reviewed_normal=True and no pending human review"
            )
        for row in rows:
            reasons = self._quality_reasons(row)
            if reasons:
                raise ValueError(
                    f"Baseline window {row.entity_id!r} is ineligible: {reasons}"
                )
        selected = self._reference_sample(rows)
        if (
            len(selected) < max(2, self.min_samples)
            or len({w.participant_id for w in selected}) < 2
        ):
            raise ValueError(
                "Baseline needs enough independent windows from at least two participants"
            )
        scaler = RobustScaler()
        matrix = scaler.fit_transform(self._matrix(selected))
        clusters = DBSCAN(eps=self.eps, min_samples=self.min_samples).fit(matrix)
        detector = IsolationForest(
            n_estimators=self.n_estimators,
            contamination="auto",
            random_state=self.random_state,
            n_jobs=1,
        ).fit(matrix)
        pca = None
        if np.any(np.ptp(matrix, axis=0) > 0):
            pca = PCA(n_components=min(2, len(self.feature_names_))).fit(matrix)
        profiles = []
        original = self._matrix(selected)
        for label in sorted(set(clusters.labels_) - {-1}):
            members = np.flatnonzero(clusters.labels_ == label)
            subset = original[members]
            profiles.append(
                ClusterProfile(
                    int(label),
                    len(members),
                    len({selected[i].participant_id for i in members}),
                    dict(
                        zip(self.feature_names_, map(float, np.median(subset, axis=0)))
                    ),
                    dict(
                        zip(
                            self.feature_names_,
                            map(
                                float,
                                np.quantile(subset, 0.75, axis=0)
                                - np.quantile(subset, 0.25, axis=0),
                            ),
                        )
                    ),
                )
            )
        self._scaler, self._clusters, self._detector, self._pca = (
            scaler,
            clusters,
            detector,
            pca,
        )
        self._core_points = matrix[clusters.core_sample_indices_].copy()
        self._core_labels = clusters.labels_[clusters.core_sample_indices_].copy()
        self.cluster_profiles, self.reference_windows = tuple(profiles), selected
        self._training_people = frozenset(w.participant_id for w in rows)
        self._training_sessions = frozenset(w.session_id for w in rows)
        self._training_entities = frozenset(w.entity_id for w in rows)
        self._calibration_people = self._calibration_sessions = (
            self._calibration_entities
        ) = frozenset()
        self.model_version, self.baseline_id = uuid4().hex, uuid4().hex
        self.threshold = self.threshold_version = None
        self._deployment_report, self._required_subgroups = None, {}
        self.fit_summary = {
            "supplied_windows": len(rows),
            "reference_windows": len(selected),
            "reference_participants": len(self._training_people),
            "cluster_count": len(profiles),
            "noise_windows": int(np.sum(clusters.labels_ == -1)),
        }
        self.explained_variance_ratio_ = (
            tuple(map(float, pca.explained_variance_ratio_)) if pca else ()
        )
        self.projection_loadings_ = (
            tuple(tuple(map(float, row)) for row in pca.components_) if pca else ()
        )
        return self

    def _holdout(self, windows, *, calibration=False):
        self._require_fitted()
        rows = self._check_rows(windows)
        cohorts = [
            (self._training_people, self._training_sessions, self._training_entities)
        ]
        cohorts.append(
            (self._test_people, self._test_sessions, self._test_entities)
            if calibration
            else (
                self._calibration_people,
                self._calibration_sessions,
                self._calibration_entities,
            )
        )
        for people, sessions, entities in cohorts:
            if people.intersection(w.participant_id for w in rows):
                raise ValueError(
                    "Holdout shares participants with fitting or calibration/test data"
                )
            if sessions.intersection(
                w.session_id for w in rows
            ) or entities.intersection(w.entity_id for w in rows):
                raise ValueError(
                    "Holdout shares sessions or windows with fitting or calibration/test data"
                )
        if not calibration:
            current_version = (self.model_version, self.threshold_version)
            for field, ledger in zip(
                ("participant_id", "session_id", "entity_id"), self._evaluated_cohorts
            ):
                if any(
                    getattr(row, field) in ledger
                    and ledger[getattr(row, field)] != current_version
                    for row in rows
                ):
                    raise ValueError(
                        "Fresh test participants, sessions, and windows are required after refit or recalibration"
                    )
        return rows

    def calibrate(
        self, windows: Iterable[PatternWindow], *, target_false_flag_rate: float = 0.05
    ) -> PatternRecognizer:
        """Set a threshold on independent legitimate validation participants."""
        if (
            isinstance(target_false_flag_rate, bool)
            or not math.isfinite(target_false_flag_rate)
            or not 0 < target_false_flag_rate < 0.5
        ):
            raise ValueError("target_false_flag_rate must be between zero and 0.5")
        rows = self._holdout(windows, calibration=True)
        if any(
            w.reviewed_normal is not True
            or self._quality_reasons(w)
            or w.context.force_review
            for w in rows
        ):
            raise ValueError("Calibration needs reviewed legitimate, scorable windows")
        selected = self._reference_sample(rows)
        if len({w.participant_id for w in selected}) < 2:
            raise ValueError("Calibration needs at least two independent participants")
        scores = -self._detector.score_samples(
            self._scaler.transform(self._matrix(selected))
        )
        self.threshold = float(
            np.quantile(scores, 1 - target_false_flag_rate, method="higher")
        )
        self.threshold_version = uuid4().hex
        self._calibration_people = frozenset(w.participant_id for w in rows)
        self._calibration_sessions = frozenset(w.session_id for w in rows)
        self._calibration_entities = frozenset(w.entity_id for w in rows)
        self._deployment_report, self._required_subgroups = None, {}
        return self

    def recognize(self, window: PatternWindow) -> PatternResult:
        """Apply the frozen reference model; never refit clustering at inference."""
        self._require_fitted()
        reasons = list(self._quality_reasons(window))
        score, label, projection, flagged = None, None, (), None
        if not reasons:
            matrix = self._scaler.transform(self._matrix((window,)))
            score = float(-self._detector.score_samples(matrix)[0])
            if self.threshold is not None:
                flagged = score > self.threshold
            if len(self._core_points):
                distances = np.linalg.norm(self._core_points - matrix[0], axis=1)
                labels = set(self._core_labels[distances <= self.eps])
                if len(labels) == 1:
                    label = int(next(iter(labels)))
            projection = (
                tuple(map(float, self._pca.transform(matrix)[0])) if self._pca else ()
            )
        if flagged:
            reasons.append("anomaly_detected")
        if self.threshold is None:
            reasons.append("threshold_not_calibrated")
        approved = (
            self._deployment_report is not None and self._deployment_report.approved
        )
        if not approved:
            reasons.append("deployment_not_validated")
        for dimension, categories in self._required_subgroups.items():
            if window.context.subgroups.get(dimension) not in categories:
                reasons.append(f"unvalidated_subgroup:{dimension}")
        if window.context.force_review:
            reasons.append("human_review_requested")
        return PatternResult(
            entity_id=window.entity_id,
            observation_id=uuid4().hex,
            model_version=self.model_version,
            baseline_id=self.baseline_id,
            feature_version=self.feature_version,
            feature_names=self.feature_names_,
            context=window.context,
            interval=window.interval,
            session_id=window.session_id,
            feature_fingerprint=feature_fingerprint(
                window.features, self.feature_names_
            ),
            score=score,
            threshold=self.threshold,
            threshold_version=self.threshold_version,
            anomaly_flag=flagged,
            cluster_id=label,
            projection=projection,
            review_reasons=tuple(dict.fromkeys(reasons)),
            deployment_validated=approved,
            feature_fact_ids=window.feature_fact_ids,
        )

    def evaluate(
        self,
        windows: Iterable[PatternWindow],
        *,
        required_subgroups: Mapping[str, Sequence[str]],
        bootstrap_samples: int = 200,
    ) -> FlaggingAudit:
        if self.threshold is None:
            raise RuntimeError(
                "Calibrate an independent threshold before evaluating flags"
            )
        rows = self._holdout(windows)
        results = tuple(self.recognize(w) for w in rows)
        audit = audit_flagging(
            rows,
            results,
            required_subgroups=required_subgroups,
            bootstrap_samples=bootstrap_samples,
            random_state=self.random_state,
        )
        self._test_people |= frozenset(w.participant_id for w in rows)
        self._test_sessions |= frozenset(w.session_id for w in rows)
        self._test_entities |= frozenset(w.entity_id for w in rows)
        for field, ledger in zip(
            ("participant_id", "session_id", "entity_id"), self._evaluated_cohorts
        ):
            ledger.update(
                (getattr(row, field), (self.model_version, self.threshold_version))
                for row in rows
            )
        return audit

    def validate_for_deployment(
        self,
        windows: Iterable[PatternWindow],
        *,
        required_subgroups: Mapping[str, Sequence[str]],
        bootstrap_samples: int = 200,
        maximum_false_flag_rate: float = 0.05,
        maximum_group_gap: float = 0.05,
        maximum_group_ratio: float = 1.5,
        minimum_detection_rate: float = 0.80,
    ) -> PatternDeploymentReport:
        """Check proposed engineering gates; missing evidence never passes."""
        for value in (
            maximum_false_flag_rate,
            maximum_group_gap,
            minimum_detection_rate,
        ):
            if (
                isinstance(value, bool)
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(
                    "Rate limits must be finite numbers between zero and one"
                )
        if (
            isinstance(maximum_group_ratio, bool)
            or not math.isfinite(maximum_group_ratio)
            or maximum_group_ratio < 1
        ):
            raise ValueError("maximum_group_ratio must be finite and at least one")
        audit = self.evaluate(
            windows,
            required_subgroups=required_subgroups,
            bootstrap_samples=bootstrap_samples,
        )
        reasons = []
        if not AUDIT_DIMENSIONS.issubset(required_subgroups):
            reasons.append("required_demographic_audits_missing")
        if (
            audit.overall.legitimate_count < 20
            or audit.overall.legitimate_participant_count < 3
        ):
            reasons.append("insufficient_legitimate_test_coverage")
        if (
            audit.overall.false_flag_rate is None
            or audit.overall.false_flag_rate > maximum_false_flag_rate
        ):
            reasons.append("false_flag_rate_exceeds_target")
        if (
            audit.overall.reviewed_anomaly_count < 10
            or audit.overall.detection_rate is None
        ):
            reasons.append("insufficient_reviewed_anomaly_coverage")
        elif audit.overall.detection_rate < minimum_detection_rate:
            reasons.append("anomaly_detection_below_target")
        if audit.overall.quality_review_rate:
            reasons.append("unscorable_test_windows_require_investigation")
        for key, group in audit.groups.items():
            if group.legitimate_count < 20 or group.legitimate_participant_count < 3:
                reasons.append(f"insufficient_subgroup_coverage:{key}")
            if (
                group.false_flag_rate is not None
                and group.false_flag_rate > maximum_false_flag_rate
            ):
                reasons.append(f"subgroup_false_flags_exceed_target:{key}")
        for dimension, count in audit.missing_demographics.items():
            if count:
                reasons.append(f"undeclared_subgroup:{dimension}")
        for name, comparisons in (
            ("flagging", audit.comparisons),
            ("false_flags", audit.false_flag_comparisons),
        ):
            for dimension, comparison in comparisons.items():
                if len(required_subgroups[dimension]) < 2:
                    # A genuinely single-category intended scope cannot establish
                    # a between-category disparity; declare that limitation.
                    continue
                if (
                    comparison.gap_interval is None
                    or comparison.gap_interval[1] > maximum_group_gap
                ):
                    reasons.append(f"{name}_gap_not_validated:{dimension}")
                if comparison.ratio is None:
                    if comparison.gap != 0:
                        reasons.append(f"{name}_ratio_undefined:{dimension}")
                elif (
                    comparison.ratio_interval is None
                    or comparison.ratio_interval[1] > maximum_group_ratio
                ):
                    reasons.append(f"{name}_ratio_not_validated:{dimension}")
        report = PatternDeploymentReport(
            self.model_version,
            self.threshold_version,
            not reasons,
            tuple(dict.fromkeys(reasons)),
            audit,
        )
        self._deployment_report = report
        self._required_subgroups = {d: tuple(c) for d, c in required_subgroups.items()}
        return report

    def recognize_from_knowledge_base(
        self,
        knowledge_base,
        entity_id,
        *,
        participant_id: str,
        session_id: str,
        interval: tuple[float, float],
        context=None,
        feature_version: str | None = None,
        observed_at: str | None = None,
    ) -> PatternResult:
        """Reuse the Classifier feature contract and persist proposed observations."""
        from ..classifier import KnowledgeBaseFeatureExtractor, PredictionContext
        from .integration import record_pattern_result

        vector = KnowledgeBaseFeatureExtractor().extract(knowledge_base, entity_id)
        window = PatternWindow(
            entity_id,
            vector.values,
            participant_id,
            session_id,
            interval,
            context=context or PredictionContext(),
            feature_version=feature_version or self.feature_version,
            feature_fact_ids=vector.fact_ids,
        )
        return record_pattern_result(
            knowledge_base, self, self.recognize(window), observed_at=observed_at
        )

    def _require_fitted(self) -> None:
        if self._detector is None:
            raise RuntimeError("PatternRecognizer must be fit before use")
