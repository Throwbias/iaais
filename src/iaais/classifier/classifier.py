"""Supervised exercise-window classification and cross-module integration."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from ..pattern_recognizer import PatternResult

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance as sklearn_permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from ..knowledge_base import Fact, FactStatus, KnowledgeBase, Polarity
from ..uncertainty import CalibrationTracker, ProbabilityDistribution, UncertaintyModule
from .calibration import apply_temperature, fit_temperature
from .features import KnowledgeBaseFeatureExtractor
from .models import (
    ClassifierEvaluation,
    ClassifierPrediction,
    DeploymentReport,
    FeatureContribution,
    FeatureFactSpec,
    FeatureVector,
    PredictionContext,
    TrainingExample,
    validate_feature_mapping,
)
from .preprocessing import FeaturePreprocessor


class Classifier:
    """Class-balanced random forest with calibrated, reviewable predictions.

    Training uses explicitly supplied, human-labeled exercise windows. The
    default task is a single label for one inertial sensor window, such as
    rest or a configured exercise class. The model does not estimate reps,
    sets, technique, injury, diagnosis, or treatment.
    """

    def __init__(
        self,
        *,
        model_name: str | None = None,
        algorithm: str = "random_forest",
        review_threshold: float = 0.60,
        draft_threshold: float = 0.80,
        entropy_threshold: float = 0.75,
        supported_exercises: Iterable[str] | None = None,
        supported_sensor_profiles: Iterable[str] | None = None,
        n_estimators: int = 200,
        max_depth: int | None = 8,
        min_samples_leaf: int = 2,
        regularization_c: float = 1.0,
        max_iter: int = 1000,
        random_state: int = 0,
        feature_specs: Iterable[FeatureFactSpec] | None = None,
    ) -> None:
        if algorithm not in {"random_forest", "logistic_regression"}:
            raise ValueError("algorithm must be random_forest or logistic_regression")
        model_name = f"exercise_{algorithm}" if model_name is None else model_name
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must not be empty")
        if (
            isinstance(review_threshold, bool)
            or not math.isfinite(float(review_threshold))
            or not 0.0 <= float(review_threshold) <= 1.0
        ):
            raise ValueError("review_threshold must be between 0 and 1")
        if (
            isinstance(regularization_c, bool)
            or not math.isfinite(float(regularization_c))
            or float(regularization_c) <= 0.0
        ):
            raise ValueError("regularization_c must be finite and greater than zero")
        if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        for name, value in (
            ("draft_threshold", draft_threshold),
            ("entropy_threshold", entropy_threshold),
        ):
            if (
                isinstance(value, bool)
                or not math.isfinite(float(value))
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{name} must be between 0 and 1")
        for name, value in (
            ("n_estimators", n_estimators),
            ("min_samples_leaf", min_samples_leaf),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if max_depth is not None and (
            isinstance(max_depth, bool)
            or not isinstance(max_depth, int)
            or max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or None")

        self.model_name = model_name
        self.algorithm = algorithm
        self.review_threshold = float(review_threshold)
        self.draft_threshold = float(draft_threshold)
        self.entropy_threshold = float(entropy_threshold)
        self.supported_exercises = self._catalog(supported_exercises)
        self.supported_sensor_profiles = self._catalog(supported_sensor_profiles)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.regularization_c = float(regularization_c)
        self.max_iter = max_iter
        self.random_state = random_state
        self.feature_extractor = KnowledgeBaseFeatureExtractor(feature_specs)
        self._preprocessor: FeaturePreprocessor | None = None
        self._estimator: RandomForestClassifier | LogisticRegression | None = None
        self._training_group_ids: frozenset[str] = frozenset()
        self._training_participant_ids: frozenset[str] = frozenset()
        self._calibration_group_ids: frozenset[str] = frozenset()
        self._calibration_participant_ids: frozenset[str] = frozenset()
        self._feature_names: tuple[str, ...] = ()
        self._temperature = 1.0
        self._calibrated = False
        self._deployment_report: DeploymentReport | None = None
        self._required_subgroups: dict[str, tuple[str, ...]] = {}
        self.model_version = ""

    @staticmethod
    def _catalog(values: Iterable[str] | None) -> frozenset[str] | None:
        if values is None:
            return None
        if isinstance(values, str):
            raise TypeError("Catalogs must be collections of strings")
        items = frozenset(values)
        if not items or any(
            not isinstance(item, str) or not item.strip() for item in items
        ):
            raise ValueError("Catalogs must contain non-empty strings")
        return items

    @property
    def classes_(self) -> tuple[str, ...]:
        """The sorted outcome labels learned during fit."""

        self._require_fitted()
        return tuple(str(label) for label in self._estimator.classes_)

    @property
    def feature_names_(self) -> tuple[str, ...]:
        """Raw feature keys seen during training."""

        self._require_fitted()
        return self._feature_names

    def fit(self, examples: Iterable[TrainingExample]) -> Classifier:
        """Fit on user-supplied labeled examples with balanced class weights."""

        rows = tuple(examples)
        if len(rows) < 2:
            raise ValueError("At least two labeled training examples are required")
        if any(not isinstance(example, TrainingExample) for example in rows):
            raise TypeError("fit expects TrainingExample instances")
        labels = {example.label for example in rows}
        if len(labels) < 2:
            raise ValueError("Training requires at least two distinct class labels")

        if (
            self.supported_exercises is not None
            and not labels <= self.supported_exercises
        ):
            raise ValueError(
                "Training labels exceed the supported exercise/rest catalog"
            )
        for field in ("group_id", "participant_id"):
            if any(getattr(row, field) is not None for row in rows) and any(
                getattr(row, field) is None for row in rows
            ):
                raise ValueError(
                    f"Every training example needs {field} when IDs are used"
                )
        preprocessor = FeaturePreprocessor(
            scale=self.algorithm == "logistic_regression"
        )
        matrix = preprocessor.fit_transform([example.features for example in rows])
        if self.algorithm == "random_forest":
            estimator = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=1,
            )
        else:
            estimator = LogisticRegression(
                C=self.regularization_c,
                class_weight="balanced",
                max_iter=self.max_iter,
                random_state=self.random_state,
                solver="lbfgs",
            )
        estimator.fit(matrix, [example.label for example in rows])

        self._preprocessor = preprocessor
        self._estimator = estimator
        self._training_group_ids = frozenset(
            example.group_id for example in rows if example.group_id is not None
        )
        self._training_participant_ids = frozenset(
            row.participant_id for row in rows if row.participant_id is not None
        )
        self._training_profiles_valid = (
            self.supported_sensor_profiles is not None
            and all(
                row.features.get("sensor_profile") in self.supported_sensor_profiles
                for row in rows
            )
        )
        self._feature_names = preprocessor.names
        counts = Counter(row.label for row in rows)
        self._base_rates = {label: counts[label] / len(rows) for label in self.classes_}
        self._calibration_group_ids = self._calibration_participant_ids = frozenset()
        self._temperature, self._calibrated = 1.0, False
        self._calibration_profiles_valid = False
        self._deployment_report = None
        self._required_subgroups = {}
        self.model_version = uuid4().hex
        return self

    def calibrate(self, examples: Iterable[TrainingExample]) -> Classifier:
        """Fit temperature on separate calibration participants and recordings."""

        self._require_fitted()
        rows = self._holdout_rows(examples, include_calibration=False)
        if (
            not self._training_participant_ids
            or not self._training_group_ids
            or any(row.participant_id is None or row.group_id is None for row in rows)
        ):
            raise ValueError(
                "participant_id and group_id are required for leakage-safe calibration"
            )
        counts = Counter(row.label for row in rows)
        if any(counts[label] < 2 for label in self.classes_):
            raise ValueError(
                "Calibration needs at least two labels for every supported class"
            )
        matrix = self._preprocessor.transform([row.features for row in rows])
        indices = np.array([self.classes_.index(row.label) for row in rows])
        self._temperature = fit_temperature(
            self._estimator.predict_proba(matrix), indices
        )
        self._calibrated = True
        self._calibration_profiles_valid = (
            self.supported_sensor_profiles is not None
            and all(
                row.features.get("sensor_profile") in self.supported_sensor_profiles
                for row in rows
            )
        )
        self._calibration_group_ids = frozenset(row.group_id for row in rows)
        self._calibration_participant_ids = frozenset(
            row.participant_id for row in rows
        )
        self._deployment_report = None
        self._required_subgroups = {}
        self.model_version = uuid4().hex
        return self

    def fit_from_knowledge_base(
        self,
        knowledge_base: KnowledgeBase,
        entity_ids: Iterable[Hashable],
        *,
        label_predicate: str = "exercise_label",
        label_entity_argument_index: int = 0,
        label_argument_index: int = 1,
        group_ids: Mapping[Hashable, str] | None = None,
        participant_ids: Mapping[Hashable, str] | None = None,
        subgroups: Mapping[Hashable, Mapping[str, str]] | None = None,
    ) -> Classifier:
        """Train from feature facts and confirmed exercise_label facts.

        Predicted labels and proposed labels are not used as ground truth.
        Each requested entity must have exactly one distinct confirmed label.
        """

        if not label_predicate or not label_predicate.strip():
            raise ValueError("label_predicate must not be empty")
        if min(label_entity_argument_index, label_argument_index) < 0:
            raise ValueError("Label argument indices must be non-negative")
        requested = tuple(entity_ids)
        if not requested:
            raise ValueError("At least one labeled entity ID is required")

        labels_by_entity: dict[Hashable, list[Fact]] = {}
        for fact in knowledge_base.facts:
            if (
                fact.predicate != label_predicate
                or fact.status is not FactStatus.CONFIRMED
                or fact.polarity is not Polarity.POSITIVE
            ):
                continue
            if len(fact.arguments) <= max(
                label_entity_argument_index, label_argument_index
            ):
                continue
            labels_by_entity.setdefault(
                fact.arguments[label_entity_argument_index], []
            ).append(fact)

        examples: list[TrainingExample] = []
        for entity_id in requested:
            matching = labels_by_entity.get(entity_id, [])
            distinct_labels = {
                fact.arguments[label_argument_index] for fact in matching
            }
            if not matching:
                raise KeyError(f"No confirmed {label_predicate} fact for {entity_id!r}")
            if len(distinct_labels) != 1:
                raise ValueError(
                    f"Expected one confirmed class label for {entity_id!r}"
                )
            label = next(iter(distinct_labels))
            if not isinstance(label, str) or not label.strip():
                raise ValueError(
                    f"Confirmed class label for {entity_id!r} must be a non-empty string"
                )
            if any(
                fact.predicate == label_predicate
                and fact.status is FactStatus.CONFIRMED
                and fact.polarity is Polarity.NEGATIVE
                and len(fact.arguments)
                > max(label_entity_argument_index, label_argument_index)
                and fact.arguments[label_entity_argument_index] == entity_id
                and fact.arguments[label_argument_index] == label
                for fact in knowledge_base.facts
            ):
                raise ValueError(f"Conflicting confirmed class label for {entity_id!r}")
            vector = self.feature_extractor.extract(knowledge_base, entity_id)
            examples.append(
                TrainingExample(
                    features=vector.values,
                    label=label,
                    group_id=(group_ids or {}).get(entity_id),
                    label_fact_id=matching[0].fact_id or None,
                    participant_id=(participant_ids or {}).get(entity_id),
                    subgroups=(subgroups or {}).get(entity_id, {}),
                )
            )
        return self.fit(examples)

    def predict(
        self,
        features: FeatureVector | Mapping[str, object],
        *,
        entity_id: Hashable | None = None,
        context: PredictionContext | None = None,
        pattern_result: PatternResult | None = None,
    ) -> ClassifierPrediction:
        """Return the winning label, full class distribution, and explanation."""

        self._require_fitted()
        if isinstance(features, FeatureVector):
            if entity_id is not None and entity_id != features.entity_id:
                raise ValueError("entity_id does not match the supplied FeatureVector")
            values = features.values
            entity_id = features.entity_id
            fact_ids = features.fact_ids
        else:
            values = validate_feature_mapping(features)
            fact_ids = ()

        profile = values.get("sensor_profile")
        context = context or PredictionContext(sensor_profile=profile)
        if (
            profile is not None
            and context.sensor_profile is not None
            and profile != context.sensor_profile
        ):
            raise ValueError("Context sensor profile conflicts with feature metadata")
        if context.sensor_profile is None and profile is not None:
            context = replace(context, sensor_profile=profile)
        row = self._preprocessor.transform([values])
        raw_probabilities = self._estimator.predict_proba(row)[0]
        if self._calibrated:
            raw_probabilities = apply_temperature(raw_probabilities, self._temperature)
        distribution = ProbabilityDistribution.from_weights(
            {
                str(label): float(probability)
                for label, probability in zip(
                    self._estimator.classes_, raw_probabilities
                )
            }
        )
        label = str(distribution.most_likely)
        confidence = float(distribution.probabilities[label])
        entropy = distribution.entropy_bits / math.log2(len(self.classes_))
        reasons = list(self._preprocessor.review_reasons(values))
        if confidence < self.review_threshold:
            reasons.append("low_confidence")
        if confidence < self.draft_threshold:
            reasons.append("below_draft_threshold")
        if entropy > self.entropy_threshold:
            reasons.append("high_entropy")
        if not self._calibrated:
            reasons.append("uncalibrated")
        approved = (
            self._deployment_report is not None and self._deployment_report.approved
        )
        if not approved:
            reasons.append("deployment_not_validated")
        if self.supported_exercises is None:
            reasons.append("catalog_not_configured")
        if (
            self.supported_sensor_profiles is None
            or context.sensor_profile not in self.supported_sensor_profiles
        ):
            reasons.append("unsupported_sensor_profile")
        if context.age is None:
            reasons.append("age_not_declared")
        elif context.age < 18:
            reasons.append("minor")
        else:
            age_group = (
                "18-39" if context.age < 40 else "40-64" if context.age < 65 else "65+"
            )
            if (
                context.subgroups.get("age") is not None
                and context.subgroups["age"] != age_group
            ):
                reasons.append("conflicting_age_group")
        for dimension, allowed in self._required_subgroups.items():
            if context.subgroups.get(dimension) not in allowed:
                reasons.append(f"unvalidated_subgroup:{dimension}")
        if context.quality_flags:
            reasons.extend(f"quality:{flag}" for flag in context.quality_flags)
        if context.missing_sample_fraction > 0.10:
            reasons.append("excessive_missing_samples")
        if context.force_review:
            reasons.append("human_review_requested")
        contributions = self.explain(values, label=label)
        prediction = ClassifierPrediction(
            entity_id=entity_id,
            prediction_id=uuid4().hex,
            label=label,
            confidence=confidence,
            probabilities=distribution,
            review_required=bool(reasons),
            review_threshold=self.review_threshold,
            model_name=self.model_name,
            feature_contributions=contributions,
            feature_fact_ids=fact_ids,
            model_version=self.model_version,
            normalized_entropy=entropy,
            review_reasons=tuple(dict.fromkeys(reasons)),
            calibrated=self._calibrated,
            deployment_validated=approved,
            context=context,
            probability_note=(
                "Temperature-scaled model estimates; eligibility checks and human confirmation still apply."
                if self._calibrated
                else "Uncalibrated model estimates; human review is required."
            ),
        )
        if pattern_result is not None:
            from ..pattern_recognizer.integration import apply_pattern_review

            prediction = apply_pattern_review(prediction, pattern_result, values)
        return prediction

    def predict_from_knowledge_base(
        self,
        knowledge_base: KnowledgeBase,
        entity_id: Hashable,
        *,
        uncertainty_module: UncertaintyModule | None = None,
        observed_at: str | None = None,
        interval: tuple[float, float] | None = None,
        context: PredictionContext | None = None,
        pattern_result: PatternResult | None = None,
    ) -> ClassifierPrediction:
        """Read an entity's features, predict, then write proposed result facts."""

        vector = self.feature_extractor.extract(knowledge_base, entity_id)
        prediction = self.predict(vector, context=context, pattern_result=pattern_result)
        # Confirmed corrections remain authoritative. A high-confidence model
        # output conflicting with them is review evidence, never an auto draft.
        if any(
            fact.predicate == "exercise_label"
            and fact.status is FactStatus.CONFIRMED
            and len(fact.arguments) >= 2
            and fact.arguments[0] == entity_id
            and (
                (
                    fact.polarity is Polarity.POSITIVE
                    and fact.arguments[1] != prediction.label
                )
                or (
                    fact.polarity is Polarity.NEGATIVE
                    and fact.arguments[1] == prediction.label
                )
            )
            for fact in knowledge_base.facts
        ):
            prediction = replace(
                prediction,
                review_required=True,
                review_reasons=(
                    *prediction.review_reasons,
                    "conflicting_confirmed_label",
                ),
            )
        if uncertainty_module is not None:
            variable = f"exercise_label:{entity_id!r}"
            try:
                prior = uncertainty_module.report(variable).posterior
            except KeyError:
                prior = None
            if prior is not None and set(prior.probabilities) != set(
                prediction.probabilities.probabilities
            ):
                raise ValueError(
                    "Classifier and existing belief must use the same outcome space"
                )
        prediction = self._record_prediction(
            knowledge_base,
            prediction,
            observed_at=observed_at,
            interval=interval,
        )
        if uncertainty_module is not None:
            variable = f"exercise_label:{entity_id!r}"
            report = uncertainty_module.observe_classifier_prediction(
                variable,
                prediction.probabilities,
                source=f"classifier:{self.model_name}",
                metadata={
                    "prediction_id": prediction.prediction_id,
                    "entity_id": repr(entity_id),
                    "feature_fact_ids": prediction.feature_fact_ids,
                    "review_required": prediction.review_required,
                    **self._prediction_metadata(prediction),
                    "observed_at": prediction.prediction_fact.observed_at,
                    "interval": interval,
                },
            )
            prediction = replace(prediction, uncertainty_report=report)
        return prediction

    def _holdout_rows(
        self, examples: Iterable[TrainingExample], *, include_calibration: bool = True
    ) -> tuple[TrainingExample, ...]:
        """Evaluate held-out labeled windows; reject known recording leakage."""

        self._require_fitted()
        rows = tuple(examples)
        if not rows:
            raise ValueError("At least one holdout example is required")
        if any(not isinstance(example, TrainingExample) for example in rows):
            raise TypeError("evaluate expects TrainingExample instances")
        if self._training_group_ids:
            if any(example.group_id is None for example in rows):
                raise ValueError(
                    "Holdout group_id is required because training examples used group IDs"
                )
            used_groups = self._training_group_ids | (
                self._calibration_group_ids if include_calibration else frozenset()
            )
            overlap = used_groups.intersection(
                example.group_id for example in rows if example.group_id is not None
            )
            if overlap:
                raise ValueError(
                    "Holdout examples share recording group(s) with training/calibration: "
                    + ", ".join(sorted(overlap))
                )
        if self._training_participant_ids:
            if any(row.participant_id is None for row in rows):
                raise ValueError(
                    "Holdout participant_id is required because training used participant IDs"
                )
            used = self._training_participant_ids | (
                self._calibration_participant_ids
                if include_calibration
                else frozenset()
            )
            if used.intersection(row.participant_id for row in rows):
                raise ValueError(
                    "Holdout shares participants with training/calibration"
                )

        y_true = [example.label for example in rows]
        unknown = set(y_true).difference(self.classes_)
        if unknown:
            raise ValueError(
                f"Holdout labels were not learned during fit: {sorted(unknown)}"
            )
        return rows

    def evaluate(
        self, examples: Iterable[TrainingExample], *, bootstrap_samples: int = 0
    ) -> ClassifierEvaluation:
        """Report discrimination, calibration, and review rates without leakage."""

        rows = self._holdout_rows(examples)
        predictions = [self.predict(row.features) for row in rows]
        y_true = [row.label for row in rows]
        y_pred = [prediction.label for prediction in predictions]
        calibration = CalibrationTracker(self.model_name)
        baseline = CalibrationTracker("training_base_rates")
        base_distribution = ProbabilityDistribution(self._base_rates)
        for row, prediction in zip(rows, predictions):
            calibration.record(prediction.probabilities, row.label)
            baseline.record(base_distribution, row.label)
        interval = self._bootstrap_interval(rows, y_pred, bootstrap_samples)
        labels = self.classes_
        precision = precision_score(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )
        recall = recall_score(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )
        matrix = confusion_matrix(y_true, y_pred, labels=labels)
        return ClassifierEvaluation(
            labels=labels,
            sample_count=len(rows),
            accuracy=float(accuracy_score(y_true, y_pred)),
            macro_f1=float(
                f1_score(
                    y_true, y_pred, labels=labels, average="macro", zero_division=0
                )
            ),
            balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
            per_class_precision={
                label: float(value) for label, value in zip(labels, precision)
            },
            per_class_recall={
                label: float(value) for label, value in zip(labels, recall)
            },
            confusion_matrix=tuple(
                tuple(int(value) for value in row) for row in matrix
            ),
            calibration_report=calibration.report(),
            baseline_brier_score=baseline.report().brier_score,
            review_rate=sum(prediction.review_required for prediction in predictions)
            / len(predictions),
            macro_f1_interval=interval,
        )

    def _bootstrap_interval(self, rows, predictions, count):
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("bootstrap_samples must be a non-negative integer")
        if not count or any(row.participant_id is None for row in rows):
            return None
        participants = sorted({row.participant_id for row in rows})
        if len(participants) < 2:
            return None
        indices = {
            pid: [i for i, row in enumerate(rows) if row.participant_id == pid]
            for pid in participants
        }
        rng = np.random.default_rng(self.random_state)
        scores = []
        for _ in range(count):
            chosen = [
                i
                for pid in rng.choice(participants, len(participants), replace=True)
                for i in indices[pid]
            ]
            scores.append(
                f1_score(
                    [rows[i].label for i in chosen],
                    [predictions[i] for i in chosen],
                    labels=self.classes_,
                    average="macro",
                    zero_division=0,
                )
            )
        return tuple(float(value) for value in np.quantile(scores, [0.025, 0.975]))

    def validate_for_deployment(
        self,
        examples: Iterable[TrainingExample],
        *,
        required_subgroups: Mapping[str, Iterable[str]],
        min_subgroup_samples: int = 20,
        min_subgroup_participants: int = 3,
    ) -> DeploymentReport:
        """Enforce 0.85 macro-F1, 0.80 subgroup F1, 0.05 ECE and baseline Brier.

        Missing demographic evidence never counts as a passing subgroup. Scope
        must include consented age, gender, race/ethnicity, and disability audits.
        The caller must reserve these test records before model development.
        """

        if not required_subgroups or any(
            not isinstance(key, str) or not key.strip() for key in required_subgroups
        ):
            raise ValueError("Declare required audit subgroup dimensions")
        if any(isinstance(values, str) for values in required_subgroups.values()):
            raise ValueError(
                "Subgroup categories must be collections, not single strings"
            )
        groups = {key: tuple(values) for key, values in required_subgroups.items()}
        if any(
            not values
            or any(not isinstance(value, str) or not value.strip() for value in values)
            for values in groups.values()
        ):
            raise ValueError(
                "Required subgroups must contain non-empty category values"
            )
        for value in (min_subgroup_samples, min_subgroup_participants):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Subgroup evidence minimums must be positive integers")
        self._deployment_report = None
        self._required_subgroups = {}
        rows = self._holdout_rows(examples)
        overall = self.evaluate(rows, bootstrap_samples=200)
        reasons = []
        if not self._calibrated:
            reasons.append("temperature_calibration_required")
        if self.supported_exercises is None or self.supported_sensor_profiles is None:
            reasons.append("exercise_and_sensor_catalogs_required")
        if (
            not self._training_profiles_valid
            or not self._calibration_profiles_valid
            or self.supported_sensor_profiles is None
            or any(
                row.features.get("sensor_profile") not in self.supported_sensor_profiles
                for row in rows
            )
        ):
            reasons.append("sensor_profile_evidence_incomplete")
        if {"age", "gender", "race_ethnicity", "disability"} - set(groups):
            reasons.append("required_demographic_audits_missing")
        if (
            not self._training_participant_ids
            or not self._training_group_ids
            or any(row.participant_id is None or row.group_id is None for row in rows)
        ):
            reasons.append("participant_and_recording_ids_required")
        if {row.label for row in rows} != set(self.classes_):
            reasons.append("test_class_coverage_incomplete")
        if overall.macro_f1 < 0.85:
            reasons.append("macro_f1_below_0.85")
        if overall.calibration_report.expected_calibration_error > 0.05:
            reasons.append("ece_above_0.05")
        if overall.calibration_report.brier_score >= overall.baseline_brier_score:
            reasons.append("brier_not_better_than_base_rates")
        reports = {}
        for dimension, values in groups.items():
            for value in values:
                key = f"{dimension}:{value}"
                subset = tuple(
                    row for row in rows if row.subgroups.get(dimension) == value
                )
                participants = {
                    row.participant_id
                    for row in subset
                    if row.participant_id is not None
                }
                if (
                    len(subset) < min_subgroup_samples
                    or len(participants) < min_subgroup_participants
                ):
                    reasons.append(f"insufficient_subgroup_evidence:{key}")
                if subset:
                    reports[key] = self.evaluate(subset)
                    if reports[key].macro_f1 < 0.80:
                        reasons.append(f"subgroup_macro_f1_below_0.80:{key}")
        report = DeploymentReport(
            self.model_version, not reasons, tuple(reasons), overall, reports
        )
        self._deployment_report = report
        self._required_subgroups = groups
        return report

    def permutation_importance(
        self, examples: Iterable[TrainingExample], *, repeats: int = 5
    ) -> Mapping[str, float]:
        """Validation-set macro-F1 importance, not local or causal attribution."""

        rows = self._holdout_rows(examples)
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError("repeats must be a positive integer")
        result = sklearn_permutation_importance(
            self._estimator,
            self._preprocessor.transform([row.features for row in rows]),
            [row.label for row in rows],
            scoring="f1_macro",
            n_repeats=repeats,
            random_state=self.random_state,
        )
        return {
            name: float(value)
            for name, value in zip(
                self._preprocessor.vectorizer.get_feature_names_out(),
                result.importances_mean,
            )
        }

    def explain(
        self,
        features: Mapping[str, object],
        *,
        label: str,
        limit: int = 10,
    ) -> tuple[FeatureContribution, ...]:
        """Rank linear contributions to one class score, excluding its intercept.

        A contribution explains this model's score in this feature space; it is
        not a causal claim about exercise mechanics.
        """

        self._require_fitted()
        if label not in self.classes_:
            raise ValueError(f"Unknown class label {label!r}")
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        if self.algorithm == "random_forest":
            return ()  # Forest importance is global; never present it as a local score explanation.
        values = validate_feature_mapping(features)
        class_index = self.classes_.index(label)
        coefficients = (
            self._estimator.coef_[0] * (1 if class_index else -1)
            if len(self.classes_) == 2
            else self._estimator.coef_[class_index]
        )
        encoded = self._preprocessor.transform([values])[0]
        grouped: list[FeatureContribution] = []
        for feature_name, value, coefficient in zip(
            self._preprocessor.vectorizer.get_feature_names_out(), encoded, coefficients
        ):
            contribution = float(value * coefficient)
            if contribution != 0.0:
                grouped.append(FeatureContribution(feature_name, contribution))
        return tuple(
            sorted(grouped, key=lambda item: abs(item.contribution), reverse=True)[
                :limit
            ]
        )

    @staticmethod
    def _prediction_metadata(prediction: ClassifierPrediction) -> dict[str, object]:
        return {
            "model_version": prediction.model_version,
            "normalized_entropy": prediction.normalized_entropy,
            "review_reasons": prediction.review_reasons,
            "status": prediction.status,
            "calibrated": prediction.calibrated,
            "deployment_validated": prediction.deployment_validated,
            "sensor_profile": prediction.context.sensor_profile,
            "quality_flags": prediction.context.quality_flags,
            "missing_sample_fraction": prediction.context.missing_sample_fraction,
            "human_confirmation_required": True,
            "eligible_for_draft": prediction.eligible_for_draft,
            "pattern_recognition": dict(prediction.pattern_metadata),
        }

    def _record_prediction(
        self,
        knowledge_base: KnowledgeBase,
        prediction: ClassifierPrediction,
        *,
        observed_at: str | None,
        interval: tuple[float, float] | None,
    ) -> ClassifierPrediction:
        prediction_id = prediction.prediction_id or uuid4().hex
        timestamp = observed_at or datetime.now(timezone.utc).isoformat()
        distribution = dict(prediction.probabilities.probabilities)
        source = f"classifier:{self.model_name}"
        top_fact = knowledge_base.assert_fact(
            "exercise_prediction",
            (prediction.entity_id, prediction_id, prediction.label),
            confidence=prediction.confidence,
            status=FactStatus.PROPOSED,
            source=source,
            observed_at=timestamp,
            interval=interval,
            provenance=prediction.feature_fact_ids
            + tuple(prediction.pattern_metadata.get("fact_ids", ())),
            metadata={
                "probabilities": distribution,
                "review_required": prediction.review_required,
                "review_threshold": prediction.review_threshold,
                "feature_names": tuple(self.feature_names_),
                "calibration_validated": prediction.deployment_validated,
                "probability_note": prediction.probability_note,
                **self._prediction_metadata(prediction),
            },
        )
        probability_facts = tuple(
            knowledge_base.assert_fact(
                "exercise_class_probability",
                (prediction.entity_id, prediction_id, label, float(probability)),
                confidence=float(probability),
                status=FactStatus.PROPOSED,
                source=source,
                observed_at=timestamp,
                interval=interval,
                provenance=tuple(
                    fact_id
                    for fact_id in (top_fact.fact_id, *prediction.feature_fact_ids)
                    if fact_id
                ),
                metadata={
                    "calibration_validated": prediction.deployment_validated,
                    "probability_note": prediction.probability_note,
                    **self._prediction_metadata(prediction),
                },
            )
            for label, probability in distribution.items()
        )
        return replace(
            prediction,
            prediction_id=prediction_id,
            prediction_fact=top_fact,
            probability_facts=probability_facts,
        )

    def _require_fitted(self) -> None:
        if self._estimator is None or self._preprocessor is None:
            raise RuntimeError("Classifier must be fit before prediction or evaluation")
