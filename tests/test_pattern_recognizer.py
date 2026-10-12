"""Behavioral checks for unlabeled discovery, novelty, and holdout boundaries."""

from dataclasses import replace

import numpy as np
import pytest

from iaais.classifier import InertialFeatureEngineer, PredictionContext
from iaais.pattern_recognizer import PatternRecognizer, PatternWindow


def test_frozen_model_discovers_clusters_and_flags_novel_combinations(
    pattern_model, pattern_data
):
    rows = pattern_data("new", width=0.02, anomalies=True)
    before = pattern_model._clusters.labels_.copy()
    normal, unusual = (
        pattern_model.recognize(rows[0]),
        pattern_model.recognize(rows[40]),
    )
    assert normal.anomaly_flag is False
    assert normal.cluster_id is not None
    assert unusual.anomaly_flag is True
    assert unusual.score > unusual.threshold
    assert unusual.cluster_id is None
    assert "anomaly_detected" in unusual.review_reasons
    assert unusual.status == "REVIEW_REQUIRED"
    assert np.array_equal(before, pattern_model._clusters.labels_)
    assert len(normal.projection) == 2
    assert sum(pattern_model.explained_variance_ratio_) == pytest.approx(1)
    assert pattern_model.fit_summary["cluster_count"] == 2


def test_uncalibrated_scores_cannot_become_anomaly_decisions(pattern_data):
    model = PatternRecognizer(
        sensor_profile="wrist", feature_names=("x", "y"), n_estimators=10
    ).fit(pattern_data("train"))
    result = model.recognize(pattern_data("new")[0])
    assert result.score is not None
    assert result.anomaly_flag is None and result.threshold is None
    assert "threshold_not_calibrated" in result.review_reasons
    assert not result.eligible_for_draft
    with pytest.raises(RuntimeError, match="Calibrate"):
        model.evaluate(pattern_data("test"), required_subgroups={})


@pytest.mark.parametrize(
    "change",
    [
        {"reviewed_normal": None},
        {"reviewed_normal": False},
        {"context": PredictionContext(sensor_profile="ankle", age=30)},
        {"feature_version": "other"},
        {"features": {"x": None, "y": 0}},
    ],
)
def test_baseline_requires_reviewed_eligible_reference_data(pattern_data, change):
    rows = pattern_data("train")
    rows[0] = replace(
        rows[0],
        **change,
        **({"features": {"x": 0, "y": 0}} if "context" in change else {}),
    )
    with pytest.raises(ValueError):
        PatternRecognizer(sensor_profile="wrist", feature_names=("x", "y")).fit(rows)


@pytest.mark.parametrize(
    "context, feature_version, reason",
    [
        (
            PredictionContext(sensor_profile="ankle", age=30),
            "inertial_milestone6",
            "unsupported_sensor_profile",
        ),
        (
            PredictionContext(
                sensor_profile="wrist", age=30, missing_sample_fraction=0.11
            ),
            "inertial_milestone6",
            "excessive_missing_samples",
        ),
        (
            PredictionContext(
                sensor_profile="wrist", age=30, quality_flags=("sensor_dropout",)
            ),
            "inertial_milestone6",
            "quality:sensor_dropout",
        ),
        (
            PredictionContext(sensor_profile="wrist", age=16),
            "inertial_milestone6",
            "minor",
        ),
        (
            PredictionContext(sensor_profile="wrist"),
            "inertial_milestone6",
            "age_not_declared",
        ),
        (
            PredictionContext(sensor_profile="wrist", age=30),
            "v0",
            "unsupported_feature_version",
        ),
    ],
)
def test_ineligible_inputs_are_unscored_review_cases(
    pattern_model, context, feature_version, reason
):
    window = PatternWindow(
        "bad",
        {"x": 0.0, "y": 0.0},
        "new-person",
        "new-session",
        (0, 1),
        context=context,
        feature_version=feature_version,
    )
    result = pattern_model.recognize(window)
    assert result.score is None and result.anomaly_flag is None
    assert reason in result.review_reasons
    assert result.review_required


def test_missing_numeric_feature_is_not_imputed_into_normality(
    pattern_model, pattern_data
):
    result = pattern_model.recognize(
        replace(pattern_data("new")[0], features={"x": 1, "y": None})
    )
    assert result.score is None and "unscorable_features" in result.review_reasons


def test_protected_fields_cannot_enter_predictors(pattern_model, pattern_data):
    with pytest.raises(ValueError, match="cannot be predictors"):
        PatternRecognizer(sensor_profile="wrist", feature_names=("age",))
    with pytest.raises(ValueError, match="audit metadata"):
        pattern_model.recognize(
            replace(
                pattern_data("new")[0], features={"x": 1, "y": 0, "device_price": 200}
            )
        )


def test_baseline_caps_people_sessions_and_removes_overlapping_windows(pattern_data):
    original = pattern_data("train", people=2)
    overlaps = [
        replace(
            w,
            entity_id=f"overlap-{w.entity_id}",
            interval=(w.interval[0] + 0.1, w.interval[1] + 0.1),
        )
        for w in original
    ]
    model = PatternRecognizer(
        sensor_profile="wrist",
        feature_names=("x", "y"),
        min_samples=2,
        n_estimators=10,
        max_windows_per_session=8,
        max_windows_per_participant=6,
    ).fit(original + overlaps)
    assert len(model.reference_windows) == 12
    for person in {w.participant_id for w in model.reference_windows}:
        rows = sorted(
            [w for w in model.reference_windows if w.participant_id == person],
            key=lambda w: w.interval,
        )
        assert len(rows) == 6
        assert all(a.interval[1] <= b.interval[0] for a, b in zip(rows, rows[1:]))


def test_holdouts_reject_person_session_and_window_leakage(pattern_model, pattern_data):
    rows = pattern_data("new", people=2)
    with pytest.raises(ValueError, match="participants"):
        pattern_model.calibrate([replace(rows[0], participant_id="train-p0")])
    with pytest.raises(ValueError, match="sessions"):
        pattern_model.calibrate([replace(rows[0], session_id="train-s0")])
    with pytest.raises(ValueError, match="participants"):
        pattern_model.evaluate(pattern_data("calibration"), required_subgroups={})
    pattern_model.evaluate(rows, required_subgroups={})
    with pytest.raises(ValueError, match="participants"):
        pattern_model.calibrate(rows)


def test_cluster_noise_does_not_alone_require_review_after_validation(
    pattern_model, pattern_data, pattern_audits
):
    report = pattern_model.validate_for_deployment(
        pattern_data("test", width=0.02, anomalies=True),
        required_subgroups=pattern_audits,
        bootstrap_samples=40,
    )
    assert report.approved, report.reasons
    # Removing available core points simulates an exploratory all-noise cluster
    # fit while retaining the independently validated anomaly detector.
    pattern_model._core_points = np.empty((0, 2))
    normal = pattern_model.recognize(pattern_data("new", width=0.02)[0])
    assert normal.cluster_id is None
    assert normal.anomaly_flag is False
    assert not normal.review_required and normal.eligible_for_draft


def test_ambiguous_core_neighbors_return_unassigned(pattern_model, pattern_data):
    window = pattern_data("new", width=0.02)[0]
    point = pattern_model._scaler.transform(
        [[window.features["x"], window.features["y"]]]
    )[0]
    pattern_model._core_points = np.asarray([point, point])
    pattern_model._core_labels = np.asarray([0, 1])
    assert pattern_model.recognize(window).cluster_id is None


def test_refit_and_recalibration_clear_approval_and_change_versions(
    pattern_model, pattern_data, pattern_audits
):
    assert pattern_model.validate_for_deployment(
        pattern_data("test", width=0.02, anomalies=True),
        required_subgroups=pattern_audits,
        bootstrap_samples=30,
    ).approved
    old_model, old_threshold = (
        pattern_model.model_version,
        pattern_model.threshold_version,
    )
    pattern_model.calibrate(pattern_data("new-calibration", people=2, width=0.2))
    assert pattern_model.threshold_version != old_threshold
    assert not pattern_model.recognize(pattern_data("new")[0]).deployment_validated
    pattern_model.fit(pattern_data("new-train"))
    assert pattern_model.model_version != old_model
    assert pattern_model.threshold is None


def test_default_predictors_reuse_actual_inertial_feature_names():
    rows = []
    for person in range(2):
        for i in range(6):
            t = np.arange(200) / 50
            wave = np.sin(2 * np.pi * (1 + i / 10) * t)
            gyro = np.column_stack([wave, wave / 2, wave / 4])
            acc = np.column_stack(
                [wave / 10, np.zeros(len(t)), np.full(len(t), 9.80665)]
            )
            features = InertialFeatureEngineer().transform(
                acc, gyro, sample_rate_hz=50, sensor_profile="wrist"
            )
            rows.append(
                PatternWindow(
                    f"w-{person}-{i}",
                    features,
                    f"p-{person}",
                    f"s-{person}",
                    (i * 4.0, i * 4.0 + 3.98),
                    context=PredictionContext(sensor_profile="wrist", age=30),
                    reviewed_normal=True,
                )
            )
    model = PatternRecognizer(sensor_profile="wrist", n_estimators=10).fit(rows)
    assert len(model.feature_names_) == 7
    assert "sensor_profile" not in model.feature_names_
    assert model.recognize(rows[0]).score is not None


def test_recalibration_and_refit_require_fresh_test_cohorts(
    pattern_model, pattern_data
):
    test = pattern_data("test", width=0.02)
    pattern_model.evaluate(test, required_subgroups={})
    # Reading the same frozen evaluation again is allowed.
    pattern_model.evaluate(test, required_subgroups={})
    pattern_model.calibrate(pattern_data("fresh-calibration", people=2, width=0.2))
    with pytest.raises(ValueError, match="Fresh test"):
        pattern_model.evaluate(test, required_subgroups={})
    pattern_model.fit(pattern_data("fresh-reference"))
    pattern_model.calibrate(pattern_data("another-calibration", people=2, width=0.2))
    with pytest.raises(ValueError, match="Fresh test"):
        pattern_model.evaluate(test, required_subgroups={})
    pattern_model.evaluate(pattern_data("fresh-test"), required_subgroups={})


def test_constant_reference_features_do_not_produce_nan_pca():
    rows = [
        PatternWindow(
            str(i),
            {"x": 0.0},
            f"p{i % 2}",
            f"s{i % 2}",
            (i * 2.0, i * 2.0 + 1),
            context=PredictionContext(sensor_profile="wrist", age=30),
            reviewed_normal=True,
        )
        for i in range(6)
    ]
    model = PatternRecognizer(
        sensor_profile="wrist", feature_names=("x",), n_estimators=10
    ).fit(rows)
    assert model.explained_variance_ratio_ == ()
    assert model.recognize(rows[0]).projection == ()


@pytest.mark.parametrize("interval", [(1, 0), (-1, 0), (0, 0), (0, float("inf"))])
def test_malformed_intervals_are_rejected(interval):
    with pytest.raises(ValueError, match="interval"):
        PatternWindow("w", {"x": 1.0}, "p", "s", interval)
