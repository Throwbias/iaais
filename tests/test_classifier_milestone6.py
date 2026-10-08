"""Behavioral tests with synthetic fixtures, never deployment evidence."""

from dataclasses import replace

import numpy as np
import pytest

from iaais.classifier import (
    Classifier,
    InertialFeatureEngineer,
    PredictionContext,
    TrainingExample,
    participant_split,
    prepare_inertial_window,
    write_sensor_features_to_knowledge_base,
)
from iaais.classifier.calibration import apply_temperature, fit_temperature
from iaais.classifier.preprocessing import FeaturePreprocessor
from iaais.knowledge_base import FactStatus, KnowledgeBase, Polarity
from iaais.uncertainty import UncertaintyModule

AUDITS = {
    "age": ("18-39",),
    "gender": ("example",),
    "race_ethnicity": ("example",),
    "disability": ("example",),
}
GROUPS = {key: values[0] for key, values in AUDITS.items()}


def examples(prefix, participants=6, windows=12):
    # Every participant performs both classes; held-out people have new IDs.
    return [
        TrainingExample(
            {"energy": float(label_index), "sensor_profile": "wrist"},
            label,
            group_id=f"{prefix}-recording-{person}",
            participant_id=f"{prefix}-person-{person}",
            subgroups=GROUPS,
        )
        for person in range(participants)
        for label_index, label in enumerate(("rest", "squat"))
        for _ in range(windows)
    ]


def fitted():
    return Classifier(
        supported_exercises={"rest", "squat"},
        supported_sensor_profiles={"wrist"},
        n_estimators=40,
    ).fit(examples("train"))


def validated():
    classifier = fitted().calibrate(examples("calibration", participants=3))
    report = classifier.validate_for_deployment(
        examples("test"), required_subgroups=AUDITS
    )
    assert report.approved, report.reasons
    return classifier


def adult_context(**kwargs):
    return PredictionContext(sensor_profile="wrist", age=30, subgroups=GROUPS, **kwargs)


def test_four_participant_splits_never_share_people_or_recordings():
    split = participant_split(examples("dataset", participants=20, windows=1))
    parts = (split.training, split.validation, split.calibration, split.test)
    assert [len({row.participant_id for row in part}) for part in parts] == [
        12,
        2,
        2,
        4,
    ]
    for i, left in enumerate(parts):
        for right in parts[i + 1 :]:
            assert not {row.participant_id for row in left} & {
                row.participant_id for row in right
            }
            assert not {row.group_id for row in left} & {row.group_id for row in right}
    with pytest.raises(ValueError, match="participant_id"):
        participant_split([TrainingExample({"x": 1}, "rest", group_id="r")])
    with pytest.raises(ValueError, match="every supported class"):
        participant_split(
            [
                TrainingExample(
                    {"x": i}, str(i), group_id=str(i), participant_id=str(i)
                )
                for i in range(20)
            ]
        )


def test_same_person_different_recording_is_still_leakage():
    classifier = fitted()
    shared = replace(examples("new")[0], participant_id="train-person-0")
    with pytest.raises(ValueError, match="shares participants"):
        classifier.evaluate([shared])
    with pytest.raises(ValueError, match="shares participants"):
        classifier.calibrate([shared])
    classifier.calibrate(examples("calibration"))
    with pytest.raises(ValueError, match="recording"):
        classifier.evaluate(examples("calibration"))


def test_medians_are_fitted_on_training_and_zero_vectors_are_valid():
    processor = FeaturePreprocessor()
    processor.fit_transform([{"x": 0.0}, {"x": 10.0}, {"x": None}])
    processor.transform([{"x": 1000.0}])
    missing = processor.transform([{"x": None}])[0]
    names = list(processor.vectorizer.get_feature_names_out())
    assert missing[names.index("x")] == pytest.approx(5.0)
    assert missing[names.index("__missing__x")] == 1.0
    assert fitted().predict({"energy": 0.0}).label == "rest"


def test_demographics_and_device_price_cannot_enter_model_predictors():
    with pytest.raises(ValueError, match="audit metadata"):
        Classifier().fit(
            [
                TrainingExample({"energy": 0, "age": 30}, "rest"),
                TrainingExample({"energy": 1, "age": 70}, "squat"),
            ]
        )
    classifier = fitted()
    assert "sensor_profile" not in classifier.feature_names_
    with pytest.raises(ValueError, match="audit metadata"):
        classifier.predict({"energy": 1.0, "device_price": 200})


def test_cadence_features_recognize_sine_frequency_and_constant_axes_are_finite():
    rate = 50.0
    t = np.arange(400) / rate
    gyro = np.column_stack(
        [np.sin(2 * np.pi * t), np.sin(2 * np.pi * t), np.zeros(len(t))]
    )
    acc = np.column_stack(
        [np.zeros(len(t)), np.zeros(len(t)), np.full(len(t), 9.80665)]
    )
    features = InertialFeatureEngineer().transform(acc, gyro, sample_rate_hz=rate)
    assert len(features) == 28  # 25 predictors plus sampling metadata.
    assert features["gyroscope_dominant_frequency_hz"] == pytest.approx(1.0)
    assert features["gyroscope_correlation_xy"] == pytest.approx(1.0)
    assert features["gyroscope_correlation_xz"] == 0.0
    assert features["gyroscope_autocorrelation_peak"] > 0.8
    assert all(np.isfinite(value) for value in features.values())


def test_sensor_preparation_converts_units_and_rejects_excessive_missing_data():
    t = np.arange(200) / 50
    acc = np.column_stack([np.zeros(len(t)), np.zeros(len(t)), np.ones(len(t))])
    gyro = np.zeros_like(acc)
    prepared = prepare_inertial_window(t, acc, gyro, accelerometer_unit="g")
    assert prepared.accelerometer[:, 2] == pytest.approx(np.full(200, 9.80665))
    damaged = acc.copy()
    damaged[30:60] = np.nan
    with pytest.raises(ValueError, match="REVIEW_REQUIRED"):
        prepare_inertial_window(t, damaged, gyro)
    small_gap = acc.copy()
    small_gap[30] = np.nan
    prepared = prepare_inertial_window(t, small_gap, gyro)
    assert prepared.missing_sample_fraction == pytest.approx(0.005)
    assert np.isfinite(prepared.accelerometer).all()


def test_uncalibrated_and_unaudited_models_require_review_even_at_high_confidence():
    classifier = fitted()
    prediction = classifier.predict({"energy": 1.0}, context=adult_context())
    assert prediction.confidence > 0.99
    assert prediction.status == "REVIEW_REQUIRED"
    assert {"uncalibrated", "deployment_not_validated"} <= set(
        prediction.review_reasons
    )
    failed = classifier.validate_for_deployment(
        examples("test"), required_subgroups={"age": ("65+",)}
    )
    assert not failed.approved
    assert "required_demographic_audits_missing" in failed.reasons
    assert "insufficient_subgroup_evidence:age:65+" in failed.reasons


def test_validated_output_is_only_proposed_and_hard_review_overrides_confidence():
    classifier = validated()
    features = {"energy": 1.0}
    prediction = classifier.predict(features, context=adult_context())
    assert prediction.status == "PROPOSED"
    contexts = [
        replace(adult_context(), age=17),
        replace(adult_context(), age=80),
        replace(adult_context(), sensor_profile="ankle"),
        replace(
            adult_context(), subgroups={**GROUPS, "disability": "unvalidated_adaptive"}
        ),
        adult_context(missing_sample_fraction=0.11),
        adult_context(quality_flags=("unvalidated_adaptive_movement",)),
    ]
    for context in contexts:
        result = classifier.predict(features, context=context)
        assert result.confidence > 0.99
        assert result.review_required and result.review_reasons
    assert (
        "outside_training_range"
        in classifier.predict({"energy": 20.0}, context=adult_context()).review_reasons
    )


def test_failed_test_metrics_revoke_earlier_approval():
    classifier = validated()
    wrong = [
        replace(row, label="squat" if row.label == "rest" else "rest")
        for row in examples("bad-test")
    ]
    report = classifier.validate_for_deployment(wrong, required_subgroups=AUDITS)
    assert not report.approved
    assert {
        "macro_f1_below_0.85",
        "ece_above_0.05",
        "brier_not_better_than_base_rates",
    } <= set(report.reasons)
    assert classifier.predict({"energy": 1.0}, context=adult_context()).review_required


def test_entropy_and_confidence_thresholds_request_review():
    # An ambiguous dataset supports no confident interpretation at the same X.
    rows = [TrainingExample({"x": 1}, label) for label in ("a", "b") for _ in range(10)]
    result = Classifier(n_estimators=30).fit(rows).predict({"x": 1})
    assert "low_confidence" in result.review_reasons
    assert "high_entropy" in result.review_reasons


def test_calibrated_metadata_and_full_posterior_reach_kb_and_uncertainty():
    classifier = validated()
    kb = KnowledgeBase()
    features = write_sensor_features_to_knowledge_base(
        kb, "w1", {"energy": 1.0, "sensor_profile": "wrist"}
    )
    uncertainty = UncertaintyModule()
    result = classifier.predict_from_knowledge_base(
        kb,
        "w1",
        uncertainty_module=uncertainty,
        interval=(0, 4),
        context=adult_context(),
    )
    assert result.prediction_fact.status is FactStatus.PROPOSED
    assert result.prediction_fact.provenance == tuple(f.fact_id for f in features)
    assert result.prediction_fact.metadata["human_confirmation_required"]
    assert result.prediction_fact.metadata["calibrated"]
    assert result.uncertainty_report.posterior == result.probabilities
    metadata = result.uncertainty_report.evidence[-1].metadata
    assert metadata["model_version"] == result.model_version
    assert metadata["sensor_profile"] == "wrist" and metadata["interval"] == (0, 4)
    assert metadata["normalized_entropy"] == pytest.approx(result.normalized_entropy)


def test_refit_invalidates_calibration_and_deployment_approval():
    classifier = validated().fit(examples("refit"))
    result = classifier.predict({"energy": 1.0}, context=adult_context())
    assert (
        not result.calibrated
        and not result.deployment_validated
        and result.review_required
    )


def test_legacy_logistic_binary_explanations_work_for_both_classes():
    classifier = Classifier(algorithm="logistic_regression").fit(examples("linear"))
    for value, label in ((0, "rest"), (1, "squat")):
        result = classifier.predict({"energy": value})
        assert result.label == label
        assert result.feature_contributions


def test_forest_importance_uses_holdout_and_does_not_claim_local_attribution():
    classifier = fitted()
    importance = classifier.permutation_importance(examples("validation"), repeats=2)
    assert importance["energy"] > 0.2
    assert classifier.predict({"energy": 1.0}).feature_contributions == ()
    with pytest.raises(ValueError, match="recording"):
        classifier.permutation_importance(examples("train"))


def test_negative_confirmed_labels_block_training_from_kb():
    kb = KnowledgeBase()
    for entity, energy, label in (("a", 0, "rest"), ("b", 1, "squat")):
        write_sensor_features_to_knowledge_base(kb, entity, {"energy": energy})
        kb.assert_fact("exercise_label", (entity, label), status=FactStatus.CONFIRMED)
    kb.assert_fact(
        "exercise_label",
        ("a", "rest"),
        polarity=Polarity.NEGATIVE,
        status=FactStatus.CONFIRMED,
    )
    with pytest.raises(ValueError, match="Conflicting confirmed"):
        Classifier().fit_from_knowledge_base(kb, ["a", "b"])


def test_confirmed_human_correction_prevents_automatic_draft():
    classifier = validated()
    kb = KnowledgeBase()
    write_sensor_features_to_knowledge_base(
        kb, "corrected", {"energy": 1.0, "sensor_profile": "wrist"}
    )
    confirmed = kb.assert_fact(
        "exercise_label", ("corrected", "rest"), status=FactStatus.CONFIRMED
    )
    result = classifier.predict_from_knowledge_base(
        kb, "corrected", context=adult_context()
    )
    assert "conflicting_confirmed_label" in result.review_reasons
    assert result.review_required and not result.eligible_for_draft
    assert confirmed.status is FactStatus.CONFIRMED


def test_mismatched_uncertainty_catalog_does_not_leave_partial_prediction_facts():
    classifier = fitted()
    kb = KnowledgeBase()
    write_sensor_features_to_knowledge_base(kb, "w", {"energy": 1.0})
    uncertainty = UncertaintyModule()
    uncertainty.set_prior("exercise_label:'w'", {"other": 1.0})
    with pytest.raises(ValueError, match="same outcome space"):
        classifier.predict_from_knowledge_base(kb, "w", uncertainty_module=uncertainty)
    assert not any(fact.predicate == "exercise_prediction" for fact in kb.facts)


def test_temperature_scaling_softens_known_overconfidence_without_changing_labels():
    probabilities = np.array([[0.99, 0.01]] * 50 + [[0.01, 0.99]] * 50)
    actual = np.array([0] * 40 + [1] * 10 + [1] * 40 + [0] * 10)
    temperature = fit_temperature(probabilities, actual)
    corrected = apply_temperature(probabilities, temperature)
    rows = np.arange(len(actual))
    assert temperature > 1.0
    assert -np.mean(np.log(corrected[rows, actual])) < -np.mean(
        np.log(probabilities[rows, actual])
    )
    assert (
        np.argmax(corrected, axis=1).tolist()
        == np.argmax(probabilities, axis=1).tolist()
    )
    assert corrected.sum(axis=1) == pytest.approx(np.ones(len(actual)))
