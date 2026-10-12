"""Anomalies remain proposed, veto auto drafts, and prepare review plans."""

from dataclasses import replace

import pytest

from iaais.classifier import (
    Classifier,
    TrainingExample,
    write_sensor_features_to_knowledge_base,
)
from iaais.knowledge_base import FactStatus, KnowledgeBase, P, TruthStatus, V
from iaais.pattern_recognizer import plan_pattern_review, record_pattern_result
from iaais.planner import Planner
from iaais.uncertainty import UncertaintyModule


def stored_result(kb, model, window):
    write_sensor_features_to_knowledge_base(
        kb, window.entity_id, window.features, interval=window.interval
    )
    return model.recognize_from_knowledge_base(
        kb,
        window.entity_id,
        participant_id=window.participant_id,
        session_id=window.session_id,
        interval=window.interval,
        context=window.context,
    )


def make_classifier(pattern_data, pattern_audits):
    def labeled(prefix):
        return [
            TrainingExample(
                w.features,
                "rest" if w.features["x"] < 0 else "squat",
                group_id=w.session_id,
                participant_id=w.participant_id,
                subgroups=w.context.subgroups,
            )
            for w in pattern_data(prefix, width=0.02)
        ]

    classifier = Classifier(
        supported_exercises={"rest", "squat"},
        supported_sensor_profiles={"wrist"},
        n_estimators=30,
    ).fit(labeled("classifier-train"))
    classifier.calibrate(labeled("classifier-calibration"))
    report = classifier.validate_for_deployment(
        labeled("classifier-test"), required_subgroups=pattern_audits
    )
    assert report.approved, report.reasons
    return classifier


def test_kb_records_proposed_patterns_and_derives_review_with_provenance(
    pattern_model, pattern_data
):
    kb = KnowledgeBase()
    window = pattern_data("new", anomalies=True)[40]
    result = stored_result(kb, pattern_model, window)
    anomaly = kb.query(
        P(
            "anomaly_observation",
            window.entity_id,
            result.observation_id,
            result.score,
            result.threshold,
            True,
        )
    )
    assert anomaly.entailed
    assert anomaly.matches[0].status is FactStatus.PROPOSED
    assert anomaly.matches[0].provenance == result.feature_fact_ids
    review = kb.query(
        P(
            "review_required",
            window.entity_id,
            result.observation_id,
            "anomaly_detected",
        )
    )
    assert review.entailed
    assert review.matches[0].status is FactStatus.PROPOSED
    assert "pattern_anomaly_requires_review" in review.explanation_text
    assert not kb.query(P("exercise_label", window.entity_id, V("label"))).entailed
    for fact in kb.facts:
        assert "subgroups" not in fact.metadata and "gender" not in fact.metadata
    assert (
        len(
            kb.query(
                P("cluster_profile", pattern_model.model_version, V("cluster"))
            ).matches
        )
        == 2
    )


def test_revised_observation_invalidates_stale_review_without_deleting_history(
    pattern_model, pattern_data
):
    kb = KnowledgeBase()
    window = pattern_data("new", width=0.02)[0]
    first = stored_result(kb, pattern_model, window)
    second = record_pattern_result(kb, pattern_model, pattern_model.recognize(window))
    assert all(
        kb.get_fact(f).status is FactStatus.REJECTED for f in first.written_fact_ids
    )
    assert (
        kb.query(
            P(
                "review_required",
                window.entity_id,
                first.observation_id,
                "deployment_not_validated",
            )
        ).status
        is TruthStatus.UNKNOWN
    )
    assert kb.query(
        P(
            "review_required",
            window.entity_id,
            second.observation_id,
            "deployment_not_validated",
        )
    ).entailed


def test_high_confidence_classifier_is_vetoed_without_probability_changes(
    pattern_model, pattern_data, pattern_audits
):
    classifier = make_classifier(pattern_data, pattern_audits)
    window = pattern_data("new", width=0.02)[0]
    original = classifier.predict(
        window.features, entity_id=window.entity_id, context=window.context
    )
    assert original.confidence > 0.8 and original.eligible_for_draft
    # Inject a detector observation to test its veto independently from the
    # classifier and detector learning algorithms, which are tested separately.
    pattern = replace(
        pattern_model.recognize(window),
        anomaly_flag=True,
        score=0.9,
        review_reasons=("anomaly_detected",),
        deployment_validated=True,
    )
    gated = classifier.predict(
        window.features,
        entity_id=window.entity_id,
        context=window.context,
        pattern_result=pattern,
    )
    assert not gated.eligible_for_draft
    assert "pattern:anomaly_detected" in gated.review_reasons
    assert gated.label == original.label
    assert gated.probabilities == original.probabilities


def test_kb_classifier_handoff_keeps_full_distribution_and_pattern_provenance(
    pattern_model, pattern_data, pattern_audits
):
    classifier = make_classifier(pattern_data, pattern_audits)
    window = pattern_data("new", width=0.02)[0]
    kb, uncertainty = KnowledgeBase(), UncertaintyModule()
    pattern = stored_result(kb, pattern_model, window)
    prediction = classifier.predict_from_knowledge_base(
        kb,
        window.entity_id,
        context=window.context,
        interval=window.interval,
        pattern_result=pattern,
        uncertainty_module=uncertainty,
    )
    assert not prediction.eligible_for_draft
    assert set(pattern.written_fact_ids).issubset(prediction.prediction_fact.provenance)
    report = prediction.uncertainty_report
    assert report.posterior == prediction.probabilities
    assert (
        report.evidence[-1].metadata["pattern_recognition"]["observation_id"]
        == pattern.observation_id
    )
    assert "subgroups" not in report.evidence[-1].metadata["pattern_recognition"]


def test_classifier_rejects_reused_result_for_another_window_or_feature_values(
    pattern_model, pattern_data
):
    window = pattern_data("new")[0]
    classifier = Classifier(n_estimators=10).fit(
        [
            TrainingExample({"x": -1, "y": 0, "sensor_profile": "wrist"}, "rest"),
            TrainingExample({"x": 1, "y": 0, "sensor_profile": "wrist"}, "squat"),
        ]
    )
    result = pattern_model.recognize(window)
    with pytest.raises(ValueError, match="window and context"):
        classifier.predict(
            window.features,
            entity_id="other",
            context=window.context,
            pattern_result=result,
        )
    with pytest.raises(ValueError, match="different features"):
        classifier.predict(
            {**window.features, "x": 4},
            entity_id=window.entity_id,
            context=window.context,
            pattern_result=result,
        )


def test_review_plan_preserves_unknown_intervals_and_never_logs_exercises(
    pattern_model, pattern_data
):
    kb = KnowledgeBase()
    window = pattern_data("new", anomalies=True)[40]
    result = stored_result(kb, pattern_model, window)
    planner = Planner(kb)
    plan = plan_pattern_review(planner, window.entity_id)
    assert plan.success and plan.requires_review
    assert [a.name for a in plan.actions] == [
        "inspect-pattern-metadata",
        "request-human-pattern-review",
    ]
    assert not kb.query(
        P("pattern_review_requested", window.entity_id, result.observation_id)
    ).entailed
    assert not any(f.predicate == "exercise_label" for f in kb.facts)
    for i, action in enumerate(plan.actions):
        planner.apply_execution_update(action, execution_id=f"e-{i}")
    assert kb.query(
        P("interval_unresolved", window.entity_id, result.observation_id)
    ).entailed
    assert all(
        f.status is FactStatus.PROPOSED
        for f in kb.facts
        if f.predicate == "pattern_review_requested"
    )


def test_supported_reprocessing_is_requested_once_and_not_claimed_successful(
    pattern_model, pattern_data
):
    kb = KnowledgeBase()
    window = pattern_data("new")[0]
    original_pattern = stored_result(kb, pattern_model, window)
    kb.assert_fact(
        "correctable_recording_issue", (window.entity_id,), source="reviewer"
    )
    kb.assert_fact("raw_recording_available", (window.entity_id,), source="recording")
    planner = Planner(kb)
    first = plan_pattern_review(planner, window.entity_id)
    assert [a.name for a in first.actions] == [
        "inspect-pattern-metadata",
        "request-supported-reprocessing",
        "request-human-pattern-review",
    ]
    assert not kb.query(
        P("reprocessing_requested", window.entity_id, V("observation"))
    ).entailed
    for i, action in enumerate(first.actions):
        planner.apply_execution_update(action, execution_id=f"e-{i}")
    second_pattern = record_pattern_result(
        kb, pattern_model, pattern_model.recognize(window)
    )
    second = plan_pattern_review(
        planner, window.entity_id, previous_plan_id=first.plan_id
    )
    assert second.replanned_from == first.plan_id
    assert all(a.name != "request-supported-reprocessing" for a in second.actions)
    assert second_pattern.observation_id != original_pattern.observation_id
    assert not kb.query(P("quality_resolved", window.entity_id)).entailed


def test_missing_pattern_evidence_does_not_create_a_review_plan():
    assert plan_pattern_review(Planner(KnowledgeBase()), "unknown-window") is None
