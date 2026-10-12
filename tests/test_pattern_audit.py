"""Disparity assessment uses reviewed outcomes and independent participants."""

from dataclasses import replace

import pytest

from iaais.pattern_recognizer import audit_flagging


def test_equal_overall_rates_can_hide_disparate_legitimate_false_flags(
    pattern_model, pattern_data
):
    windows = pattern_data("audit", width=0.02, anomalies=True)
    results = []
    for i, window in enumerate(windows):
        result = pattern_model.recognize(window)
        # Deliberately contrast two error patterns at the audit boundary. A has
        # ten false flags per person; B has ten correctly detected anomalies.
        flag = (
            i % 50 < 10
            if window.context.subgroups["gender"] == "A"
            else window.reviewed_normal is False
        )
        results.append(replace(result, anomaly_flag=flag))
    report = audit_flagging(
        windows,
        results,
        required_subgroups={"gender": ("A", "B")},
        bootstrap_samples=60,
    )
    assert report.groups["gender:A"].flagging_rate == pytest.approx(0.2)
    assert report.groups["gender:B"].flagging_rate == pytest.approx(0.2)
    assert report.groups["gender:A"].false_flag_rate == pytest.approx(0.25)
    assert report.groups["gender:B"].false_flag_rate == 0
    assert report.comparisons["gender"].gap == 0
    assert report.false_flag_comparisons["gender"].gap == pytest.approx(0.25)
    assert report.false_flag_comparisons["gender"].ratio is None
    assert report.false_flag_comparisons["gender"].gap_interval == pytest.approx(
        (0.25, 0.25)
    )


def test_demographics_stay_out_of_scores_but_missing_audit_values_are_reported(
    pattern_model, pattern_data
):
    window = pattern_data("new")[0]
    no_groups = replace(window, context=replace(window.context, subgroups={}))
    original, alternate = (
        pattern_model.recognize(window),
        pattern_model.recognize(no_groups),
    )
    assert original.score == alternate.score
    assert original.cluster_id == alternate.cluster_id
    audit = audit_flagging(
        [no_groups], [alternate], required_subgroups={"gender": ("A", "B")}
    )
    assert audit.missing_demographics["gender"] == 1
    assert audit.groups["gender:A"].flagging_rate is None
    assert audit.comparisons["gender"].gap_interval is None


def test_quality_cases_are_not_silently_counted_as_detector_negatives(
    pattern_model, pattern_data
):
    normal = pattern_data("new")[0]
    bad = replace(
        normal,
        entity_id="bad-quality",
        interval=(200, 201),
        context=replace(normal.context, missing_sample_fraction=0.4),
    )
    windows = [normal, bad]
    results = [pattern_model.recognize(w) for w in windows]
    audit = audit_flagging(windows, results, required_subgroups={"gender": ("A",)})
    assert audit.overall.window_count == 2
    assert audit.overall.scored_count == 1
    assert audit.overall.quality_review_rate == 0.5
    assert audit.overall.false_flag_rate == 0


def test_approval_requires_reviewed_anomalies_and_all_declared_audits(
    pattern_model, pattern_data
):
    report = pattern_model.validate_for_deployment(
        pattern_data("test", width=0.02), required_subgroups={}, bootstrap_samples=40
    )
    assert not report.approved
    assert "required_demographic_audits_missing" in report.reasons
    assert "insufficient_reviewed_anomaly_coverage" in report.reasons


def test_missing_or_sparse_declared_group_blocks_approval(
    pattern_model, pattern_data, pattern_audits
):
    audits = {**pattern_audits, "disability": ("A", "B", "C")}
    report = pattern_model.validate_for_deployment(
        pattern_data("test", width=0.02, anomalies=True),
        required_subgroups=audits,
        bootstrap_samples=40,
    )
    assert not report.approved
    assert "insufficient_subgroup_coverage:disability:C" in report.reasons
    assert "false_flags_gap_not_validated:disability" in report.reasons


def test_bootstrap_unavailable_never_satisfies_between_group_gate(
    pattern_model, pattern_data, pattern_audits
):
    report = pattern_model.validate_for_deployment(
        pattern_data("test", width=0.02, anomalies=True),
        required_subgroups=pattern_audits,
        bootstrap_samples=0,
    )
    assert not report.approved
    assert any("gap_not_validated" in reason for reason in report.reasons)


def test_audit_rejects_wrong_window_or_mixed_versions(pattern_model, pattern_data):
    rows = pattern_data("new")[:2]
    results = [pattern_model.recognize(w) for w in rows]
    with pytest.raises(ValueError, match="match"):
        audit_flagging(rows, results[::-1], required_subgroups={})
    with pytest.raises(ValueError, match="frozen"):
        audit_flagging(
            rows,
            [results[0], replace(results[1], threshold_version="other")],
            required_subgroups={},
        )


def test_one_person_is_not_counted_as_multiple_audit_participants(
    pattern_model, pattern_data
):
    rows = pattern_data("new", people=2)[:40]
    report = audit_flagging(
        rows,
        [pattern_model.recognize(w) for w in rows],
        required_subgroups={"gender": ("A", "B")},
        bootstrap_samples=30,
    )
    assert report.groups["gender:A"].participant_count == 1
    assert report.comparisons["gender"].gap_interval is None
