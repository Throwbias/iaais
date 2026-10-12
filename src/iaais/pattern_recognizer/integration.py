"""Proposed KB facts, Classifier review gating, and bounded review plans."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from ..classifier.models import ClassifierPrediction
from ..knowledge_base import (
    FactStatus,
    KnowledgeBase,
    P,
    Polarity,
    Rule,
    TruthStatus,
    V,
)
from ..planner import GoalSpec, Planner, PlannerResult, PlanningAction, fact_key
from .models import PatternResult
from .recognizer import feature_fingerprint

if TYPE_CHECKING:
    from .recognizer import PatternRecognizer


def pattern_metadata(result: PatternResult) -> dict[str, object]:
    """Keep audit demographics out of KB facts and probability evidence."""
    return {
        "observation_id": result.observation_id,
        "model_version": result.model_version,
        "baseline_id": result.baseline_id,
        "feature_version": result.feature_version,
        "feature_names": result.feature_names,
        "sensor_profile": result.context.sensor_profile,
        "session_id": result.session_id,
        "interval": result.interval,
        "score": result.score,
        "score_note": "Negative isolation-forest score_samples; higher is more unusual, not a probability.",
        "threshold": result.threshold,
        "threshold_version": result.threshold_version,
        "anomaly_flag": result.anomaly_flag,
        "cluster_id": result.cluster_id,
        "review_reasons": result.review_reasons,
        "deployment_validated": result.deployment_validated,
        "human_confirmation_required": True,
        "fact_ids": result.written_fact_ids,
    }


def apply_pattern_review(
    prediction: ClassifierPrediction,
    result: PatternResult,
    features: Mapping[str, object],
) -> ClassifierPrediction:
    """Add review evidence without changing exercise probabilities or labels."""
    if prediction.entity_id != result.entity_id or prediction.context != result.context:
        raise ValueError("Pattern result must match the Classifier window and context")
    if result.feature_fingerprint != feature_fingerprint(
        features, result.feature_names
    ):
        raise ValueError("Pattern result was computed from different features")
    # A previously produced result must never independently authorize a draft.
    pattern_reasons = list(result.review_reasons)
    if not result.deployment_validated:
        pattern_reasons.append("deployment_not_validated")
    if result.anomaly_flag is None:
        pattern_reasons.append("unscorable_or_uncalibrated")
    elif result.anomaly_flag:
        pattern_reasons.append("anomaly_detected")
    reasons = tuple(
        dict.fromkeys(
            (
                *prediction.review_reasons,
                *(f"pattern:{r}" for r in pattern_reasons),
            )
        )
    )
    return replace(
        prediction,
        review_required=prediction.review_required or bool(pattern_reasons),
        review_reasons=reasons,
        pattern_metadata=pattern_metadata(result),
    )


def register_pattern_rules(kb: KnowledgeBase) -> None:
    window, observation, score, threshold, reason = (
        V(x) for x in ("window", "observation", "score", "threshold", "reason")
    )
    kb.add_rule(
        Rule(
            "pattern_anomaly_requires_review",
            (P("anomaly_observation", window, observation, score, threshold, True),),
            P("review_required", window, observation, "anomaly_detected"),
            description="A statistical anomaly requires interpretation, not an exercise or health judgment.",
        )
    )
    kb.add_rule(
        Rule(
            "pattern_quality_requires_review",
            (P("pattern_review_reason", window, observation, reason),),
            P("review_required", window, observation, reason),
        )
    )


def record_pattern_result(
    kb: KnowledgeBase,
    recognizer: PatternRecognizer,
    result: PatternResult,
    *,
    observed_at: str | None = None,
) -> PatternResult:
    """Persist calculation evidence; supersede old proposals with history intact."""
    if (
        result.model_version != recognizer.model_version
        or result.threshold_version != recognizer.threshold_version
    ):
        raise ValueError("Result must use the recognizer's current model and threshold")
    if result.written_fact_ids:
        raise ValueError("Pattern result has already been recorded")
    register_pattern_rules(kb)
    for fact in tuple(kb.facts):
        if fact.predicate in {
            "anomaly_observation",
            "pattern_membership",
            "pattern_review_reason",
        } and (
            fact.status is FactStatus.PROPOSED
            and fact.source.startswith("pattern_recognizer:")
            and fact.arguments[0] == result.entity_id
        ):
            kb.retract_fact(
                fact.fact_id,
                reason="Superseded by a new pattern observation",
                source="pattern_recognizer_revision",
            )
    timestamp = observed_at or datetime.now(timezone.utc).isoformat()
    metadata = pattern_metadata(result)
    metadata["quality_flags"] = result.context.quality_flags
    metadata["missing_sample_fraction"] = result.context.missing_sample_fraction
    metadata["confidence_note"] = (
        "Confidence describes the recorded calculation, not the probability that a movement is wrong."
    )
    kwargs = dict(
        status=FactStatus.PROPOSED,
        source=f"pattern_recognizer:{result.model_version}",
        interval=result.interval,
        observed_at=timestamp,
        provenance=result.feature_fact_ids,
        metadata=metadata,
    )
    for cluster in recognizer.cluster_profiles:
        fact_id = f"pattern-cluster-{result.model_version}-{cluster.cluster_id}"
        if kb.get_fact(fact_id) is None:
            kb.assert_fact(
                "cluster_profile",
                (result.model_version, cluster.cluster_id),
                fact_id=fact_id,
                status=FactStatus.PROPOSED,
                source=f"pattern_recognizer:{result.model_version}",
                metadata={
                    "baseline_id": result.baseline_id,
                    "sensor_profile": recognizer.sensor_profile,
                    "feature_version": result.feature_version,
                    "window_count": cluster.window_count,
                    "participant_count": cluster.participant_count,
                    "medians": dict(cluster.medians),
                    "interquartile_ranges": dict(cluster.interquartile_ranges),
                    "exercise_label_mapping": None,
                },
            )
    facts = [
        kb.assert_fact(
            "pattern_membership",
            (
                result.entity_id,
                result.observation_id,
                result.cluster_id if result.cluster_id is not None else "unassigned",
            ),
            **kwargs,
        ),
        kb.assert_fact(
            "anomaly_observation",
            (
                result.entity_id,
                result.observation_id,
                result.score,
                result.threshold,
                result.anomaly_flag,
            ),
            **kwargs,
        ),
    ]
    for reason in result.review_reasons:
        if reason != "anomaly_detected":
            facts.append(
                kb.assert_fact(
                    "pattern_review_reason",
                    (result.entity_id, result.observation_id, reason),
                    **kwargs,
                )
            )
    kb.infer()
    return replace(result, written_fact_ids=tuple(f.fact_id for f in facts))


def plan_pattern_review(
    planner: Planner,
    entity_id,
    *,
    previous_plan_id: str | None = None,
    replan_reason: str | None = None,
) -> PlannerResult | None:
    """Prepare review requests, never fabricate successful reprocessing or labels.

    Reprocessing is requested only with confirmed correctable-issue and raw-data
    evidence, and at most once per window. The caller executes the requests and
    reports outcomes before replanning. No plan action confirms a workout.
    """
    kb = planner.knowledge_base
    kb.infer()
    memberships = [
        f
        for f in kb.facts
        if f.active
        and f.polarity is Polarity.POSITIVE
        and f.predicate == "pattern_membership"
        and f.arguments[0] == entity_id
    ]
    if not memberships:
        return None
    membership = memberships[-1]
    observation = membership.arguments[1]
    flags = [
        f
        for f in kb.facts
        if f.active
        and f.predicate == "review_required"
        and f.arguments[:2] == (entity_id, observation)
    ]
    if not flags:
        return None
    checked = fact_key("pattern_context_checked", (entity_id, observation))
    requested = fact_key("pattern_review_requested", (entity_id, observation))
    unresolved = fact_key("interval_unresolved", (entity_id, observation))
    actions = [
        PlanningAction(
            "inspect-pattern-metadata",
            preconditions=frozenset({membership.key, flags[0].key}),
            add_effects=frozenset({checked}),
            metadata={"human_confirmation_required": True},
        )
    ]

    def confirmed(predicate):
        query = kb.query(P(predicate, entity_id))
        return query.status is TruthStatus.ENTAILED and any(
            f.status is FactStatus.CONFIRMED for f in query.matches
        )

    already_requested = any(
        f.active
        and f.polarity is Polarity.POSITIVE
        and f.arguments
        and f.arguments[0] == entity_id
        and f.predicate in {"reprocessing_requested", "reprocessing_attempted"}
        for f in kb.facts
    )
    review_preconditions = {checked}
    if (
        confirmed("correctable_recording_issue")
        and confirmed("raw_recording_available")
        and not already_requested
    ):
        reprocess = fact_key("reprocessing_requested", (entity_id, observation))
        actions.append(
            PlanningAction(
                "request-supported-reprocessing",
                preconditions=frozenset(
                    {
                        checked,
                        fact_key("correctable_recording_issue", (entity_id,)),
                        fact_key("raw_recording_available", (entity_id,)),
                    }
                ),
                add_effects=frozenset({reprocess}),
                metadata={
                    "executes_reprocessing": False,
                    "requires_result_before_replanning": True,
                },
            )
        )
        review_preconditions.add(reprocess)
    actions.append(
        PlanningAction(
            "request-human-pattern-review",
            preconditions=frozenset(review_preconditions),
            add_effects=frozenset({requested, unresolved}),
            metadata={"human_confirmation_required": True},
        )
    )
    predicates = {
        "pattern_membership",
        "review_required",
        "correctable_recording_issue",
        "raw_recording_available",
        "reprocessing_requested",
        "reprocessing_attempted",
        "pattern_context_checked",
        "pattern_review_requested",
        "interval_unresolved",
    }

    def scope(fact):
        return (
            fact.predicate in predicates
            and fact.arguments
            and fact.arguments[0] == entity_id
            and (
                fact.predicate
                in {
                    "correctable_recording_issue",
                    "raw_recording_available",
                    "reprocessing_requested",
                    "reprocessing_attempted",
                }
                or fact.arguments[1] == observation
            )
        )

    goal = GoalSpec(positive=frozenset({requested, unresolved}))
    kwargs = {"predicate_filter": scope, "unexplained_observations": (entity_id,)}
    if previous_plan_id is not None:
        return planner.replan(
            actions,
            goal,
            previous_plan_id=previous_plan_id,
            reason=replan_reason or "Pattern evidence changed",
            **kwargs,
        )
    return planner.plan(actions, goal, **kwargs)
