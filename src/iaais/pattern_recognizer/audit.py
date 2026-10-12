"""Participant-level resampling of flagging and legitimate false-flag rates."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

from .models import (
    FlaggingAudit,
    GroupRates,
    PatternResult,
    PatternWindow,
    RateComparison,
)


def _rates(rows: Sequence[tuple[PatternWindow, PatternResult]]) -> GroupRates:
    scored = [(w, r) for w, r in rows if r.anomaly_flag is not None]
    legitimate = [(w, r) for w, r in scored if w.reviewed_normal is True]
    anomalies = [(w, r) for w, r in scored if w.reviewed_normal is False]
    people = defaultdict(list)
    for w, r in scored:
        people[w.participant_id].append(bool(r.anomaly_flag))

    def rate(subset):
        return float(np.mean([r.anomaly_flag for _, r in subset])) if subset else None

    return GroupRates(
        window_count=len(rows),
        participant_count=len({w.participant_id for w, _ in rows}),
        scored_count=len(scored),
        flagging_rate=rate(scored),
        legitimate_count=len(legitimate),
        legitimate_participant_count=len({w.participant_id for w, _ in legitimate}),
        false_flag_rate=rate(legitimate),
        reviewed_anomaly_count=len(anomalies),
        detection_rate=rate(anomalies),
        quality_review_rate=(len(rows) - len(scored)) / len(rows) if rows else 0.0,
        mean_participant_flagging_rate=float(
            np.mean([np.mean(v) for v in people.values()])
        )
        if people
        else None,
    )


def _comparison(groups, *, legitimate_only, bootstrap_samples, rng):
    people_by_group = []
    for rows in groups:
        people = defaultdict(list)
        for window, result in rows:
            if result.anomaly_flag is None:
                continue
            if legitimate_only and window.reviewed_normal is not True:
                continue
            people[window.participant_id].append(bool(result.anomaly_flag))
        people_by_group.append(
            tuple((sum(flags), len(flags)) for _, flags in sorted(people.items()))
        )
    if len(groups) < 2 or any(not people for people in people_by_group):
        return RateComparison(None, None, None, None)

    def measures(rates):
        low, high = min(rates), max(rates)
        return high - low, high / low if low > 0 else None

    rates = [sum(x[0] for x in p) / sum(x[1] for x in p) for p in people_by_group]
    gap, ratio = measures(rates)
    gaps, ratios = [], []
    # Each draw resamples whole people within each demographic group. Windows
    # from the same person are never treated as independent confidence evidence.
    if bootstrap_samples and all(len(p) >= 2 for p in people_by_group):
        for _ in range(bootstrap_samples):
            sampled_rates = []
            for people in people_by_group:
                sample = [people[i] for i in rng.integers(0, len(people), len(people))]
                sampled_rates.append(
                    sum(x[0] for x in sample) / sum(x[1] for x in sample)
                )
            sample_gap, sample_ratio = measures(sampled_rates)
            gaps.append(sample_gap)
            ratios.append(sample_ratio)

    def interval(values):
        return (
            tuple(map(float, np.quantile(values, [0.025, 0.975]))) if values else None
        )

    return RateComparison(
        gap,
        ratio,
        interval(gaps),
        interval(ratios) if ratios and all(x is not None for x in ratios) else None,
    )


def audit_flagging(
    windows: Sequence[PatternWindow],
    results: Sequence[PatternResult],
    *,
    required_subgroups: Mapping[str, Sequence[str]],
    bootstrap_samples: int = 200,
    random_state: int = 0,
) -> FlaggingAudit:
    """Report detector disparities separately from unscorable quality cases.

    This is an assessment, not a fairness guarantee. Review outcomes must be
    independently established before examining the detector's flags.
    """
    if not windows or len(windows) != len(results):
        raise ValueError("Audit requires nonempty, aligned windows and results")
    if (
        isinstance(bootstrap_samples, bool)
        or not isinstance(bootstrap_samples, int)
        or bootstrap_samples < 0
    ):
        raise ValueError("bootstrap_samples must be a nonnegative integer")
    if len({w.entity_id for w in windows}) != len(windows):
        raise ValueError("Audit window IDs must be unique")
    if len({(r.model_version, r.threshold_version) for r in results}) != 1:
        raise ValueError("Audit results must use one frozen model and threshold")
    rows = tuple(zip(windows, results))
    for window, result in rows:
        if (window.entity_id, window.session_id, window.interval, window.context) != (
            result.entity_id,
            result.session_id,
            result.interval,
            result.context,
        ):
            raise ValueError("Audit result does not match its window")
    groups, comparisons, false_comparisons, missing = {}, {}, {}, {}
    rng = np.random.default_rng(random_state)
    for dimension, categories in required_subgroups.items():
        if not isinstance(dimension, str) or not dimension.strip():
            raise ValueError("Audit dimensions must be non-empty strings")
        categories = tuple(categories)
        if (
            not categories
            or len(set(categories)) != len(categories)
            or any(not isinstance(c, str) or not c.strip() for c in categories)
        ):
            raise ValueError("Declare distinct, nonempty audit categories")
        known = {}
        for window in windows:
            category = window.context.subgroups.get(dimension)
            if category is not None:
                previous = known.setdefault(window.participant_id, category)
                if previous != category:
                    raise ValueError("One participant has conflicting audit groups")
        missing[dimension] = sum(
            w.context.subgroups.get(dimension) not in categories for w in windows
        )
        grouped_rows = [
            [(w, r) for w, r in rows if w.context.subgroups.get(dimension) == category]
            for category in categories
        ]
        for category, subset in zip(categories, grouped_rows):
            groups[f"{dimension}:{category}"] = _rates(subset)
        comparisons[dimension] = _comparison(
            grouped_rows,
            legitimate_only=False,
            bootstrap_samples=bootstrap_samples,
            rng=rng,
        )
        false_comparisons[dimension] = _comparison(
            grouped_rows,
            legitimate_only=True,
            bootstrap_samples=bootstrap_samples,
            rng=rng,
        )
    return FlaggingAudit(
        _rates(rows), groups, comparisons, false_comparisons, missing, tuple(results)
    )
