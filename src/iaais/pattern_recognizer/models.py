"""Unlabeled sensor windows and reviewable pattern observations."""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from ..classifier.models import (
    FeatureValue,
    PredictionContext,
    validate_feature_mapping,
)


@dataclass(frozen=True, slots=True)
class PatternWindow:
    """One fixed-duration window; reviewer eligibility is not an exercise label.

    ``reviewed_normal=True`` establishes legitimate reference data, False is
    a reviewed anomaly, and None is unreviewed. These outcomes are used for
    reference selection and evaluation, never as estimator targets.
    """

    entity_id: Hashable
    features: Mapping[str, FeatureValue]
    participant_id: str
    session_id: str
    interval: tuple[float, float]
    context: PredictionContext = field(default_factory=PredictionContext)
    feature_version: str = "inertial_milestone6"
    reviewed_normal: bool | None = None
    feature_fact_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        hash(self.entity_id)
        if self.entity_id is None:
            raise ValueError("entity_id must identify a window")
        for name in ("participant_id", "session_id", "feature_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if (
            len(self.interval) != 2
            or any(
                isinstance(x, bool) or not math.isfinite(float(x))
                for x in self.interval
            )
            or not 0 <= self.interval[0] < self.interval[1]
        ):
            raise ValueError("interval must have finite, increasing, nonnegative times")
        if self.reviewed_normal is not None and not isinstance(
            self.reviewed_normal, bool
        ):
            raise TypeError("reviewed_normal must be boolean or None")
        if not isinstance(self.context, PredictionContext):
            raise TypeError("context must be a PredictionContext")
        values = validate_feature_mapping(self.features)
        profile = values.get("sensor_profile")
        if profile is not None and not isinstance(profile, str):
            raise ValueError("sensor_profile metadata must be a string")
        context = self.context
        if profile is not None:
            if context.sensor_profile is not None and profile != context.sensor_profile:
                raise ValueError(
                    "Context sensor profile conflicts with feature metadata"
                )
            context = replace(context, sensor_profile=profile)
        object.__setattr__(self, "features", values)
        object.__setattr__(self, "interval", tuple(map(float, self.interval)))
        object.__setattr__(self, "context", context)
        object.__setattr__(self, "feature_fact_ids", tuple(self.feature_fact_ids))


@dataclass(frozen=True, slots=True)
class ClusterProfile:
    cluster_id: int
    window_count: int
    participant_count: int
    medians: Mapping[str, float]
    interquartile_ranges: Mapping[str, float]

    def __post_init__(self) -> None:
        for name in ("medians", "interquartile_ranges"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))


@dataclass(frozen=True, slots=True)
class PatternResult:
    """Statistical observations, always proposed and never exercise labels."""

    entity_id: Hashable
    observation_id: str
    model_version: str
    baseline_id: str
    feature_version: str
    feature_names: tuple[str, ...]
    context: PredictionContext
    interval: tuple[float, float]
    session_id: str
    feature_fingerprint: str | None
    score: float | None
    threshold: float | None
    threshold_version: str | None
    anomaly_flag: bool | None
    cluster_id: int | None
    projection: tuple[float, ...]
    review_reasons: tuple[str, ...]
    deployment_validated: bool = False
    feature_fact_ids: tuple[str, ...] = ()
    written_fact_ids: tuple[str, ...] = ()

    @property
    def review_required(self) -> bool:
        return bool(self.review_reasons)

    @property
    def status(self) -> str:
        return "REVIEW_REQUIRED" if self.review_required else "PROPOSED"

    @property
    def eligible_for_draft(self) -> bool:
        return self.deployment_validated and not self.review_required


@dataclass(frozen=True, slots=True)
class GroupRates:
    window_count: int
    participant_count: int
    scored_count: int
    flagging_rate: float | None
    legitimate_count: int
    legitimate_participant_count: int
    false_flag_rate: float | None
    reviewed_anomaly_count: int
    detection_rate: float | None
    quality_review_rate: float
    mean_participant_flagging_rate: float | None


@dataclass(frozen=True, slots=True)
class RateComparison:
    gap: float | None
    ratio: float | None
    gap_interval: tuple[float, float] | None
    ratio_interval: tuple[float, float] | None


@dataclass(frozen=True, slots=True)
class FlaggingAudit:
    overall: GroupRates
    groups: Mapping[str, GroupRates]
    comparisons: Mapping[str, RateComparison]
    false_flag_comparisons: Mapping[str, RateComparison]
    missing_demographics: Mapping[str, int]
    results: tuple[PatternResult, ...]

    def __post_init__(self) -> None:
        for name in (
            "groups",
            "comparisons",
            "false_flag_comparisons",
            "missing_demographics",
        ):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))


@dataclass(frozen=True, slots=True)
class PatternDeploymentReport:
    model_version: str
    threshold_version: str
    approved: bool
    reasons: tuple[str, ...]
    audit: FlaggingAudit
