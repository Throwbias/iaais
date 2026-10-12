"""Unsupervised pattern discovery and reviewable novelty detection."""

from .audit import audit_flagging
from .integration import (
    plan_pattern_review,
    record_pattern_result,
    register_pattern_rules,
)
from .models import (
    ClusterProfile,
    FlaggingAudit,
    GroupRates,
    PatternDeploymentReport,
    PatternResult,
    PatternWindow,
    RateComparison,
)
from .recognizer import DEFAULT_FEATURES, PatternRecognizer

__all__ = [
    "ClusterProfile",
    "DEFAULT_FEATURES",
    "FlaggingAudit",
    "GroupRates",
    "PatternDeploymentReport",
    "PatternRecognizer",
    "PatternResult",
    "PatternWindow",
    "RateComparison",
    "audit_flagging",
    "plan_pattern_review",
    "record_pattern_result",
    "register_pattern_rules",
]
