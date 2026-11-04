"""Shared, fail-closed contracts for the proposed learned modules."""
from dataclasses import dataclass
from math import isfinite, log
from typing import Mapping

@dataclass(frozen=True)
class ReviewDecision:
    label: str
    confidence: float
    entropy: float
    status: str
    reasons: tuple[str, ...]
    eligible_for_draft: bool


def review_distribution(probabilities: Mapping[str, float], *, threshold=0.8,
                        calibrated=False, validated=False, quality_flags=()):
    """Evaluate a normalized distribution without promoting it to confirmed fact."""
    if not probabilities or any(not isfinite(p) or p < 0 or p > 1 for p in probabilities.values()):
        raise ValueError('Expected finite probabilities in [0, 1]')
    if abs(sum(probabilities.values()) - 1) > 1e-6:
        raise ValueError('Probabilities must sum to one')
    if not 0 <= threshold <= 1:
        raise ValueError('Invalid confidence threshold')
    label = max(probabilities, key=probabilities.get)
    confidence = probabilities[label]
    entropy = (-sum(p * log(p) for p in probabilities.values() if p) / log(len(probabilities))
               if len(probabilities) > 1 else 0.0)
    reasons = list(quality_flags)
    if not calibrated: reasons.append('uncalibrated')
    if not validated: reasons.append('deployment_not_validated')
    if confidence < threshold: reasons.append('low_confidence')
    if entropy > .75: reasons.append('high_entropy')
    return ReviewDecision(label, confidence, entropy,
                          'REVIEW_REQUIRED' if reasons else 'PROPOSED',
                          tuple(reasons), not reasons)


def validate_sensor_profile(*, sample_rate_hz, native_rate_hz, duration_s=4,
                            missing_fraction=0, quality_flags=()):
    values = (sample_rate_hz, native_rate_hz, duration_s, missing_fraction)
    if not all(isfinite(v) for v in values): raise ValueError('Nonfinite sensor metadata')
    if min(sample_rate_hz, native_rate_hz, duration_s) <= 0: raise ValueError('Invalid sensor profile')
    if sample_rate_hz > native_rate_hz: raise ValueError('Upsampling cannot restore missing signal information')
    if not 0 <= missing_fraction <= .1 or quality_flags: raise ValueError('Recording requires quality review')
    count = sample_rate_hz * duration_s
    if count != int(count): raise ValueError('Window must contain an integral sample count')
    return int(count)
