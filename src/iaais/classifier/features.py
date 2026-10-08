"""Inertial feature engineering and Knowledge Base feature extraction."""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ..knowledge_base import Fact, FactStatus, KnowledgeBase, Polarity
from .models import (
    FeatureFactSpec,
    FeatureValue,
    FeatureVector,
    validate_feature_mapping,
)


class InertialFeatureEngineer:
    """Build a compact, interpretable feature vector from one sensor window.

    Milestone 6 uses 25 predictors plus sampling/profile metadata. Use
    prepare_inertial_window to align, convert units, resample, and filter first.
    The optional legacy feature set preserves the earlier notebook interface.
    """

    def __init__(
        self,
        *,
        feature_set: str = "milestone6",
        cadence_range_hz: tuple[float, float] = (0.25, 3.0),
    ) -> None:
        if feature_set not in {"milestone6", "legacy"}:
            raise ValueError("feature_set must be milestone6 or legacy")
        low, high = cadence_range_hz
        if not math.isfinite(low) or not math.isfinite(high) or not 0 < low < high:
            raise ValueError("cadence_range_hz must be finite, positive and increasing")
        self.feature_set = feature_set
        self.cadence_range_hz = (low, high)

    def transform(
        self,
        accelerometer: Sequence[Sequence[float]] | np.ndarray,
        gyroscope: Sequence[Sequence[float]] | np.ndarray,
        *,
        sample_rate_hz: float,
        sensor_profile: str | None = None,
    ) -> Mapping[str, FeatureValue]:
        """Return axis statistics and magnitude summaries for an N x 3 window."""

        acceleration = self._as_window(accelerometer, "accelerometer")
        rotation = self._as_window(gyroscope, "gyroscope")
        if len(acceleration) != len(rotation):
            raise ValueError(
                "Accelerometer and gyroscope windows must have equal sample counts"
            )
        if isinstance(sample_rate_hz, bool):
            raise TypeError("sample_rate_hz must be numeric")
        rate = float(sample_rate_hz)
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError("sample_rate_hz must be finite and greater than zero")
        if sensor_profile is not None and (
            not isinstance(sensor_profile, str) or not sensor_profile.strip()
        ):
            raise ValueError("sensor_profile must be a non-empty string when supplied")

        features: dict[str, FeatureValue] = {
            "sample_count": len(acceleration),
            "sample_rate_hz": rate,
            "window_duration_s": (len(acceleration) - 1) / rate,
        }
        if self.feature_set == "legacy":
            self._axis_features(features, "accelerometer", acceleration)
            self._axis_features(features, "gyroscope", rotation)
            self._magnitude_features(features, "accelerometer", acceleration)
            self._magnitude_features(features, "gyroscope", rotation)
            features["accelerometer_sma"] = float(
                np.mean(np.sum(np.abs(acceleration), axis=1))
            )
            features["gyroscope_sma"] = float(np.mean(np.sum(np.abs(rotation), axis=1)))
        else:
            self._milestone_features(features, acceleration, rotation, rate)
        if sensor_profile is not None:
            features["sensor_profile"] = sensor_profile.strip()
        return validate_feature_mapping(features)

    def _milestone_features(self, features, acceleration, rotation, rate) -> None:
        count = len(rotation)
        frequencies = np.fft.rfftfreq(count, d=1 / rate)
        low, high = self.cadence_range_hz
        for name, values in (("accelerometer", acceleration), ("gyroscope", rotation)):
            for index, axis in enumerate(("x", "y", "z")):
                series = values[:, index]
                spectrum = np.abs(np.fft.rfft(series - np.mean(series))) ** 2 / count**2
                weights = np.full(len(spectrum), 2.0)
                weights[0] = 1.0
                if count % 2 == 0:
                    weights[-1] = 1.0
                prefix = f"{name}_{axis}"
                features[f"{prefix}_mean"] = float(np.mean(series))
                features[f"{prefix}_range"] = float(np.ptp(series))
                features[f"{prefix}_low_frequency_energy"] = float(
                    np.sum(
                        spectrum[(frequencies > 0) & (frequencies <= high)]
                        * weights[(frequencies > 0) & (frequencies <= high)]
                    )
                )
        features["gyroscope_magnitude_rms"] = float(
            np.sqrt(np.mean(np.sum(rotation**2, axis=1)))
        )
        features["accelerometer_magnitude_variance"] = float(
            np.var(np.linalg.norm(acceleration, axis=1))
        )
        # Choose the axis with the strongest variation. Magnitude alone can
        # double a signed signal's frequency and discard directional cadence.
        principal = rotation[:, int(np.argmax(np.var(rotation, axis=0)))]
        principal = principal - np.mean(principal)
        power = np.abs(np.fft.rfft(principal)) ** 2
        candidates = np.flatnonzero((frequencies >= low) & (frequencies <= high))
        features["gyroscope_dominant_frequency_hz"] = (
            float(frequencies[candidates[np.argmax(power[candidates])]])
            if len(candidates) and np.sum(principal**2) > 1e-12
            else 0.0
        )
        correlation = np.correlate(principal, principal, mode="full")[count - 1 :]
        lag_min = max(1, math.ceil(rate / high))
        lag_max = min(count - 1, math.floor(rate / low))
        features["gyroscope_autocorrelation_peak"] = (
            float(np.max(correlation[lag_min : lag_max + 1]) / correlation[0])
            if lag_min <= lag_max and correlation[0] > 1e-12
            else 0.0
        )
        for i, j, label in ((0, 1, "xy"), (0, 2, "xz"), (1, 2, "yz")):
            features[f"gyroscope_correlation_{label}"] = (
                float(np.corrcoef(rotation[:, i], rotation[:, j])[0, 1])
                if np.std(rotation[:, i]) > 1e-12 and np.std(rotation[:, j]) > 1e-12
                else 0.0
            )

    @staticmethod
    def _as_window(
        values: Sequence[Sequence[float]] | np.ndarray, name: str
    ) -> np.ndarray:
        try:
            array = np.asarray(values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name} must be a numeric array with shape (samples, 3)"
            ) from exc
        if array.ndim != 2 or array.shape[1] != 3 or array.shape[0] < 2:
            raise ValueError(
                f"{name} must have shape (samples, 3) with at least two samples"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"{name} values must all be finite")
        return array

    @staticmethod
    def _axis_features(
        features: dict[str, FeatureValue], name: str, values: np.ndarray
    ) -> None:
        for index, axis in enumerate(("x", "y", "z")):
            series = values[:, index]
            prefix = f"{name}_{axis}"
            features[f"{prefix}_mean"] = float(np.mean(series))
            features[f"{prefix}_std"] = float(np.std(series, ddof=0))
            features[f"{prefix}_rms"] = float(np.sqrt(np.mean(np.square(series))))
            features[f"{prefix}_min"] = float(np.min(series))
            features[f"{prefix}_max"] = float(np.max(series))
            features[f"{prefix}_range"] = float(np.ptp(series))

    @staticmethod
    def _magnitude_features(
        features: dict[str, FeatureValue], name: str, values: np.ndarray
    ) -> None:
        magnitude = np.linalg.norm(values, axis=1)
        features[f"{name}_magnitude_mean"] = float(np.mean(magnitude))
        features[f"{name}_magnitude_std"] = float(np.std(magnitude, ddof=0))
        features[f"{name}_magnitude_rms"] = float(
            np.sqrt(np.mean(np.square(magnitude)))
        )
        features[f"{name}_magnitude_min"] = float(np.min(magnitude))
        features[f"{name}_magnitude_max"] = float(np.max(magnitude))
        features[f"{name}_magnitude_range"] = float(np.ptp(magnitude))


class KnowledgeBaseFeatureExtractor:
    """Read configured, active scalar feature facts for one entity/window."""

    def __init__(self, specs: Iterable[FeatureFactSpec] | None = None) -> None:
        self.specs = tuple(
            specs
            if specs is not None
            else (
                FeatureFactSpec(
                    predicate="sensor_feature",
                    entity_argument_index=0,
                    name_argument_index=1,
                    value_argument_index=2,
                ),
            )
        )
        if not self.specs:
            raise ValueError("At least one FeatureFactSpec is required")

    def extract(
        self, knowledge_base: KnowledgeBase, entity_id: Hashable
    ) -> FeatureVector:
        """Collect feature values and source fact IDs, rejecting disagreements."""

        values: dict[str, FeatureValue] = {}
        source_ids: list[str] = []
        for fact in knowledge_base.facts:
            for spec in self.specs:
                if (
                    fact.predicate != spec.predicate
                    or fact.status not in spec.accepted_statuses
                ):
                    continue
                if fact.polarity is not Polarity.POSITIVE:
                    continue
                required_index = max(
                    spec.entity_argument_index,
                    spec.value_argument_index,
                    spec.name_argument_index
                    if spec.name_argument_index is not None
                    else 0,
                )
                if len(fact.arguments) <= required_index:
                    continue
                if fact.arguments[spec.entity_argument_index] != entity_id:
                    continue
                feature_name = (
                    spec.feature_name
                    if spec.feature_name is not None
                    else fact.arguments[spec.name_argument_index]  # type: ignore[index]
                )
                if not isinstance(feature_name, str) or not feature_name.strip():
                    raise ValueError(
                        f"Feature fact {fact.fact_id!r} has an invalid feature name"
                    )
                value = fact.arguments[spec.value_argument_index]
                checked = validate_feature_mapping({feature_name: value})[feature_name]
                if feature_name in values and values[feature_name] != checked:
                    raise ValueError(
                        f"Conflicting Knowledge Base values for feature {feature_name!r} "
                        f"on entity {entity_id!r}"
                    )
                values[feature_name] = checked
                if fact.fact_id and fact.fact_id not in source_ids:
                    source_ids.append(fact.fact_id)
        if not values:
            raise KeyError(f"No accepted feature facts found for entity {entity_id!r}")
        return FeatureVector(
            entity_id=entity_id, values=values, fact_ids=tuple(source_ids)
        )


@dataclass(frozen=True, slots=True)
class PreparedInertialWindow:
    accelerometer: np.ndarray
    gyroscope: np.ndarray
    sample_rate_hz: float
    missing_sample_fraction: float
    interval: tuple[float, float]


def prepare_inertial_window(
    timestamps: Sequence[float],
    accelerometer,
    gyroscope,
    *,
    sample_rate_hz: float = 50.0,
    accelerometer_unit: str = "m/s2",
    gyroscope_unit: str = "rad/s",
    lowpass_hz: float = 5.0,
) -> PreparedInertialWindow:
    """Prepare one time-bounded window with a shared timestamp per sensor row.

    Placement must be standardized during collection. Short windows, missing
    boundary samples, or more than 10% lost/invalid samples require review.
    Small interior gaps are interpolated; their fraction remains visible.
    Fixed-duration segmentation of a recording belongs to the caller.
    """

    times = np.asarray(timestamps, dtype=float)
    acceleration, rotation = (
        np.asarray(accelerometer, dtype=float),
        np.asarray(gyroscope, dtype=float),
    )
    if (
        times.ndim != 1
        or len(times) < 16
        or acceleration.shape != (len(times), 3)
        or rotation.shape != (len(times), 3)
    ):
        raise ValueError(
            "REVIEW_REQUIRED: timestamped windows need at least 16 matching three-axis samples"
        )
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Timestamps must be finite and strictly increasing")
    if (
        isinstance(sample_rate_hz, bool)
        or not math.isfinite(sample_rate_hz)
        or sample_rate_hz <= 0
    ):
        raise ValueError("sample_rate_hz must be finite and positive")
    if isinstance(lowpass_hz, bool) or not math.isfinite(lowpass_hz) or lowpass_hz <= 0:
        raise ValueError("lowpass_hz must be finite and positive")
    if accelerometer_unit not in {"m/s2", "g"} or gyroscope_unit not in {
        "rad/s",
        "deg/s",
    }:
        raise ValueError("Supported units are m/s2 or g and rad/s or deg/s")
    invalid = ~np.isfinite(acceleration).all(axis=1) | ~np.isfinite(rotation).all(
        axis=1
    )
    nominal_rate = 1.0 / np.median(np.diff(times))
    expected_count = max(len(times), round((times[-1] - times[0]) * nominal_rate) + 1)
    missing = (expected_count - len(times) + int(np.sum(invalid))) / expected_count
    if missing > 0.10 or invalid[0] or invalid[-1]:
        raise ValueError(
            "REVIEW_REQUIRED: excessive missing samples or missing window boundaries"
        )
    if accelerometer_unit == "g":
        acceleration = acceleration * 9.80665
    if gyroscope_unit == "deg/s":
        rotation = np.deg2rad(rotation)
    source_grid = np.linspace(times[0], times[-1], expected_count)
    source_rate = (expected_count - 1) / (times[-1] - times[0])
    cutoff = min(lowpass_hz, 0.4 * min(sample_rate_hz, source_rate))
    sos = butter(4, cutoff, fs=source_rate, output="sos")
    target = (
        times[0]
        + np.arange(math.floor((times[-1] - times[0]) * sample_rate_hz) + 1)
        / sample_rate_hz
    )
    if len(target) < 16:
        raise ValueError("REVIEW_REQUIRED: resampling leaves too few samples")
    prepared = []
    for values in (acceleration, rotation):
        aligned = np.column_stack(
            [
                np.interp(source_grid, times[~invalid], values[~invalid, axis])
                for axis in range(3)
            ]
        )
        try:
            filtered = sosfiltfilt(sos, aligned, axis=0)
        except ValueError as exc:
            raise ValueError(
                "REVIEW_REQUIRED: window is too short for filtering"
            ) from exc
        output = np.column_stack(
            [np.interp(target, source_grid, filtered[:, axis]) for axis in range(3)]
        )
        output.setflags(write=False)
        prepared.append(output)
    return PreparedInertialWindow(
        *prepared,
        float(sample_rate_hz),
        float(missing),
        (float(times[0]), float(times[-1])),
    )


def write_sensor_features_to_knowledge_base(
    knowledge_base: KnowledgeBase,
    entity_id: Hashable,
    features: Mapping[str, Any],
    *,
    source: str = "feature_engineer",
    status: FactStatus = FactStatus.PROPOSED,
    observed_at: str | None = None,
    interval: tuple[float, float] | None = None,
    provenance: Iterable[str] = (),
    feature_version: str = "inertial-v2",
) -> tuple[Fact, ...]:
    """Store engineered features as sensor_feature(window, name, value) facts."""

    if not source or not source.strip():
        raise ValueError("source must not be empty")
    checked = validate_feature_mapping(features)
    timestamp = observed_at or datetime.now(timezone.utc).isoformat()
    support = tuple(provenance)
    return tuple(
        knowledge_base.assert_fact(
            "sensor_feature",
            (entity_id, name, value),
            confidence=1.0,
            status=status,
            source=source,
            observed_at=timestamp,
            interval=interval,
            provenance=support,
            metadata={"feature_version": feature_version},
        )
        for name, value in checked.items()
    )
