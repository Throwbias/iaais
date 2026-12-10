"""MetaBase CSV import with explicit units and independent sensor clocks.

Use epoch timestamps to align streams. Elapsed time starts separately in each
export and must not be treated as a common origin. No ZIP members are extracted,
and conflicting exports are reported rather than silently selected.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from zipfile import ZipFile

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ..classifier import PreparedInertialWindow

EXPORT_NAME = re.compile(
    r"^(?P<base>.+)_(?P<kind>Accelerometer|Gyroscope)_"
    r"(?P<rate>[0-9]+(?:\.[0-9]+)?)Hz_(?P<version>[^/]+)\.csv$"
)


@dataclass(frozen=True, slots=True)
class MetaMotionStream:
    source_name: str
    kind: str
    unit: str
    advertised_rate_hz: float
    epoch_ms: np.ndarray
    values: np.ndarray

    @property
    def measured_rate_hz(self) -> float:
        return float(1000 / np.median(np.diff(self.epoch_ms)))


@dataclass(frozen=True, slots=True)
class RecordingImportIssue:
    recording_key: str
    reason: str
    source_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MetaMotionRecording:
    recording_key: str
    accelerometer: MetaMotionStream
    gyroscope: MetaMotionStream
    participant_hint: str | None
    exercise_hint: str | None

    @property
    def duration_s(self) -> float:
        start = max(self.accelerometer.epoch_ms[0], self.gyroscope.epoch_ms[0])
        end = min(self.accelerometer.epoch_ms[-1], self.gyroscope.epoch_ms[-1])
        return max(0.0, float((end - start) / 1000))

    def prepare_window(
        self,
        start_s: float,
        duration_s: float,
        *,
        sample_rate_hz: float | None = None,
        lowpass_hz: float = 5.0,
    ) -> PreparedInertialWindow:
        """Prepare one window relative to the streams' common overlap start.

        Each stream is filtered on its native grid before common resampling.
        The default target is the slower advertised rate, avoiding invented
        sampling bandwidth. Small interior gaps are visible in quality metadata;
        more than 10% missing samples or a long gap requires review.
        """
        if (
            any(
                isinstance(x, bool) or not math.isfinite(float(x))
                for x in (start_s, duration_s, lowpass_hz)
            )
            or start_s < 0
            or duration_s <= 0
            or lowpass_hz <= 0
        ):
            raise ValueError("Window bounds and cutoff must be finite and positive")
        rate = (
            min(
                self.accelerometer.advertised_rate_hz, self.gyroscope.advertised_rate_hz
            )
            if sample_rate_hz is None
            else sample_rate_hz
        )
        if isinstance(rate, bool) or not math.isfinite(rate) or rate <= 0:
            raise ValueError("sample_rate_hz must be finite and positive")
        native_limit = min(
            self.accelerometer.advertised_rate_hz, self.gyroscope.advertised_rate_hz
        )
        if rate > native_limit * (1 + 1e-8):
            raise ValueError("Target rate cannot exceed the slower native sensor rate")
        origin_ms = float(
            max(self.accelerometer.epoch_ms[0], self.gyroscope.epoch_ms[0])
        )
        if start_s + duration_s > self.duration_s + 1e-8:
            raise ValueError(
                "REVIEW_REQUIRED: window exceeds the common recording overlap"
            )
        target = start_s + np.arange(math.floor(duration_s * rate + 1e-8) + 1) / rate
        if len(target) < 16:
            raise ValueError(
                "REVIEW_REQUIRED: window has too few samples for filtering"
            )
        prepared, missing_fractions = [], []
        for stream in (self.accelerometer, self.gyroscope):
            times = (stream.epoch_ms - origin_ms) / 1000
            period = 1 / stream.advertised_rate_hz
            # One bracketing sample on each side permits alignment without
            # constant-value extrapolation at shifted stream boundaries.
            left = max(0, np.searchsorted(times, start_s, side="right") - 1)
            right = min(
                len(times),
                np.searchsorted(times, start_s + duration_s, side="left") + 1,
            )
            stamps, values = times[left:right], stream.values[left:right].copy()
            valid = np.isfinite(values).all(axis=1)
            if (
                len(stamps) < 16
                or stamps[0] > target[0]
                or stamps[-1] < target[-1]
                or not valid[0]
                or not valid[-1]
            ):
                raise ValueError("REVIEW_REQUIRED: missing window boundary samples")
            expected = max(len(stamps), round((stamps[-1] - stamps[0]) / period) + 1)
            missing = (expected - len(stamps) + int(np.sum(~valid))) / expected
            gaps = np.diff(stamps[valid])
            if (
                missing > 0.10
                or len(gaps) == 0
                or max(gaps) > max(3 * period, 0.25) + 1e-8
            ):
                raise ValueError(
                    "REVIEW_REQUIRED: excessive missing samples or long sensor gap"
                )
            missing_fractions.append(float(missing))
            grid = np.linspace(stamps[0], stamps[-1], expected)
            native_rate = (expected - 1) / (stamps[-1] - stamps[0])
            aligned = np.column_stack(
                [
                    np.interp(grid, stamps[valid], values[valid, axis])
                    for axis in range(3)
                ]
            )
            if stream.unit == "g":
                aligned *= 9.80665
            elif stream.unit == "deg/s":
                aligned = np.deg2rad(aligned)
            cutoff = min(lowpass_hz, 0.4 * min(rate, native_rate))
            try:
                filtered = sosfiltfilt(
                    butter(4, cutoff, fs=native_rate, output="sos"), aligned, axis=0
                )
            except ValueError as exc:
                raise ValueError(
                    "REVIEW_REQUIRED: window is too short for filtering"
                ) from exc
            output = np.column_stack(
                [np.interp(target, grid, filtered[:, axis]) for axis in range(3)]
            )
            output.setflags(write=False)
            prepared.append(output)
        return PreparedInertialWindow(
            prepared[0],
            prepared[1],
            float(rate),
            max(missing_fractions),
            (float(target[0]), float(target[-1])),
        )


@dataclass(frozen=True, slots=True)
class MetaMotionArchive:
    recordings: tuple[MetaMotionRecording, ...]
    issues: tuple[RecordingImportIssue, ...]
    csv_count: int
    recording_group_count: int


def _read_stream(name: str, content: bytes, kind: str, rate: float) -> MetaMotionStream:
    unit = "g" if kind == "Accelerometer" else "deg/s"
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
    fields = reader.fieldnames or []
    required = ["epoch (ms)", *(f"{axis}-axis ({unit})" for axis in "xyz")]
    if not set(required).issubset(fields) or len(set(fields)) != len(fields):
        raise ValueError("Unexpected MetaBase timestamp or axis-unit headers")
    rows = list(reader)
    if len(rows) < 2:
        raise ValueError("Sensor export requires at least two samples")
    try:
        times = np.array([float(row[required[0]]) for row in rows])
        values = np.array(
            [[float(row[column]) for column in required[1:]] for row in rows]
        )
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError("Malformed numeric sensor values") from exc
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Epoch timestamps must be finite and strictly increasing")
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Advertised sensor rate must be positive")
    measured = 1000 / np.median(np.diff(times))
    if abs(measured - rate) / rate > 0.10:
        raise ValueError("Advertised and measured sensor rates disagree")
    times.setflags(write=False)
    values.setflags(write=False)
    return MetaMotionStream(name, kind, unit, rate, times, values)


def load_metamotion_zip(
    path: str | Path | BinaryIO, *, maximum_uncompressed_bytes: int = 100_000_000
) -> MetaMotionArchive:
    """Inspect an archive and pair unambiguous accelerometer/gyroscope exports.

    Filename participant/exercise tags remain unverified hints. Duplicate
    recording exports are excluded as a group, even when one version is
    incomplete. They must not create artificial independent sessions or people.
    """
    grouped = defaultdict(lambda: defaultdict(list))
    issues, invalid, csv_count = [], set(), 0
    with ZipFile(path) as archive:
        entries = [
            info
            for info in archive.infolist()
            if not info.is_dir()
            and not any(
                p.startswith(".") or p == "__MACOSX"
                for p in PurePosixPath(info.filename).parts
            )
            and info.filename.lower().endswith(".csv")
        ]
        if sum(info.file_size for info in entries) > maximum_uncompressed_bytes:
            raise ValueError("Archive exceeds the configured uncompressed size limit")
        for info in entries:
            csv_count += 1
            match = EXPORT_NAME.match(info.filename)
            if match is None:
                issues.append(
                    RecordingImportIssue(
                        info.filename, "unrecognized_export_name", (info.filename,)
                    )
                )
                continue
            key, kind = match.group("base", "kind")
            try:
                stream = _read_stream(
                    info.filename, archive.read(info), kind, float(match.group("rate"))
                )
                grouped[key][kind].append(stream)
            except (ValueError, UnicodeError) as exc:
                invalid.add(key)
                grouped[key]
                issues.append(RecordingImportIssue(key, str(exc), (info.filename,)))
    recordings = []
    for key, streams in sorted(grouped.items()):
        names = tuple(s.source_name for values in streams.values() for s in values)
        if key in invalid:
            continue
        if any(len(values) > 1 for values in streams.values()):
            issues.append(
                RecordingImportIssue(key, "ambiguous_alternate_exports", names)
            )
            continue
        if set(streams) != {"Accelerometer", "Gyroscope"}:
            issues.append(
                RecordingImportIssue(key, "missing_paired_sensor_stream", names)
            )
            continue
        filename = PurePosixPath(key).name.split("_MetaWear_", 1)[0]
        hints = filename.split("-")
        recording = MetaMotionRecording(
            key,
            streams["Accelerometer"][0],
            streams["Gyroscope"][0],
            hints[0] if len(hints) >= 2 else None,
            hints[1] if len(hints) >= 2 else None,
        )
        if recording.duration_s <= 0:
            issues.append(
                RecordingImportIssue(
                    key, "sensor_streams_have_no_common_overlap", names
                )
            )
            continue
        recordings.append(recording)
    return MetaMotionArchive(tuple(recordings), tuple(issues), csv_count, len(grouped))
