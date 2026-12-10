"""Prepare shared-clock sensor traces for recording playback."""

import numpy as np


MAX_TRACE_POINTS = 900


def _trace(stream, start, duration, *, center=False):
    seconds = (stream.epoch_ms - start) / 1000
    inside = (seconds >= 0) & (seconds <= duration)
    times = seconds[inside]
    if not len(times):
        return []

    x, y, z = stream.values[inside].T
    with np.errstate(over="ignore", invalid="ignore"):
        magnitude = np.hypot(np.hypot(x, y), z)
    finite = np.isfinite(magnitude)
    if center and finite.any():
        magnitude -= np.median(magnitude[finite])

    gap_limit = max(.4, 3 / stream.measured_rate_hz)
    gaps = (np.diff(times) > gap_limit) | ~finite[:-1] | ~finite[1:]
    # Keep room for a break marker between any two selected samples.
    limit = MAX_TRACE_POINTS // 2 if gaps.any() else MAX_TRACE_POINTS
    indices = np.linspace(0, len(times) - 1, min(len(times), limit), dtype=int)
    trace = []
    previous = indices[0]
    for index in indices:
        if finite[previous] and finite[index] and gaps[previous:index].any():
            trace.append([float((times[previous] + times[index]) / 2), None])
        trace.append([float(times[index]), float(magnitude[index]) if finite[index] else None])
        previous = index
    return trace


def playback_data(record, peaks):
    """Return display traces and estimated peak times in shared recording seconds.

    Acceleration is the signed change in vector magnitude from the clip median.
    Rotation is angular velocity magnitude. Values retain the source sensor units.
    A null amplitude marks a discontinuity in a trace.
    """
    start = max(record.accelerometer.epoch_ms[0], record.gyroscope.epoch_ms[0])
    duration = float(record.duration_s)
    return {
        "duration": duration,
        "peaks": [float(peak) for peak in peaks if 0 <= peak <= duration],
        "acceleration": _trace(record.accelerometer, start, duration, center=True),
        "rotation": _trace(record.gyroscope, start, duration),
    }
