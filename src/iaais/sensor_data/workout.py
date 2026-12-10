"""Draft whole-recording exercise matches and repetition counts for human review."""
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d


def describe_recording(record, *, peak_times=False):
    """Summarize shared sensor time on a uniform clock; do not bridge long gaps."""
    start = max(record.accelerometer.epoch_ms[0], record.gyroscope.epoch_ms[0])
    rate = min(25., record.accelerometer.measured_rate_hz, record.gyroscope.measured_rate_hz)
    empty = (None, ()) if peak_times else (None, None)
    if rate < 4 or record.duration_s < 2:
        return empty
    features = []
    candidates = []
    for stream, noise_floor in ((record.accelerometer, .04), (record.gyroscope, 4.)):
        seconds = (stream.epoch_ms - start) / 1000
        inside = (seconds >= 0) & (seconds <= record.duration_s)
        times, values = seconds[inside], stream.values[inside]
        if len(times) < 5 or not np.isfinite(values).all() or np.max(np.diff(times)) > max(.4, 3 / rate):
            return empty
        grid = np.arange(times[0], times[-1], 1 / rate)
        axes = np.column_stack([np.interp(grid, times, axis) for axis in values.T])
        smooth = gaussian_filter1d(axes, max(.5, rate * .10), axis=0)
        span = np.ptp(np.percentile(smooth, [5, 95], axis=0), axis=0)
        features.extend(np.median(smooth, axis=0))
        features.extend(span)
        for axis, amplitude in zip(smooth.T, span):
            if amplitude < noise_floor:
                continue
            peaks, _ = find_peaks(axis, prominence=max(noise_floor, amplitude * .40),
                                  distance=max(1, round(rate * .55)))
            if len(peaks) < 2:
                continue
            intervals = np.diff(grid[peaks])
            if np.max(intervals) > 5:
                continue
            variation = np.std(intervals) / np.mean(intervals)
            if variation < .35:
                candidates.append((amplitude / noise_floor / (1 + variation), tuple(grid[peaks])))
    peaks = max(candidates, key=lambda item: item[0])[1] if candidates else ()
    return np.asarray(features), peaks if peak_times else (len(peaks) or None)


def exercise_match(key, records, summaries, confirmed, library=()):
    """Compare against other clips only; labels are confirmed names or filename hints."""
    target = summaries[key][0]
    references = []
    for other, record in records.items():
        label = confirmed.get(other) or record.exercise_hint
        features = summaries[other][0]
        if other != key and label and features is not None:
            references.append((features, label.strip().casefold()))
    references.extend((features, label) for features, label in library
                      if not np.array_equal(features, target))
    return nearest_exercise(target, references)


def nearest_exercise(target, references, *, scale_floor=(.05,) * 6 + (5.,) * 6):
    references = [(features, label.strip().casefold()) for features, label in references
                  if features is not None and label and label.strip()]
    if target is None or len({label for _, label in references}) < 2:
        return None
    reference_features = np.stack([features for features, _ in references])
    scale = np.maximum(np.std(reference_features, axis=0), scale_floor)
    distances = np.sqrt(np.mean(((reference_features - target) / scale) ** 2, axis=1))
    nearest = int(np.argmin(distances))
    label = references[nearest][1]
    alternative = min(d for d, (_, name) in zip(distances, references) if name != label)
    if distances[nearest] > 1.5 or distances[nearest] >= .85 * alternative:
        return None
    return label


def recording_day(record):
    """Group by the UTC day on the sensor clock, never by the exercise filename."""
    start = max(record.accelerometer.epoch_ms[0], record.gyroscope.epoch_ms[0])
    return str(np.datetime64(int(start), "ms").astype("datetime64[D]"))


def blind_scorecard(records, summaries):
    days = {key: recording_day(record) for key, record in records.items()}
    hold_out_day = len(set(days.values())) > 1
    rows = []
    for key, target in records.items():
        expected = (target.exercise_hint or "").strip().casefold()
        references = [(summaries[other][0], record.exercise_hint)
                      for other, record in records.items()
                      if other != key and (not hold_out_day or days[other] != days[key])]
        guess = nearest_exercise(summaries[key][0], references)
        if not expected:
            outcome = "Unscored"
        elif not guess:
            outcome = "Unknown"
        else:
            outcome = "Correct" if guess == expected else "Wrong"
        rows.append({"Recording": key, "UTC day": days[key], "Filename hint": expected,
                     "Motion prediction": guess, "Result": outcome})
    return rows


def parse_library(payload):
    """Validate the portable v1 feature format before using any example."""
    if not isinstance(payload, dict) or payload.get("format") != "iaais-motion-v1":
        raise ValueError("Expected an IAAIS motion library.")
    examples = payload.get("examples")
    if not isinstance(examples, list) or len(examples) > 10000:
        raise ValueError("Invalid motion example list.")
    library = []
    for example in examples:
        if not isinstance(example, dict):
            raise ValueError("Invalid example.")
        label = example.get("exercise")
        features = np.asarray(example.get("features"), dtype=float)
        if (not isinstance(label, str) or not label.strip() or features.shape != (12,)
                or not np.isfinite(features).all()):
            raise ValueError("Each example needs an exercise and twelve finite motion features.")
        library.append((features, label.strip()))
    return library
