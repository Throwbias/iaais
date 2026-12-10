"""Audit isolated wrist-sensor spikes without changing the source ZIP."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import RobustScaler

from iaais.sensor_data import load_metamotion_zip
from iaais.sensor_data.workout import blind_scorecard, describe_recording


def clean_stream(stream):
    """Replace only single-sample excursions between two agreeing neighbours."""
    values = stream.values
    cleaned = values.copy()
    dt = np.diff(stream.epoch_ms)
    cadence = np.median(dt)
    # Conservative engineering floors in native units, not calibrated fault limits.
    floor = 0.25 if stream.kind == "Accelerometer" else 25.0
    steps = np.diff(values, axis=0)
    mad = np.median(np.abs(steps - np.median(steps, axis=0)), axis=0)
    threshold = np.maximum(floor, 8 * 1.4826 * mad)
    regular = (dt[:-1] < 1.5 * cadence) & (dt[1:] < 1.5 * cadence)
    reverses = steps[:-1] * steps[1:] < 0
    large = np.minimum(np.abs(steps[:-1]), np.abs(steps[1:])) > threshold
    neighbours_agree = np.abs(values[2:] - values[:-2]) < threshold / 2
    mask = np.zeros(values.shape, dtype=bool)
    mask[1:-1] = regular[:, None] & reverses & large & neighbours_agree
    # A burst of adjacent candidates is not an isolated spike.
    adjacent = np.zeros_like(mask)
    adjacent[1:] |= mask[:-1]
    adjacent[:-1] |= mask[1:]
    mask &= ~adjacent
    fraction = (dt[:-1] / (dt[:-1] + dt[1:]))[:, None]
    interpolated = values[:-2] + fraction * (values[2:] - values[:-2])
    np.copyto(cleaned[1:-1], interpolated, where=mask[1:-1])
    return replace(stream, values=cleaned), mask


def motion_groups(summaries):
    usable = [(key, summary[0]) for key, summary in summaries.items() if summary[0] is not None]
    if len(usable) < 3:
        return {}
    keys, features = zip(*usable)
    matrix = RobustScaler().fit_transform(features)
    best_score = -np.inf
    groups = {}
    for k in range(2, min(11, len(matrix), len(np.unique(matrix, axis=0)) + 1)):
        labels = KMeans(n_clusters=k, n_init=30, random_state=35).fit_predict(matrix)
        score = silhouette_score(matrix, labels)
        if score > best_score:
            groups = dict(zip(keys, labels + 1))
            best_score = score
    return groups


def audit(path, output):
    archive = load_metamotion_zip(path)
    if not archive.recordings:
        raise ValueError("No unambiguous paired recordings")
    output.mkdir(parents=True, exist_ok=True)
    raw, cleaned, records, counts = {}, {}, {}, {}
    frames = []
    for i, index in enumerate(np.random.default_rng(35).permutation(len(archive.recordings)), 1):
        record = archive.recordings[index]
        key = f"S{i:03}"
        records[key] = record
        raw[key] = describe_recording(record)
        streams = {}
        counts[key] = 0
        origin = min(record.accelerometer.epoch_ms[0], record.gyroscope.epoch_ms[0])
        for field in ("accelerometer", "gyroscope"):
            stream = getattr(record, field)
            edited, mask = clean_stream(stream)
            streams[field] = edited
            counts[key] += int(mask.sum())
            frame = pd.DataFrame({"Set": key, "Sensor": field, "Unit": stream.unit,
                                  "Epoch_ms": stream.epoch_ms, "Seconds": (stream.epoch_ms - origin) / 1000})
            for col, axis in enumerate("xyz"):
                frame[f"{axis}_raw"] = stream.values[:, col]
                frame[f"{axis}_clean"] = edited.values[:, col]
                frame[f"{axis}_flag"] = mask[:, col]
            frames.append(frame)
        cleaned[key] = describe_recording(replace(record, **streams))
    samples = pd.concat(frames, ignore_index=True)
    samples.to_csv(output / "wrist_samples.csv.gz", index=False)
    comparison = pd.DataFrame(index=list(records))
    for name, summaries in (("raw", raw), ("clean", cleaned)):
        comparison[f"{name}_group"] = pd.Series(motion_groups(summaries), dtype="Int64")
        comparison[f"{name}_reps"] = pd.Series({k: s[1] for k, s in summaries.items()}, dtype="Int64")
    # Groups and counts above used no labels. Only the supervised baseline below
    # can use exercise hints from the reference days.
    for name, summaries in (("raw", raw), ("clean", cleaned)):
        scores = pd.DataFrame(blind_scorecard(records, summaries)).set_index("Recording")
        comparison[f"{name}_prediction"] = scores["Motion prediction"]
        comparison[f"{name}_result"] = scores["Result"]
    comparison["flagged_axis_values"] = pd.Series(counts)
    comparison["filename_hint"] = scores["Filename hint"]
    comparison.to_csv(output / "wrist_cleaning_comparison.csv", index_label="Set")
    print(f"{len(records)} sets; {len(archive.issues)} import issues; {len(samples)} sensor timestamps")
    print(comparison[["raw_result", "clean_result"]].apply(pd.Series.value_counts))
    print(f"{sum(counts.values())} replacements in {sum(n > 0 for n in counts.values())} sets")
    print("Changed rep estimates:", (comparison.raw_reps.fillna(-1) != comparison.clean_reps.fillna(-1)).sum())
    print(pd.crosstab(comparison.clean_group, comparison.filename_hint))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    audit(args.zip, args.output_directory)
