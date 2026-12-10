"""Compare wrist motion features on raw, day-held-out MetaMotion recordings."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend, periodogram

from wrist_cleaning_audit import motion_groups

from iaais.sensor_data import load_metamotion_zip
from iaais.sensor_data.workout import describe_recording, nearest_exercise, recording_day


BASE_FLOOR = (.05,) * 6 + (5.,) * 6
# Two dominant frequencies (Hz) followed by nine unitless axis correlations.
TEMPORAL_FLOOR = BASE_FLOOR + (.15,) * 2 + (.15,) * 9


def temporal_features(record, baseline):
    if baseline is None:
        return None
    streams = (record.accelerometer, record.gyroscope)
    start = max(s.epoch_ms[0] for s in streams)
    rate = min(25., *(s.measured_rate_hz for s in streams))
    grid = np.arange(0, record.duration_s, 1 / rate)
    signals, frequencies = [], []
    for stream in streams:
        seconds = (stream.epoch_ms - start) / 1000
        aligned = np.column_stack([np.interp(grid, seconds, axis) for axis in stream.values.T])
        signal = detrend(aligned, axis=0)
        freq, power = periodogram(signal, fs=rate, axis=0, window="hann")
        band = (freq >= .2) & (freq <= 2.)
        if not band.any():
            return None
        energy = power[band].sum(axis=1)
        frequencies.append(freq[band][energy.argmax()] if energy.max() > 1e-14 else 0.)
        norms = np.linalg.norm(signal, axis=0)
        signals.append(np.divide(signal, norms, out=np.zeros_like(signal), where=norms > 1e-7))
    coupling = signals[0].T @ signals[1]
    return np.r_[baseline, frequencies, coupling.ravel()]


def compare(archive, output, fresh=None):
    records = archive.recordings
    if not records:
        raise ValueError("Reference archive has no usable paired recordings.")
    targets = fresh.recordings if fresh is not None else records
    if not targets:
        raise ValueError("Evaluation archive has no usable paired recordings.")
    days = {recording_day(r) for r in records}
    if fresh is not None and days.intersection(recording_day(r) for r in targets):
        raise ValueError("Fresh evaluation must contain only new UTC days.")
    if fresh is None and len(days) < 2:
        raise ValueError("Day-held-out comparison needs at least two UTC days.")
    def extract(r):
        base, _ = describe_recording(r)
        return base, temporal_features(r, base)

    features = [extract(r) for r in records]
    target_features = features if fresh is None else [extract(r) for r in targets]
    rows = []
    for target, pair in zip(targets, target_features):
        day = recording_day(target)
        expected = (target.exercise_hint or "").strip().casefold()
        row = {"Recording": target.recording_key, "UTC day": day, "Filename hint": expected}
        for index, (name, floor) in enumerate((("Baseline", BASE_FLOOR), ("Temporal", TEMPORAL_FLOOR))):
            refs = [(f[index], r.exercise_hint) for r, f in zip(records, features)
                    if recording_day(r) != day]
            guess = nearest_exercise(pair[index], refs, scale_floor=floor)
            row[name] = guess
            row[name + " result"] = ("Unscored" if not expected else "Unknown" if not guess
                                     else "Correct" if guess == expected else "Wrong")
        rows.append(row)
    result = pd.DataFrame(rows)
    if fresh is None:
        # Descriptive clustering on this archive, not a held-out accuracy score.
        order = np.random.default_rng(35).permutation(len(records))
        for index, name in enumerate(("Baseline", "Temporal")):
            groups = motion_groups({int(i): (features[i][index], None) for i in order})
            result[name + " group"] = pd.Series(groups, dtype="Int64")
            print(name, "signal-only clusters", pd.crosstab(result[name + " group"], result["Filename hint"]), sep="\n")
    result.to_csv(output, index=False)
    for name in ("Baseline", "Temporal"):
        print(name, pd.crosstab(result["Filename hint"], result[name + " result"], margins=True), sep="\n")
    print("Changed predictions:")
    print(result.loc[result.Baseline.fillna("?") != result.Temporal.fillna("?"),
                     ["UTC day", "Filename hint", "Baseline", "Temporal"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_zip", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("--fresh-zip", type=Path, help="Score only this new archive using the reference ZIP.")
    args = parser.parse_args()
    compare(load_metamotion_zip(args.reference_zip), args.output_csv,
            load_metamotion_zip(args.fresh_zip) if args.fresh_zip else None)
