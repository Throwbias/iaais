from types import SimpleNamespace

import numpy as np

from iaais.sensor_data.workout import describe_recording, exercise_match


def clip(axis, hint, amplitude=1):
    times = np.arange(300) / 25
    values = np.zeros((len(times), 3))
    values[:, axis] = amplitude * np.sin(np.pi * times)
    def stream(values):
        return SimpleNamespace(epoch_ms=times * 1000, measured_rate_hz=25, values=values)
    return SimpleNamespace(duration_s=times[-1], exercise_hint=hint,
                           accelerometer=stream(values), gyroscope=stream(values * 45))


def test_motion_match_ignores_target_filename_and_counts_cycles():
    records = {"target": clip(0, "wrong"), "a": clip(0, "bench", .99), "b": clip(1, "row")}
    summaries = {key: describe_recording(record) for key, record in records.items()}
    assert summaries["target"][1] == 6
    assert exercise_match("target", records, summaries, {}) == "bench"
    assert exercise_match("target", records, summaries, {"a": "press"}) == "press"


def test_still_signal_and_single_reference_do_not_fabricate_answers():
    records = {"a": clip(0, "bench", 0), "b": clip(0, "bench", 0)}
    summaries = {key: describe_recording(record) for key, record in records.items()}
    assert summaries["a"][1] is None
    assert exercise_match("a", records, summaries, {}) is None


def test_blind_scorecard_excludes_same_day_and_keeps_unknowns():
    from iaais.sensor_data.workout import blind_scorecard
    records = {"target": clip(0, "bench"), "same": clip(0, "bench"), "next": clip(1, "row")}
    for stream in (records["next"].accelerometer, records["next"].gyroscope):
        stream.epoch_ms = stream.epoch_ms + 86_400_000
    summaries = {key: describe_recording(record) for key, record in records.items()}
    assert exercise_match("target", records, summaries, {}) == "bench"
    assert all(row["Result"] == "Unknown" for row in blind_scorecard(records, summaries))


def test_library_recognizes_new_clip_without_filename():
    from iaais.sensor_data.workout import parse_library
    records = {"new": clip(0, None)}
    examples = [{"exercise": label, "features": describe_recording(clip(axis, None, .95))[0].tolist()}
                for axis, label in enumerate(("press", "row"))]
    library = parse_library({"format": "iaais-motion-v1", "examples": examples})
    assert exercise_match("new", records, {"new": describe_recording(records["new"])}, {}, library) == "press"
