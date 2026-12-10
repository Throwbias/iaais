import json

import numpy as np
import pytest

from iaais.sensor_data.metamotion import MetaMotionRecording, MetaMotionStream
from iaais.sensor_data.playback import MAX_TRACE_POINTS, playback_data


def stream(kind, unit, elapsed_ms, values):
    return MetaMotionStream(
        source_name=f"{kind}.csv",
        kind=kind,
        unit=unit,
        advertised_rate_hz=10,
        epoch_ms=1_500_000_000_000 + np.asarray(elapsed_ms),
        values=np.asarray(values),
    )


def test_playback_aligns_native_samples_and_estimated_peaks_to_the_shared_clock():
    acc = stream("Accelerometer", "g", np.arange(10) * 100,
                 np.column_stack((np.arange(1, 11), np.zeros((10, 2)))))
    gyro = stream("Gyroscope", "deg/s", 150 + np.arange(8) * 100,
                  np.tile([3, 4, 0], (8, 1)))
    record = MetaMotionRecording("set", acc, gyro, None, None)

    result = playback_data(record, (.25, .5, .75, np.nan))

    assert result["duration"] == pytest.approx(.7)
    assert result["peaks"] == [.25, .5]
    assert np.asarray(result["acceleration"]) == pytest.approx(
        np.column_stack((.05 + np.arange(7) / 10, np.arange(-3, 4)))
    )
    assert np.asarray(result["rotation"]) == pytest.approx(
        np.column_stack((np.arange(8) / 10, np.full(8, 5)))
    )


def test_playback_caps_the_payload_and_breaks_the_trace_at_long_gaps():
    times = np.arange(2400) * 100
    keep = (times < 20_000) | (times > 21_000)
    acc_values = np.ones((keep.sum(), 3))
    acc_values[400] = np.nan
    acc = stream("Accelerometer", "g", times[keep], acc_values)
    gyro = stream("Gyroscope", "deg/s", times, np.ones((len(times), 3)))
    record = MetaMotionRecording("set", acc, gyro, None, None)

    result = playback_data(record, ())

    assert result["peaks"] == []
    for trace in (result["acceleration"], result["rotation"]):
        assert len(trace) <= MAX_TRACE_POINTS
        assert trace[0][0] == 0
        assert trace[-1][0] == record.duration_s
        assert all(a[0] < b[0] for a, b in zip(trace, trace[1:]))
    assert any(19.9 < seconds < 21.1 and value is None for seconds, value in result["acceleration"])
    assert sum(value is None for _, value in result["acceleration"]) >= 2
    assert all(value is not None for _, value in result["rotation"])
    json.dumps(result, allow_nan=False)
