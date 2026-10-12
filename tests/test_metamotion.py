"""MetaMotion CSV import checks use artificial exports, not committed recordings."""

from zipfile import ZipFile

import numpy as np
import pytest

from iaais.sensor_data import load_metamotion_zip


def stream_csv(kind, *, rate, offset_ms=0, missing=(), units=None):
    unit = units or ("g" if kind == "Accelerometer" else "deg/s")
    header = f"epoch (ms),time (01:00),elapsed (s),x-axis ({unit}),y-axis ({unit}),z-axis ({unit})\n"
    count = int(8 * rate) + 1
    lines = []
    for i in range(count):
        if i in missing:
            continue
        epoch = 1_500_000_000_000 + offset_ms + i * 1000 / rate
        axes = (1, 0, 0) if kind == "Accelerometer" else (180, 0, 0)
        lines.append(f"{epoch},unused,{i / rate},{axes[0]},{axes[1]},{axes[2]}\n")
    return header + "".join(lines)


def make_archive(
    tmp_path,
    *,
    accel_missing=(),
    gyro_missing=(),
    accel_unit=None,
    alternate=False,
    missing_gyro=False,
):
    path = tmp_path / "recordings.zip"
    base = "MetaMotion/A-squat_MetaWear_2019-01-01T00.00.00.000_DEVICE"
    with ZipFile(path, "w") as z:
        z.writestr(
            f"{base}_Accelerometer_12.500Hz_1.4.4.csv",
            stream_csv(
                "Accelerometer", rate=12.5, missing=accel_missing, units=accel_unit
            ),
        )
        if not missing_gyro:
            z.writestr(
                f"{base}_Gyroscope_25.000Hz_1.4.4.csv",
                stream_csv("Gyroscope", rate=25, offset_ms=20, missing=gyro_missing),
            )
        if alternate:
            z.writestr(
                f"{base}_Accelerometer_12.500Hz_1.4.41.csv",
                stream_csv("Accelerometer", rate=12.5, offset_ms=40),
            )
        z.writestr("__MACOSX/._recording.csv", b"\x00\xffinvalid metadata")
    return path


def test_separate_sensor_rates_align_by_epoch_and_convert_units(tmp_path):
    archive = load_metamotion_zip(make_archive(tmp_path))
    assert archive.csv_count == 2 and archive.recording_group_count == 1
    assert len(archive.recordings) == 1 and archive.issues == ()
    recording = archive.recordings[0]
    prepared = recording.prepare_window(0, 4)
    assert prepared.sample_rate_hz == 12.5
    assert prepared.accelerometer.shape == prepared.gyroscope.shape == (51, 3)
    assert prepared.accelerometer[:, 0] == pytest.approx(np.full(51, 9.80665))
    assert prepared.gyroscope[:, 0] == pytest.approx(np.full(51, np.pi))
    assert prepared.interval == (0, 4)
    assert prepared.missing_sample_fraction == 0
    assert not prepared.accelerometer.flags.writeable
    assert recording.participant_hint == "A" and recording.exercise_hint == "squat"


def test_epoch_alignment_preserves_relative_stream_start_offset(tmp_path):
    path = make_archive(tmp_path)
    base = "MetaMotion/A-squat_MetaWear_2019-01-01T00.00.00.000_DEVICE"
    # Different functions of global time agree only after accounting for the
    # gyro's 20 ms start offset, rather than equating elapsed time origins.
    with ZipFile(path, "w") as z:
        for kind, rate, offset in (("Accelerometer", 12.5, 0), ("Gyroscope", 25, 20)):
            unit = "g" if kind == "Accelerometer" else "deg/s"
            text = f"epoch (ms),elapsed (s),x-axis ({unit}),y-axis ({unit}),z-axis ({unit})\n"
            for i in range(int(8 * rate) + 1):
                seconds = offset / 1000 + i / rate
                scale = 1 / 9.80665 if kind == "Accelerometer" else 180 / np.pi
                text += f"{1_500_000_000_000 + seconds * 1000},{i / rate},{seconds * scale},0,0\n"
            z.writestr(f"{base}_{kind}_{rate:.3f}Hz_1.4.4.csv", text)
    window = load_metamotion_zip(path).recordings[0].prepare_window(1, 4)
    # Ignore the small filtering-edge transient in this clock-alignment check.
    assert window.accelerometer[8:-8, 0] == pytest.approx(
        window.gyroscope[8:-8, 0], abs=0.003
    )


def test_conflicting_alternate_exports_require_review_instead_of_extra_sessions(
    tmp_path,
):
    archive = load_metamotion_zip(make_archive(tmp_path, alternate=True))
    assert archive.csv_count == 3 and archive.recording_group_count == 1
    assert archive.recordings == ()
    assert archive.issues[0].reason == "ambiguous_alternate_exports"


def test_missing_stream_and_unknown_units_are_reported(tmp_path):
    missing = load_metamotion_zip(make_archive(tmp_path, missing_gyro=True))
    assert missing.recordings == ()
    assert missing.issues[0].reason == "missing_paired_sensor_stream"
    invalid = load_metamotion_zip(make_archive(tmp_path, accel_unit="unknown"))
    assert invalid.recordings == ()
    assert "headers" in invalid.issues[0].reason


def test_small_gaps_remain_visible_but_large_gaps_cannot_be_imputed(tmp_path):
    small = (
        load_metamotion_zip(make_archive(tmp_path, accel_missing=(20,)))
        .recordings[0]
        .prepare_window(0, 4)
    )
    assert 0 < small.missing_sample_fraction < 0.1
    large = load_metamotion_zip(
        make_archive(tmp_path, accel_missing=tuple(range(15, 25)))
    ).recordings[0]
    with pytest.raises(ValueError, match="missing samples|long sensor gap"):
        large.prepare_window(0, 4)


def test_no_extrapolation_upsampling_or_unbounded_zip_reads(tmp_path):
    path = make_archive(tmp_path)
    recording = load_metamotion_zip(path).recordings[0]
    with pytest.raises(ValueError, match="overlap"):
        recording.prepare_window(7, 4)
    with pytest.raises(ValueError, match="slower native"):
        recording.prepare_window(0, 4, sample_rate_hz=50)
    with pytest.raises(ValueError, match="size limit"):
        load_metamotion_zip(path, maximum_uncompressed_bytes=10)


def test_nonmonotonic_timestamps_are_reported_for_review(tmp_path):
    path = tmp_path / "bad-clock.zip"
    text = stream_csv("Accelerometer", rate=12.5)
    lines = text.splitlines()
    first_epoch = lines[1].split(",", 1)[0]
    lines[2] = first_epoch + "," + lines[2].split(",", 1)[1]
    with ZipFile(path, "w") as archive:
        archive.writestr(
            "A-squat_MetaWear_DATE_DEVICE_Accelerometer_12.500Hz_1.4.4.csv",
            "\n".join(lines),
        )
    imported = load_metamotion_zip(path)
    assert imported.recordings == ()
    assert "strictly increasing" in imported.issues[0].reason
