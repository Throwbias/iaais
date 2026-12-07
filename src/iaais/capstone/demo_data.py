"""Reproducible workout fixture. The cohort labels are simulated sensor conditions."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from iaais.classifier import InertialFeatureEngineer, TrainingExample, prepare_inertial_window

LABELS = ("BackSquat", "BenchPress", "Rest")
PROFILE = "fixture_50hz_trunk"
RATE = 50
SAMPLES = 201
FEATURE_VERSION = "inertial_milestone6"
TIMES = np.arange(SAMPLES) / RATE
STANDARD = "standard_motion"
ADAPTED = "slow_supported_motion"


@dataclass(frozen=True)
class Example:
    id: str
    participant: str
    session: str
    cohort: str
    label: str
    signal: np.ndarray
    features: dict
    corrupted: bool = False

    def training_example(self):
        return TrainingExample(self.features, self.label, group_id=self.session,
                               participant_id=self.participant,
                               subgroups={"motion": self.cohort})


def extract(signal, *, profile=PROFILE, times=TIMES):
    signal = np.asarray(signal, dtype=float)
    if profile != PROFILE:
        raise ValueError("Unsupported fixture sensor profile")
    if signal.shape != (SAMPLES, 6) or not np.isfinite(signal).all():
        raise ValueError("Expected 201 finite samples with six channels")
    elapsed = np.diff(np.asarray(times, dtype=float))
    if len(elapsed) != SAMPLES - 1 or not np.allclose(elapsed, 1 / RATE, atol=1e-6, rtol=0):
        raise ValueError("Expected native 50 Hz timestamps with no gaps")
    prepared = prepare_inertial_window(times, signal[:, :3], signal[:, 3:], sample_rate_hz=RATE)
    values = InertialFeatureEngineer().transform(
        prepared.accelerometer, prepared.gyroscope,
        sample_rate_hz=prepared.sample_rate_hz, sensor_profile=profile)
    return np.column_stack((prepared.accelerometer, prepared.gyroscope)), dict(values)


def make_signal(label, cohort, rng, participant_gain, *, corrupted=False):
    slow = cohort == ADAPTED
    cadence = (0.56 if slow else .94) + rng.normal(0, .11)
    phase = 2 * np.pi * cadence * TIMES + rng.uniform(-np.pi, np.pi)
    amplitude = (0.58 if slow else 1.0) * participant_gain * rng.uniform(.63, 1.28)
    axis_noise = rng.normal(0, .16 if slow else .085, (SAMPLES, 6))
    signal = axis_noise + np.array([0, 0, 9.81, 0, 0, 0])
    if label == "Rest":
        # Supported-motion rest has mild fidgeting that overlaps weak movement.
        signal[:, 3] += (.20 if slow else .04) * np.sin(phase)
        signal[:, 0] += (.25 if slow else .10) * np.sin(phase)
    else:
        main_acc, main_rot = (0, 4) if label == "BackSquat" else (1, 3)
        other_acc, other_rot = 1 - main_acc, 7 - main_rot
        signal[:, main_acc] += 1.35 * amplitude * np.sin(phase)
        signal[:, main_rot] += .95 * amplitude * np.cos(phase)
        cross = rng.uniform(.17, 1.28 if slow else .83)
        signal[:, other_acc] += 1.35 * amplitude * cross * np.sin(phase + .28)
        signal[:, other_rot] += .95 * amplitude * cross * np.cos(phase - .28)
    if corrupted:
        signal[65:83, (0, 3)] += 6
    return signal


@lru_cache(maxsize=1)
def fixture():
    splits = {}
    for seed, split, n_people in ((13, "train", 30), (14, "calibration", 14), (15, "test", 24)):
        rng = np.random.default_rng(seed)
        rows = []
        for i in range(n_people):
            cohort = ADAPTED if i < (8 if split == "train" else n_people // 2) else STANDARD
            participant = f"{split}-{i:02}"
            person_gain = rng.uniform(.72, 1.15)
            for j in range(9):
                label = LABELS[j % len(LABELS)]
                dirty = split == "test" and j == 8 and i % 4 == 0
                signal = make_signal(label, cohort, rng, person_gain, corrupted=dirty)
                clean, features = extract(signal)
                clean.setflags(write=False)
                rows.append(Example(f"{participant}-{j}", participant, participant,
                                    cohort, label, clean, features, dirty))
        splits[split] = tuple(rows)
    return splits
