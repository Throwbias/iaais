"""Synthetic Pattern Recognizer fixtures, never deployment evidence."""

import numpy as np
import pytest

from iaais.classifier import PredictionContext
from iaais.pattern_recognizer import PatternRecognizer, PatternWindow

PATTERN_AUDITS = {
    "age": ("18-39", "40-64"),
    "gender": ("A", "B"),
    "race_ethnicity": ("A", "B"),
    "disability": ("A", "B"),
}


@pytest.fixture
def pattern_data():
    def make(prefix, *, people=6, width=0.12, anomalies=False):
        rng = np.random.default_rng(3)
        rows = []
        for person in range(people):
            group = "A" if person % 2 == 0 else "B"
            context = PredictionContext(
                sensor_profile="wrist",
                age=30 if group == "A" else 50,
                subgroups={
                    "age": "18-39" if group == "A" else "40-64",
                    **{d: group for d in ("gender", "race_ethnicity", "disability")},
                },
            )
            for i in range(40):
                x, y = rng.normal([-1 if i % 2 else 1, 0], width)
                rows.append(
                    PatternWindow(
                        f"{prefix}-{person}-{i}",
                        {"x": float(x), "y": float(y), "sensor_profile": "wrist"},
                        f"{prefix}-p{person}",
                        f"{prefix}-s{person}",
                        (i * 2.0, i * 2.0 + 1),
                        context=context,
                        reviewed_normal=True,
                    )
                )
            if anomalies:
                for i in range(10):
                    rows.append(
                        PatternWindow(
                            f"{prefix}-{person}-anomaly-{i}",
                            {"x": 20.0, "y": 20.0, "sensor_profile": "wrist"},
                            f"{prefix}-p{person}",
                            f"{prefix}-s{person}",
                            (100 + i * 2.0, 101 + i * 2.0),
                            context=context,
                            reviewed_normal=False,
                        )
                    )
        return rows

    return make


@pytest.fixture
def pattern_model(pattern_data):
    model = PatternRecognizer(
        sensor_profile="wrist",
        feature_names=("x", "y"),
        n_estimators=40,
        eps=0.5,
    ).fit(pattern_data("train"))
    return model.calibrate(pattern_data("calibration", people=2, width=0.2))


@pytest.fixture
def pattern_audits():
    return PATTERN_AUDITS
