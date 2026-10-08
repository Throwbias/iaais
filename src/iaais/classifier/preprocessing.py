"""Training-only encoding and imputation without demographic predictors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .models import FeatureValue, validate_feature_mapping

EXCLUDED_FEATURES = frozenset(
    {
        "age",
        "gender",
        "sex",
        "race",
        "ethnicity",
        "client_id",
        "participant_id",
        "body_size",
        "height",
        "weight",
        "bmi",
        "location",
        "zip_code",
        "zipcode",
        "device_price",
        "device_id",
        "sensor_profile",
        "sample_count",
        "sample_rate_hz",
        "window_duration_s",
    }
)
CONTEXT_FEATURES = frozenset(
    {
        "sensor_profile",
        "device_id",
        "sample_count",
        "sample_rate_hz",
        "window_duration_s",
    }
)


class FeaturePreprocessor:
    """One-hot categories and median-impute numeric summaries fitted on training.

    Missing indicators are always encoded for numeric columns. Sensor profile
    and sampling metadata are used for eligibility, never as class shortcuts.
    This explicit exclusion list cannot detect every latent demographic proxy.
    """

    def __init__(self, *, scale: bool = False) -> None:
        self.scale = scale
        self.vectorizer = DictVectorizer(sparse=False, sort=True)
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler() if scale else None
        self.names: tuple[str, ...] = ()
        self.categories: dict[str, frozenset[str]] = {}
        self.ranges: dict[str, tuple[float, float]] = {}

    def _check(self, features: Mapping[str, object]) -> dict[str, FeatureValue]:
        checked = dict(validate_feature_mapping(features))
        forbidden = {
            key
            for key in checked
            if key.lower().replace("-", "_") in EXCLUDED_FEATURES - CONTEXT_FEATURES
        }
        if forbidden:
            raise ValueError(
                f"Protected or proxy predictors belong in audit metadata: {sorted(forbidden)}"
            )
        if any(key.startswith("__missing__") for key in checked):
            raise ValueError("Feature names beginning __missing__ are reserved")
        return {
            key: value
            for key, value in checked.items()
            if key.lower().replace("-", "_") not in CONTEXT_FEATURES
        }

    def fit_transform(self, rows: Sequence[Mapping[str, object]]) -> np.ndarray:
        checked = [self._check(row) for row in rows]
        self.names = tuple(sorted({key for row in checked for key in row}))
        if not self.names:
            raise ValueError("Training requires at least one sensor predictor")
        for name in self.names:
            values = [row[name] for row in checked if row.get(name) is not None]
            if not values:
                raise ValueError(
                    f"Feature {name!r} is missing in all training examples"
                )
            if any(isinstance(value, str) for value in values):
                if not all(isinstance(value, str) for value in values):
                    raise ValueError(
                        f"Feature {name!r} mixes numeric and categorical values"
                    )
                self.categories[name] = frozenset(values)
            else:
                self.ranges[name] = (min(map(float, values)), max(map(float, values)))
        matrix = self.vectorizer.fit_transform([self._encode(row) for row in checked])
        matrix = self.imputer.fit_transform(matrix)
        return self.scaler.fit_transform(matrix) if self.scaler is not None else matrix

    def _encode(self, row: Mapping[str, FeatureValue]) -> dict[str, float | str]:
        encoded: dict[str, float | str] = {}
        for name in self.names:
            value = row.get(name)
            if name in self.categories:
                if value is not None and not isinstance(value, str):
                    raise ValueError(f"Categorical feature {name!r} must be a string")
                encoded[name] = "__MISSING__" if value is None else value
            else:
                if isinstance(value, str):
                    raise ValueError(f"Numeric feature {name!r} must be numeric")
                encoded[name] = np.nan if value is None else float(value)
                encoded[f"__missing__{name}"] = float(value is None)
        return encoded

    def transform(self, rows: Sequence[Mapping[str, object]]) -> np.ndarray:
        checked = [self._check(row) for row in rows]
        if any(not set(row).intersection(self.names) for row in checked):
            raise ValueError(
                "Prediction features do not include any feature seen during training"
            )
        matrix = self.imputer.transform(
            self.vectorizer.transform([self._encode(row) for row in checked])
        )
        return self.scaler.transform(matrix) if self.scaler is not None else matrix

    def review_reasons(self, features: Mapping[str, object]) -> tuple[str, ...]:
        row = self._check(features)
        reasons = []
        if any(row.get(name) is None for name in self.names):
            reasons.append("missing_features")
        if set(row) - set(self.names):
            reasons.append("unknown_features")
        if any(
            row.get(name) is not None and row[name] not in categories
            for name, categories in self.categories.items()
        ):
            reasons.append("unseen_category")
        if any(
            row.get(name) is not None
            and not isinstance(row[name], str)
            and not low <= float(row[name]) <= high
            for name, (low, high) in self.ranges.items()
        ):
            reasons.append("outside_training_range")
        return tuple(reasons)
