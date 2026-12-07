"""Compute TreeSHAP on the forest's encoded input and uncalibrated class score."""
from functools import lru_cache

import numpy as np

from .models import train_fixture


@lru_cache(maxsize=1)
def _explainer():
    import shap

    forest = train_fixture().classifier
    return shap.TreeExplainer(forest._estimator)


def tree_shap(features, label):
    forest = train_fixture().classifier
    matrix = forest._preprocessor.transform([features])
    terms = _explainer()(matrix)
    index = forest.classes_.index(label)
    values = terms.values[0, :, index]
    baseline = float(terms.base_values[0, index])
    raw = float(forest._estimator.predict_proba(matrix)[0, index])
    if not np.isclose(baseline + values.sum(), raw, atol=1e-6):
        raise RuntimeError("SHAP values do not match the uncalibrated forest score")
    names = forest._preprocessor.vectorizer.get_feature_names_out()
    weights = [(str(name), float(value)) for name, value in zip(names, values)]
    return baseline, raw, tuple(sorted(weights, key=lambda item: abs(item[1]), reverse=True))
