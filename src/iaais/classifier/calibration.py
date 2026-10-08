"""Multiclass temperature scaling compatible with scikit-learn 1.7 and later."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0))
    return softmax(logits / temperature, axis=-1)


def fit_temperature(probabilities: np.ndarray, actual_indices: np.ndarray) -> float:
    """Fit one positive temperature using calibration labels, never test labels."""

    logits = np.log(np.clip(probabilities, 1e-12, 1.0))

    def loss(log_temperature: float) -> float:
        scaled = logits / np.exp(log_temperature)
        return float(
            np.mean(
                logsumexp(scaled, axis=1)
                - scaled[np.arange(len(scaled)), actual_indices]
            )
        )

    result = minimize_scalar(loss, bounds=(-5.0, 5.0), method="bounded")
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError("Temperature fitting failed")
    return float(np.exp(result.x))
