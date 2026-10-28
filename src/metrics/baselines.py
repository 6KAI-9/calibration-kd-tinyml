"""Temperature scaling baseline (ROADMAP §12.3), fitted on clean validation.

NLL of ``softmax(beta * z)`` is convex in ``beta = 1/T``, so its derivative is
non-decreasing and the optimum is found by bisection on the derivative's sign over
``beta`` in [1e-3, 1e3] (log-spaced). No scipy (DECISIONS.md).

When no finite optimum exists in range — perfectly separated logits (NLL falls forever as
``T -> 0``) or anti-informative logits (as ``T -> inf``) — the fit reports
``converged=False`` with ``T`` at the range edge rather than a silent extreme. Logits with
no information (zero derivative everywhere) keep ``T = 1``.

MC Dropout (the other §12.3 baseline) needs the trained model and stays at P3.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from src.metrics._validation import FloatArray, IntArray, binary, same_length

BETA_MIN = 1e-3
BETA_MAX = 1e3
ITERATIONS = 200


@dataclass(frozen=True)
class TemperatureFit:
    """Fitted temperature and whether a finite optimum was found inside the search range."""

    temperature: float
    converged: bool


def _logits(values: npt.ArrayLike) -> FloatArray:
    arr = np.array(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"logits must have shape (n, 2), got {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("logits is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits must be finite")
    return arr


def _nll_gradient(beta: float, logits: FloatArray, labels: IntArray) -> float:
    """d/d(beta) of mean NLL(softmax(beta * logits)) = E_softmax[z] - z_true."""
    z = beta * logits
    z = z - z.max(axis=1, keepdims=True)
    weights = np.exp(z)
    weights /= weights.sum(axis=1, keepdims=True)
    expected = (weights * logits).sum(axis=1)
    return float(np.mean(expected - logits[np.arange(len(labels)), labels]))


def fit_temperature(logits: npt.ArrayLike, labels: npt.ArrayLike) -> TemperatureFit:
    """Fit ``T`` minimising validation NLL of ``softmax(logits / T)``."""
    z = _logits(logits)
    y = binary(labels, "labels")
    same_length(z, y)
    g_lo = _nll_gradient(BETA_MIN, z, y)
    g_hi = _nll_gradient(BETA_MAX, z, y)
    if g_lo == 0.0 and g_hi == 0.0:
        return TemperatureFit(temperature=1.0, converged=True)
    if g_lo > 0.0:
        return TemperatureFit(temperature=1.0 / BETA_MIN, converged=False)
    if g_hi <= 0.0:
        return TemperatureFit(temperature=1.0 / BETA_MAX, converged=False)
    lo, hi = np.log(BETA_MIN), np.log(BETA_MAX)
    for _ in range(ITERATIONS):
        mid = 0.5 * (lo + hi)
        if _nll_gradient(float(np.exp(mid)), z, y) < 0.0:
            lo = mid
        else:
            hi = mid
    return TemperatureFit(temperature=float(np.exp(-0.5 * (lo + hi))), converged=True)


def temperature_scaled_prob(logits: npt.ArrayLike, temperature: float) -> FloatArray:
    """P(person) after scaling: ``softmax(logits / T)[:, 1]``. Never mutates ``logits``."""
    if not (np.isfinite(temperature) and temperature > 0.0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    z = _logits(logits)
    margin = (z[:, 1] - z[:, 0]) / temperature
    return np.exp(-np.logaddexp(0.0, -margin))
