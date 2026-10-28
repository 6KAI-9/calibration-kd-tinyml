"""Proper scoring rules: NLL and Brier for binary person detection (ROADMAP §12.1).

NLL clips the probability of the true class to ``[eps, 1 - eps]`` (``eps = 1e-12``) and
reports how many samples it clipped. Clipping is asymmetric across artifacts — saturated
float32 softmax and the int8 output grid of ``full_int8`` hit 0/1 exactly, FP32 and
``boundary_int8`` evidential outputs never do — so the count travels with every result
(DECISIONS.md) and clipping is never mistaken for a calibration difference.

Brier is the binary form ``mean((p - y)^2)`` on P(person); the two-class "sum over classes"
form is exactly twice this.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from src.metrics._validation import scores_and_outcomes

NLL_EPS = 1e-12


@dataclass(frozen=True)
class NLLResult:
    """Mean negative log-likelihood and the number of samples whose probability was clipped."""

    value: float
    n_clipped: int


def nll(
    prob_person: npt.ArrayLike, labels: npt.ArrayLike, eps: float = NLL_EPS
) -> NLLResult:
    """Mean NLL of the true class, clipped to ``[eps, 1 - eps]``, with the clip count."""
    if not 0.0 < eps < 0.5:
        raise ValueError(f"eps must lie in (0, 0.5), got {eps}")
    p, y = scores_and_outcomes(prob_person, labels, "prob_person", "labels")
    p_true = np.where(y == 1, p, 1.0 - p)
    n_clipped = int(np.count_nonzero((p_true < eps) | (p_true > 1.0 - eps)))
    clipped = np.clip(p_true, eps, 1.0 - eps)
    return NLLResult(value=float(-np.log(clipped).mean()), n_clipped=n_clipped)


def brier(prob_person: npt.ArrayLike, labels: npt.ArrayLike) -> float:
    """Binary Brier score ``mean((p - y)^2)``."""
    p, y = scores_and_outcomes(prob_person, labels, "prob_person", "labels")
    return float(np.mean((p - y) ** 2))
