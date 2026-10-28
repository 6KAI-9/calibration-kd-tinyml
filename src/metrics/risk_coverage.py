"""Risk-coverage curve and AURC for selective prediction (ROADMAP §12.1).

Thresholds are the distinct confidence values, highest first; tied confidences are accepted
together, so the curve and AURC do not depend on input order. Selective risk is **not**
monotone in coverage. What always holds (§13.2, corrected): cumulative errors are
non-decreasing, risk lies in [0, 1], risk at full coverage is the overall error rate, and
AURC is never below the optimal AURC for the same predictions.

``AURC = sum_t (coverage_t - coverage_{t-1}) * risk_t`` (right-continuous step function).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from src.metrics._validation import FloatArray, IntArray, binary, scores_and_outcomes


@dataclass(frozen=True)
class RiskCoverage:
    """One point per distinct confidence threshold, in increasing coverage."""

    coverage: FloatArray
    risk: FloatArray
    errors: IntArray


def risk_coverage_curve(
    confidence: npt.ArrayLike, correct: npt.ArrayLike
) -> RiskCoverage:
    """Coverage, selective risk, and cumulative errors at each distinct confidence."""
    conf, ok = scores_and_outcomes(confidence, correct, "confidence", "correct")
    _, inverse, counts = np.unique(conf, return_inverse=True, return_counts=True)
    group_errors = np.bincount(inverse, weights=1 - ok, minlength=len(counts))
    accepted = np.cumsum(counts[::-1])
    errors = np.cumsum(group_errors[::-1]).round().astype(np.int64)
    return RiskCoverage(
        coverage=accepted / len(conf),
        risk=errors / accepted,
        errors=errors,
    )


def aurc(confidence: npt.ArrayLike, correct: npt.ArrayLike) -> float:
    """Area under the risk-coverage step curve."""
    curve = risk_coverage_curve(confidence, correct)
    widths = np.diff(curve.coverage, prepend=0.0)
    return float(np.sum(widths * curve.risk))


def optimal_aurc(correct: npt.ArrayLike) -> float:
    """AURC of a perfect ranking with the same number of errors (all errors last)."""
    ok = binary(correct, "correct")
    n = len(ok)
    n_errors = n - int(ok.sum())
    k = np.arange(1, n + 1)
    return float(np.mean(np.maximum(0, k - (n - n_errors)) / k))


def excess_aurc(confidence: npt.ArrayLike, correct: npt.ArrayLike) -> float:
    """AURC minus its optimum: the ranking's own cost, independent of the error rate."""
    return aurc(confidence, correct) - optimal_aurc(correct)
