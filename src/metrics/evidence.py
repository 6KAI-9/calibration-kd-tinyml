"""Evidence-collapse instrumentation for Gate 3 (ROADMAP §15; DECISIONS.md).

From ReLU evidence ``e`` (shape ``(n, 2)``): strength ``S = sum(e) + K`` with ``K = 2``.

* **Collapse count** — samples with ``S - 2 <= atol``. ReLU zero is exact in FP32 and in
  dequantized ``boundary_int8`` (the zero point maps to exactly 0.0); the small tolerance
  also counts functionally-zero evidence.
* **S percentiles** (P10/P50/P90, linear interpolation), separately for correct and
  incorrect predictions. A mean S hides bimodality: mostly-collapsed samples plus a few
  with huge evidence give a healthy mean and a broken model.

Prediction rule matches ``ece.top_label``: "person" iff ``e1 > e0`` (equivalently
``p > 0.5``); a tie, including zero evidence, predicts "no person".

Available for FP32 and ``boundary_int8`` only. ``full_int8`` outputs p-hat, not evidence,
so its only collapse proxy is the exact-tie count (``ece.count_exact_ties``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from src.metrics._validation import FloatArray, binary, same_length

NUM_CLASSES = 2
COLLAPSE_ATOL = 1e-6


@dataclass(frozen=True)
class Percentiles:
    """P10 / P50 / P90 of Dirichlet strength S over one group of samples."""

    p10: float
    p50: float
    p90: float


@dataclass(frozen=True)
class EvidenceDiagnostics:
    """Collapse count and S percentiles; a group with no samples is ``None``."""

    n: int
    n_collapsed: int
    strength_correct: Percentiles | None
    strength_incorrect: Percentiles | None


def _evidence(values: npt.ArrayLike) -> FloatArray:
    arr = np.array(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != NUM_CLASSES:
        raise ValueError(
            f"evidence must have shape (n, {NUM_CLASSES}), got {arr.shape}"
        )
    if arr.shape[0] == 0:
        raise ValueError("evidence is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("evidence must be finite")
    if np.any(arr < 0.0):
        raise ValueError("evidence must be non-negative (ReLU output)")
    return arr


def _percentiles(strength: FloatArray) -> Percentiles | None:
    if strength.size == 0:
        return None
    p10, p50, p90 = np.percentile(strength, [10, 50, 90], method="linear")
    return Percentiles(p10=float(p10), p50=float(p50), p90=float(p90))


def evidence_diagnostics(
    evidence: npt.ArrayLike, labels: npt.ArrayLike, atol: float = COLLAPSE_ATOL
) -> EvidenceDiagnostics:
    """Collapse count and per-correctness S percentiles from ReLU evidence."""
    if not atol >= 0.0:
        raise ValueError(f"atol must be >= 0, got {atol}")
    e = _evidence(evidence)
    y = binary(labels, "labels")
    same_length(e, y)
    total_evidence = e.sum(axis=1)  # = S - K, compared directly: (S - K) loses low bits
    strength = total_evidence + NUM_CLASSES
    predicted = (e[:, 1] > e[:, 0]).astype(np.int64)
    correct = predicted == y
    return EvidenceDiagnostics(
        n=len(y),
        n_collapsed=int(np.count_nonzero(total_evidence <= atol)),
        strength_correct=_percentiles(strength[correct]),
        strength_incorrect=_percentiles(strength[~correct]),
    )
