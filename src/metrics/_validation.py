"""Input validation shared by every metric: invalid input raises, it is never computed on."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def unit_interval(values: npt.ArrayLike, name: str) -> FloatArray:
    """A non-empty, finite, 1-D float64 copy of ``values``, every entry in [0, 1]."""
    arr = np.array(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError(f"{name} must lie in [0, 1]")
    return arr


def binary(values: npt.ArrayLike, name: str) -> IntArray:
    """A non-empty 1-D int64 copy of ``values``, every entry 0 or 1."""
    arr = np.array(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isin(arr, (0, 1))):
        raise ValueError(f"{name} entries must be 0 or 1")
    return arr.astype(np.int64)


def same_length(a: npt.NDArray[np.generic], b: npt.NDArray[np.generic]) -> None:
    """Raise unless ``a`` and ``b`` have equal length."""
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")


def scores_and_outcomes(
    scores: npt.ArrayLike, outcomes: npt.ArrayLike, score_name: str, outcome_name: str
) -> tuple[FloatArray, IntArray]:
    """Validate a (score in [0, 1], binary outcome) pair of equal-length vectors."""
    s = unit_interval(scores, score_name)
    o = binary(outcomes, outcome_name)
    same_length(s, o)
    return s, o
