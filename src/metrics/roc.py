"""ROC curve and AUC for P(person). Tied scores move together, which INT8's grid makes common."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from src.metrics._validation import FloatArray, IntArray, scores_and_outcomes


def _both_classes(
    scores: npt.ArrayLike, labels: npt.ArrayLike
) -> tuple[FloatArray, IntArray]:
    p, y = scores_and_outcomes(scores, labels, "scores", "labels")
    if np.unique(y).size != 2:
        raise ValueError("ROC needs both classes in the labels")
    return p, y


def roc_curve(
    scores: npt.ArrayLike, labels: npt.ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """``(false positive rate, true positive rate)``, one point per distinct score, from (0, 0)."""
    p, y = _both_classes(scores, labels)
    order = np.argsort(-p, kind="stable")
    p, y = p[order], y[order]
    ends = np.flatnonzero(np.r_[p[1:] != p[:-1], True])
    tp = np.cumsum(y == 1)[ends]
    fp = np.cumsum(y == 0)[ends]
    return np.r_[0.0, fp / (y == 0).sum()], np.r_[0.0, tp / (y == 1).sum()]


def auc(scores: npt.ArrayLike, labels: npt.ArrayLike) -> float:
    """Probability a positive outranks a negative, ties counting one half."""
    p, y = _both_classes(scores, labels)
    _, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
