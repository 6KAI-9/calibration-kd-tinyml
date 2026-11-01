"""The ``metrics`` block of a results file, assembled in one place (§12.1, ``src.results``).

A softmax artifact's block: evidence is ``None`` here, because Gate 3's collapse summary needs
the evidence vector, not P(person), and arrives with the evidential evaluation at P3.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from src.metrics._validation import binary, same_length
from src.metrics.ece import count_exact_ties, ece_report, top_label
from src.metrics.proper_scores import brier, nll
from src.metrics.risk_coverage import aurc, excess_aurc


def f1_score(predicted: npt.ArrayLike, labels: npt.ArrayLike) -> float:
    """F1 of the person class; ``0.0`` when no sample is predicted or labelled person."""
    pred = binary(predicted, "predicted")
    y = binary(labels, "labels")
    same_length(pred, y)
    tp = int(np.count_nonzero((pred == 1) & (y == 1)))
    denominator = int(pred.sum() + y.sum())
    return 2.0 * tp / denominator if denominator else 0.0


def score_predictions(
    prob_person: npt.ArrayLike,
    labels: npt.ArrayLike,
    *,
    size_kb: float | None = None,
    arena_kb: float | None = None,
) -> dict[str, Any]:
    """Every §12.1 metric for P(person) against binary labels, in the results-file shape.

    ``excess_aurc`` is floored at 0: it is non-negative by construction, and float rounding
    on a perfect ranking can land just below it, which the results schema would reject.
    """
    confidence, correct = top_label(prob_person, labels)
    log_loss = nll(prob_person, labels)
    predicted = (np.asarray(prob_person, dtype=np.float64) > 0.5).astype(np.int64)
    return {
        "accuracy": float(correct.mean()),
        "f1": f1_score(predicted, labels),
        "ece": ece_report(prob_person, labels),
        "nll": log_loss.value,
        "nll_clipped": log_loss.n_clipped,
        "n_ties": count_exact_ties(prob_person),
        "evidence": None,
        "brier": brier(prob_person, labels),
        "aurc": aurc(confidence, correct),
        "excess_aurc": max(0.0, excess_aurc(confidence, correct)),
        "size_kb": size_kb,
        "arena_kb": arena_kb,
    }
