"""Expected calibration error (ROADMAP §12.1-12.2; definitions pinned in DECISIONS.md).

One estimator, two input formulations:

* **top-label** (headline) — confidence ``max(p, 1 - p)`` vs "prediction correct", with the
  prediction "person" iff ``p > 0.5`` (a tie predicts class 0, as argmax does);
* **positive-class** (secondary) — ``p(person)`` vs "label is person".

Disagreement between them means class-asymmetric miscalibration that top-label hides.

Binning: equal-width bins over [0, 1] (10/15/20; a confidence of exactly 1 joins the last
bin), and adaptive equal-mass bins (15) formed over distinct confidence values so ties stay
in one bin and the result is independent of input order.

``ECE = sum_b |B|/N * |mean conf_b - mean outcome_b| = sum_b |sum conf_b - sum outcome_b| / N``,
so empty bins contribute exactly zero.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from src.metrics._validation import (
    FloatArray,
    IntArray,
    scores_and_outcomes,
    unit_interval,
)

EQUAL_WIDTH_BINS = (10, 15, 20)
ADAPTIVE_BINS = 15


def top_label(
    prob_person: npt.ArrayLike, labels: npt.ArrayLike
) -> tuple[FloatArray, IntArray]:
    """Top-label ``(confidence, correct)`` from P(person) and binary labels."""
    p, y = scores_and_outcomes(prob_person, labels, "prob_person", "labels")
    predicted = (p > 0.5).astype(np.int64)
    return np.maximum(p, 1.0 - p), (predicted == y).astype(np.int64)


def count_exact_ties(prob_person: npt.ArrayLike) -> int:
    """Number of predictions with ``p == 0.5`` exactly — each one predicted "no person".

    For the ReLU evidential head ``p = 0.5`` exactly iff ``e1 == e2``; the designed
    zero-evidence state ``e = (0, 0)`` is the main source, so the tie rate is an upper bound
    on evidence collapse (looser under INT8, where unequal evidence can round to a tie).
    Reported per artifact, like the NLL clip count (DECISIONS.md).
    """
    p = unit_interval(prob_person, "prob_person")
    return int(np.count_nonzero(p == 0.5))


def positive_class(
    prob_person: npt.ArrayLike, labels: npt.ArrayLike
) -> tuple[FloatArray, IntArray]:
    """Positive-class ``(p(person), is_person)`` — the secondary ECE formulation."""
    return scores_and_outcomes(prob_person, labels, "prob_person", "labels")


def _check_bins(n_bins: int) -> None:
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")


def _binned_ece(
    conf: FloatArray, outcome: IntArray, bin_index: IntArray, n_bins: int
) -> float:
    sum_conf = np.bincount(bin_index, weights=conf, minlength=n_bins)
    sum_outcome = np.bincount(bin_index, weights=outcome, minlength=n_bins)
    value = float(np.abs(sum_conf - sum_outcome).sum() / len(conf))
    return min(value, 1.0)  # guards float rounding only; the exact value is <= 1


def ece_equal_width(
    confidence: npt.ArrayLike, outcome: npt.ArrayLike, n_bins: int
) -> float:
    """ECE with ``n_bins`` equal-width bins over [0, 1]."""
    _check_bins(n_bins)
    conf, out = scores_and_outcomes(confidence, outcome, "confidence", "outcome")
    index = np.minimum((conf * n_bins).astype(np.int64), n_bins - 1)
    return _binned_ece(conf, out, index, n_bins)


def ece_adaptive(
    confidence: npt.ArrayLike, outcome: npt.ArrayLike, n_bins: int = ADAPTIVE_BINS
) -> float:
    """ECE with ``n_bins`` equal-mass bins; tied confidences always share a bin."""
    _check_bins(n_bins)
    conf, out = scores_and_outcomes(confidence, outcome, "confidence", "outcome")
    _, inverse, counts = np.unique(conf, return_inverse=True, return_counts=True)
    before = np.cumsum(counts) - counts
    group_bin = np.minimum(before * n_bins // len(conf), n_bins - 1)
    return _binned_ece(conf, out, group_bin[inverse].astype(np.int64), n_bins)


def ece_report(prob_person: npt.ArrayLike, labels: npt.ArrayLike) -> dict[str, float]:
    """Every ECE variant, both formulations: ``{formulation}_{ew10|ew15|ew20|adaptive15}``."""
    report: dict[str, float] = {}
    for name, (conf, out) in (
        ("top_label", top_label(prob_person, labels)),
        ("positive_class", positive_class(prob_person, labels)),
    ):
        for n_bins in EQUAL_WIDTH_BINS:
            report[f"{name}_ew{n_bins}"] = ece_equal_width(conf, out, n_bins)
        report[f"{name}_adaptive{ADAPTIVE_BINS}"] = ece_adaptive(
            conf, out, ADAPTIVE_BINS
        )
    return report
