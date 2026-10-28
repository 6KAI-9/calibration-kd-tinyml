"""ECE: §12.1/§12.2, §13.1 rows 10-11, §13.2, and the adversarial cases in DECISIONS.md."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from src.metrics.ece import (
    count_exact_ties,
    ece_adaptive,
    ece_equal_width,
    ece_report,
    positive_class,
    top_label,
)

BINS = [10, 15, 20]
probs = st.integers(1, 64).flatmap(
    lambda n: st.tuples(
        arrays(np.float64, n, elements=st.floats(0.0, 1.0)),
        arrays(np.int64, n, elements=st.integers(0, 1)),
    )
)


# --- §13.1 rows 10-11 ---------------------------------------------------------------


@pytest.mark.parametrize("n_bins", BINS)
def test_ece_sanity_perfectly_calibrated_is_zero(n_bins: int) -> None:
    # confidence 0.75 everywhere, exactly 3 of 4 correct
    conf = np.full(8, 0.75)
    correct = np.array([1, 1, 1, 0, 1, 1, 1, 0])
    assert ece_equal_width(conf, correct, n_bins) == 0.0
    assert ece_adaptive(conf, correct, 15) == 0.0


@pytest.mark.parametrize("n_bins", BINS)
def test_ece_sanity_maximally_overconfident_is_one(n_bins: int) -> None:
    conf = np.ones(6)
    correct = np.zeros(6, dtype=np.int64)
    assert ece_equal_width(conf, correct, n_bins) == 1.0
    assert ece_adaptive(conf, correct, 15) == 1.0


# --- adversarial ----------------------------------------------------------------------


def test_all_confidences_at_half_form_one_adaptive_bin() -> None:
    conf = np.full(10, 0.5)
    correct = np.array([1] * 7 + [0] * 3)
    # one tied group -> one bin: |0.7 - 0.5|
    assert ece_adaptive(conf, correct, 15) == pytest.approx(0.2)
    assert ece_equal_width(conf, correct, 15) == pytest.approx(0.2)


def test_confidence_exactly_zero_and_one_land_in_end_bins() -> None:
    # positive-class formulation can see p = 0 and p = 1
    p = np.array([0.0, 0.0, 1.0, 1.0])
    y = np.array([0, 1, 1, 1])
    # bin0: mean p 0 vs freq 0.5 -> 0.5 * 0.5; last bin: 1 vs 1 -> 0
    assert ece_equal_width(p, y, 10) == pytest.approx(0.25)


def test_single_sample_bins() -> None:
    conf = np.array([0.55, 0.65, 0.85, 0.95])
    correct = np.array([1, 0, 1, 0])
    # each sample alone in its bin: (0.45 + 0.65 + 0.15 + 0.95) / 4
    assert ece_equal_width(conf, correct, 10) == pytest.approx(0.55)
    assert ece_adaptive(conf, correct, 15) == pytest.approx(0.55)


def test_mostly_empty_bins_do_not_contribute() -> None:
    conf = np.array([0.95, 0.95])
    correct = np.array([1, 1])
    assert ece_equal_width(conf, correct, 20) == pytest.approx(0.05)


def test_all_one_class() -> None:
    p = np.full(5, 0.8)
    y = np.ones(5, dtype=np.int64)
    conf, correct = top_label(p, y)
    assert ece_equal_width(conf, correct, 15) == pytest.approx(0.2)
    pc, yc = positive_class(p, y)
    assert ece_equal_width(pc, yc, 15) == pytest.approx(0.2)


def test_perfectly_separated_is_calibrated() -> None:
    p = np.array([0.0, 0.0, 1.0, 1.0])
    y = np.array([0, 0, 1, 1])
    report = ece_report(p, y)
    assert all(v == 0.0 for v in report.values())


def test_exact_tie_counter_counts_only_exact_half() -> None:
    p = np.array([0.5, 0.5, 0.25, 0.5000001, 0.4999999, np.float32(0.5)])
    assert count_exact_ties(p) == 3


def test_zero_evidence_state_is_an_exact_tie() -> None:
    """ReLU evidence e = (0, 0): alpha = (1, 1), S = 2, p = 1/2 exactly — argmax says 'no person'."""
    alpha = np.array([1.0, 1.0], dtype=np.float32)
    p_person = alpha[1] / alpha.sum()
    assert count_exact_ties([p_person]) == 1
    _, correct = top_label([p_person], [1])
    assert correct.tolist() == [0]


def test_exact_tie_counter_rejects_invalid_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        count_exact_ties([])


def test_tie_at_half_predicts_no_person() -> None:
    conf, correct = top_label(np.array([0.5, 0.5]), np.array([0, 1]))
    np.testing.assert_array_equal(conf, [0.5, 0.5])
    np.testing.assert_array_equal(correct, [1, 0])


def test_report_has_both_formulations_and_all_schemes() -> None:
    report = ece_report(np.array([0.2, 0.9]), np.array([0, 1]))
    assert set(report) == {
        f"{form}_{scheme}"
        for form in ("top_label", "positive_class")
        for scheme in ("ew10", "ew15", "ew20", "adaptive15")
    }


# --- invalid input is rejected, never silently computed ---------------------------------


@pytest.mark.parametrize(
    ("conf", "outcome", "match"),
    [
        (np.array([]), np.array([]), "empty"),
        (np.array([0.5, np.nan]), np.array([1, 0]), "finite"),
        (np.array([0.5, 1.5]), np.array([1, 0]), r"\[0, 1\]"),
        (np.array([0.5, 0.6]), np.array([1, 2]), "0 or 1"),
        (np.array([0.5, 0.6]), np.array([1]), "length"),
        (np.array([[0.5, 0.6]]), np.array([[1, 0]]), "1-D"),
    ],
)
def test_invalid_inputs_raise(
    conf: np.ndarray, outcome: np.ndarray, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        ece_equal_width(conf, outcome, 15)


def test_non_positive_bin_count_raises() -> None:
    with pytest.raises(ValueError, match="n_bins"):
        ece_equal_width(np.array([0.5]), np.array([1]), 0)
    with pytest.raises(ValueError, match="n_bins"):
        ece_adaptive(np.array([0.5]), np.array([1]), 0)


# --- §13.2 properties --------------------------------------------------------------------


@given(probs)
@settings(max_examples=300, deadline=None)
def test_every_ece_variant_in_unit_interval(
    data: tuple[np.ndarray, np.ndarray],
) -> None:
    for value in ece_report(*data).values():
        assert 0.0 <= value <= 1.0


@given(probs, st.randoms(use_true_random=False))
@settings(max_examples=200, deadline=None)
def test_adaptive_ece_is_order_independent(
    data: tuple[np.ndarray, np.ndarray], rnd: object
) -> None:
    p, y = data
    conf, correct = top_label(p, y)
    perm = np.random.default_rng(len(p)).permutation(len(p))
    assert ece_adaptive(conf, correct, 15) == pytest.approx(
        ece_adaptive(conf[perm], correct[perm], 15), abs=1e-12
    )
