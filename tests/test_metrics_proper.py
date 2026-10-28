"""NLL and Brier (§12.1), including the ε-clip and its per-artifact clip count."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from src.metrics.proper_scores import NLL_EPS, brier, nll

probs = st.integers(1, 64).flatmap(
    lambda n: st.tuples(
        arrays(np.float64, n, elements=st.floats(0.0, 1.0)),
        arrays(np.int64, n, elements=st.integers(0, 1)),
    )
)


def test_nll_hand_computed() -> None:
    result = nll(np.array([0.75, 0.25]), np.array([1, 1]))
    assert result.value == pytest.approx(-(math.log(0.75) + math.log(0.25)) / 2)
    assert result.n_clipped == 0


def test_saturated_softmax_clips_and_is_counted() -> None:
    # p exactly 0 or 1, as float32 softmax produces: finite NLL, every sample counted
    result = nll(np.array([1.0, 0.0, 1.0]), np.array([1, 0, 0]))
    assert math.isfinite(result.value)
    assert result.n_clipped == 3
    # the confident error dominates: -log(eps) / 3
    assert result.value == pytest.approx(-math.log(NLL_EPS) / 3, rel=1e-6)


def test_interior_probabilities_never_clip() -> None:
    """Evidential FP32 / boundary_int8 outputs lie in (0, 1) and must show zero clips."""
    p = np.array([1 / 3, 0.5, 0.999999, 1e-6])
    assert nll(p, np.array([1, 0, 1, 0])).n_clipped == 0


def test_brier_hand_computed() -> None:
    assert brier(np.array([0.75, 0.25]), np.array([1, 1])) == pytest.approx(
        (0.0625 + 0.5625) / 2
    )


def test_brier_scores_positive_class_probability_not_confidence() -> None:
    """p = 0.2 with y = 1: positive-class (0.2 - 1)^2 = 0.64; top-label conf 0.8 would differ."""
    assert brier(np.array([0.2]), np.array([1])) == pytest.approx(0.64)
    assert brier(np.array([0.2]), np.array([0])) == pytest.approx(0.04)


def test_brier_extremes() -> None:
    assert brier(np.array([1.0, 0.0]), np.array([1, 0])) == 0.0
    assert brier(np.array([0.0, 1.0]), np.array([1, 0])) == 1.0


def test_all_one_class() -> None:
    p, y = np.full(4, 0.5), np.ones(4, dtype=np.int64)
    assert brier(p, y) == pytest.approx(0.25)
    assert nll(p, y).value == pytest.approx(math.log(2))


@pytest.mark.parametrize(
    ("p", "y", "match"),
    [
        (np.array([]), np.array([]), "empty"),
        (np.array([np.inf]), np.array([1]), "finite"),
        (np.array([-0.1]), np.array([0]), r"\[0, 1\]"),
        (np.array([0.5]), np.array([-1]), "0 or 1"),
    ],
)
def test_invalid_inputs_raise(p: np.ndarray, y: np.ndarray, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        nll(p, y)
    with pytest.raises(ValueError, match=match):
        brier(p, y)


def test_two_dimensional_labels_raise() -> None:
    with pytest.raises(ValueError, match="1-D"):
        brier(np.array([0.5, 0.5]), np.array([[0, 1]]))


def test_invalid_eps_raises() -> None:
    with pytest.raises(ValueError, match="eps"):
        nll(np.array([0.5]), np.array([1]), eps=0.0)


@given(probs)
@settings(max_examples=300, deadline=None)
def test_scores_bounded(data: tuple[np.ndarray, np.ndarray]) -> None:
    p, y = data
    result = nll(p, y)
    assert 0.0 <= result.value <= -math.log(NLL_EPS) + 1e-9
    assert 0 <= result.n_clipped <= len(p)
    assert 0.0 <= brier(p, y) <= 1.0


@given(probs)
@settings(max_examples=100, deadline=None)
def test_scoring_never_mutates_inputs(data: tuple[np.ndarray, np.ndarray]) -> None:
    """§13.2: a correction step never mutates the stored raw prediction."""
    p, y = data
    p_before, y_before = p.copy(), y.copy()
    nll(p, y)
    brier(p, y)
    np.testing.assert_array_equal(p, p_before)
    np.testing.assert_array_equal(y, y_before)
