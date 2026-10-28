"""Risk-coverage and AURC: the four corrected §13.2 invariants plus tie handling."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from src.metrics.risk_coverage import (
    aurc,
    excess_aurc,
    optimal_aurc,
    risk_coverage_curve,
)

pairs = st.integers(1, 64).flatmap(
    lambda n: st.tuples(
        arrays(np.float64, n, elements=st.sampled_from([0.5, 0.625, 0.75, 0.875, 1.0])),
        arrays(np.int64, n, elements=st.integers(0, 1)),
    )
)


def test_curve_counterexample_risk_is_not_monotone() -> None:
    """Why §13.2's original property was wrong: top-ranked error, then correct ones."""
    curve = risk_coverage_curve(np.array([1.0, 0.9, 0.8]), np.array([0, 1, 1]))
    np.testing.assert_allclose(curve.coverage, [1 / 3, 2 / 3, 1.0])
    np.testing.assert_allclose(curve.risk, [1.0, 0.5, 1 / 3])


def test_tied_confidences_enter_together() -> None:
    curve = risk_coverage_curve(np.array([0.9, 0.9, 0.6]), np.array([1, 0, 1]))
    np.testing.assert_allclose(curve.coverage, [2 / 3, 1.0])
    np.testing.assert_allclose(curve.risk, [0.5, 1 / 3])
    np.testing.assert_array_equal(curve.errors, [1, 1])


def test_all_confidences_equal_give_one_point() -> None:
    curve = risk_coverage_curve(np.full(4, 0.5), np.array([1, 0, 1, 1]))
    np.testing.assert_allclose(curve.coverage, [1.0])
    np.testing.assert_allclose(curve.risk, [0.25])
    assert aurc(np.full(4, 0.5), np.array([1, 0, 1, 1])) == pytest.approx(0.25)


def test_all_correct_and_all_wrong() -> None:
    conf = np.array([0.9, 0.7, 0.6])
    assert aurc(conf, np.ones(3, dtype=np.int64)) == 0.0
    assert aurc(conf, np.zeros(3, dtype=np.int64)) == 1.0
    assert optimal_aurc(np.zeros(3, dtype=np.int64)) == 1.0
    assert excess_aurc(conf, np.ones(3, dtype=np.int64)) == 0.0


def test_perfect_ranking_has_zero_excess() -> None:
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    correct = np.array([1, 1, 0, 0])
    assert excess_aurc(conf, correct) == pytest.approx(0.0, abs=1e-15)


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError, match="empty"):
        risk_coverage_curve(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="0 or 1"):
        aurc(np.array([0.5]), np.array([3]))
    with pytest.raises(ValueError, match="empty"):
        optimal_aurc(np.array([], dtype=np.int64))


@given(pairs)
@settings(max_examples=300, deadline=None)
def test_corrected_invariants(data: tuple[np.ndarray, np.ndarray]) -> None:
    conf, correct = data
    curve = risk_coverage_curve(conf, correct)
    # 1. cumulative errors non-decreasing in coverage
    assert np.all(np.diff(curve.errors) >= 0)
    assert np.all(np.diff(curve.coverage) > 0)
    # 2. risk in [0, 1]
    assert np.all((curve.risk >= 0) & (curve.risk <= 1))
    # 3. full coverage = overall error rate
    assert curve.coverage[-1] == pytest.approx(1.0)
    assert curve.risk[-1] == pytest.approx(1 - correct.mean())
    # 4. excess AURC >= 0
    assert excess_aurc(conf, correct) >= -1e-12


@given(pairs)
@settings(max_examples=200, deadline=None)
def test_aurc_is_order_independent(data: tuple[np.ndarray, np.ndarray]) -> None:
    conf, correct = data
    perm = np.random.default_rng(len(conf)).permutation(len(conf))
    assert aurc(conf, correct) == pytest.approx(
        aurc(conf[perm], correct[perm]), abs=1e-12
    )
