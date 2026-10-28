"""Gate 3 evidence instrumentation: collapse count and S percentiles by correctness.

S-bar alone is a mean and hides bimodality: most samples collapsed (S = 2) plus a few with
huge evidence gives a healthy mean and a broken model. Percentiles split by correctness
expose it. FP32 and boundary_int8 only — full_int8 outputs no evidence (DECISIONS.md).
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from src.metrics.evidence import COLLAPSE_ATOL, evidence_diagnostics


def test_collapse_counts_zero_and_functionally_zero_evidence() -> None:
    evidence = np.array([[0.0, 0.0], [0.0, 0.0], [1e-9, 0.0], [0.5, 0.0]])
    diag = evidence_diagnostics(evidence, np.array([0, 0, 0, 0]))
    assert diag.n == 4
    assert diag.n_collapsed == 3


def test_collapse_tolerance_is_exclusive_above_atol() -> None:
    evidence = np.array([[COLLAPSE_ATOL, 0.0], [2 * COLLAPSE_ATOL, 0.0]])
    assert evidence_diagnostics(evidence, np.array([0, 0])).n_collapsed == 1


def test_percentiles_hand_computed_linear_interpolation() -> None:
    # all predicted class 0 (e0 > e1) and label 0 -> correct; S = 2 + sum(e) = 2..6
    evidence = np.array([[0.1, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    evidence[0] = [
        0.0,
        0.0,
    ]  # S = 2 exactly; tie predicts class 0 -> correct with y = 0
    diag = evidence_diagnostics(evidence, np.zeros(5, dtype=np.int64))
    assert diag.strength_incorrect is None
    s = diag.strength_correct
    assert s is not None
    # S = [2, 3, 4, 5, 6]: P10 = 2 + 0.4 * 1, P50 = 4, P90 = 5 + 0.6 * 1
    assert (s.p10, s.p50, s.p90) == pytest.approx((2.4, 4.0, 5.6))


def test_bimodal_collapse_is_visible_though_the_mean_looks_healthy() -> None:
    evidence = np.array([[0.0, 0.0]] * 9 + [[0.0, 1000.0]])
    labels = np.array([0] * 9 + [1])
    strength = evidence.sum(axis=1) + 2
    assert strength.mean() > 100  # S-bar says "plenty of evidence"
    diag = evidence_diagnostics(evidence, labels)
    assert diag.n_collapsed == 9
    assert diag.strength_correct is not None
    assert diag.strength_correct.p50 == 2.0  # the median says "collapsed"


def test_correct_and_incorrect_are_split_by_prediction_rule() -> None:
    # sample 0: e1 > e0 -> person, y = 1 correct (S = 5)
    # sample 1: e1 > e0 -> person, y = 0 wrong   (S = 9)
    # sample 2: tie at zero evidence -> no person, y = 1 wrong (S = 2)
    evidence = np.array([[1.0, 2.0], [3.0, 4.0], [0.0, 0.0]])
    diag = evidence_diagnostics(evidence, np.array([1, 0, 1]))
    assert diag.strength_correct is not None and diag.strength_incorrect is not None
    assert diag.strength_correct.p50 == 5.0
    assert diag.strength_incorrect.p50 == pytest.approx(5.5)  # median of {9, 2}


def test_all_incorrect_leaves_correct_group_empty() -> None:
    diag = evidence_diagnostics(np.array([[0.0, 1.0]]), np.array([0]))
    assert diag.strength_correct is None
    assert diag.strength_incorrect is not None


@pytest.mark.parametrize(
    ("evidence", "labels", "match"),
    [
        (np.zeros((0, 2)), np.array([], dtype=np.int64), "empty"),
        (np.zeros((2, 3)), np.array([0, 1]), "shape"),
        (np.array([[np.nan, 0.0]]), np.array([0]), "finite"),
        (np.array([[-0.1, 0.0]]), np.array([0]), "non-negative"),
        (np.zeros((2, 2)), np.array([0]), "length"),
        (np.zeros((1, 2)), np.array([2]), "0 or 1"),
    ],
)
def test_invalid_inputs_raise(
    evidence: np.ndarray, labels: np.ndarray, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        evidence_diagnostics(evidence, labels)


def test_invalid_tolerance_raises() -> None:
    with pytest.raises(ValueError, match="atol"):
        evidence_diagnostics(np.zeros((1, 2)), np.array([0]), atol=-1.0)


pairs = st.integers(1, 40).flatmap(
    lambda n: st.tuples(
        arrays(
            np.float64, (n, 2), elements=st.sampled_from([0.0, 0.5, 1.0, 3.0, 50.0])
        ),
        arrays(np.int64, n, elements=st.integers(0, 1)),
    )
)


@given(pairs)
@settings(max_examples=200, deadline=None)
def test_invariants(data: tuple[np.ndarray, np.ndarray]) -> None:
    evidence, labels = data
    diag = evidence_diagnostics(evidence, labels)
    assert 0 <= diag.n_collapsed <= diag.n
    for group in (diag.strength_correct, diag.strength_incorrect):
        if group is not None:
            assert 2.0 <= group.p10 <= group.p50 <= group.p90  # S >= K = 2 always
    perm = np.random.default_rng(len(labels)).permutation(len(labels))
    assert evidence_diagnostics(evidence[perm], labels[perm]) == diag
