"""The metric block of a results file, assembled once (§12.1) — hand-computed expectations."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from src.metrics.ece import ece_report
from src.metrics.report import f1_score, score_predictions
from src.results import parse_result
from tests.results_factory import make_result

P = np.array([0.9, 0.2, 0.6, 0.4])
Y = np.array([1, 0, 0, 1])


def test_scalar_metrics_hand_computed() -> None:
    m = score_predictions(P, Y)
    # predicted 1,0,1,0 against 1,0,0,1: two right; tp=1, fp=1, fn=1.
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)
    assert m["brier"] == pytest.approx((0.01 + 0.04 + 0.36 + 0.36) / 4)
    expected_nll = -(math.log(0.9) + math.log(0.8) + math.log(0.4) + math.log(0.4)) / 4
    assert m["nll"] == pytest.approx(expected_nll)
    assert m["nll_clipped"] == 0 and m["n_ties"] == 0


def test_every_ece_variant_is_carried() -> None:
    assert score_predictions(P, Y)["ece"] == ece_report(P, Y)


def test_aurc_uses_top_label_confidence_hand_computed() -> None:
    # Confidence 0.9 right, 0.8 right, 0.6 wrong, 0.6 wrong. Widths 1/4, 1/4, 2/4 with
    # risks 0, 0, 2/4 give AURC 1/4. The optimum for 2 errors of 4 is (1/3 + 2/4) / 4.
    m = score_predictions(P, Y)
    assert m["aurc"] == pytest.approx(0.25)
    assert m["excess_aurc"] == pytest.approx(0.25 - (1 / 3 + 2 / 4) / 4)


def test_ties_are_counted_and_predicted_no_person() -> None:
    m = score_predictions(np.array([0.5, 0.5]), np.array([0, 1]))
    assert m["n_ties"] == 2 and m["accuracy"] == pytest.approx(0.5)


def test_clipped_probabilities_are_counted() -> None:
    assert score_predictions(np.array([1.0, 0.5]), np.array([1, 0]))["nll_clipped"] == 1


def test_footprint_and_empty_evidence_are_carried() -> None:
    m = score_predictions(P, Y, size_kb=301.5, arena_kb=88.25)
    assert m["size_kb"] == 301.5 and m["arena_kb"] == 88.25 and m["evidence"] is None
    m = score_predictions(P, Y)
    assert m["size_kb"] is None and m["arena_kb"] is None


def test_f1_hand_computed() -> None:
    # tp=2, fp=1, fn=1
    assert f1_score(np.array([1, 1, 1, 0]), np.array([1, 1, 0, 1])) == pytest.approx(
        2 / 3
    )


def test_f1_without_any_positive_is_zero() -> None:
    assert f1_score(np.array([0, 0]), np.array([0, 0])) == 0.0


def test_f1_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="length"):
        f1_score(np.array([0, 1]), np.array([1]))


pairs = st.integers(1, 64).flatmap(
    lambda n: st.tuples(
        arrays(np.float64, n, elements=st.floats(0.0, 1.0)),
        arrays(np.int64, n, elements=st.integers(0, 1)),
    )
)


@settings(max_examples=100, deadline=None)
@given(pairs)
def test_any_valid_prediction_yields_a_schema_valid_result(
    pair: tuple[np.ndarray, np.ndarray],
) -> None:
    """Rounding must never push a metric out of the range the results schema enforces."""
    p, y = pair
    raw = make_result(n=len(p))
    raw["metrics"] = score_predictions(p, y)
    parse_result(raw)
