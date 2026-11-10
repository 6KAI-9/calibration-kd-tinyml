"""ROC curve and AUC. Expected values are hand-computed; INT8 scores tie, so ties are the point."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from src.metrics.roc import auc, roc_curve


@pytest.mark.parametrize(
    ("scores", "labels", "want"),
    [
        ([0.9, 0.1], [1, 0], 1.0),
        ([0.1, 0.9], [1, 0], 0.0),
        ([0.5, 0.5], [1, 0], 0.5),
        # Pairs: (.8,.4)=1 (.8,.2)=1 (.4,.4)=1/2 (.4,.2)=1, over 4.
        ([0.8, 0.4, 0.4, 0.2], [1, 1, 0, 0], 0.875),
    ],
)
def test_auc_hand_computed(scores: list[float], labels: list[int], want: float) -> None:
    assert auc(scores, labels) == pytest.approx(want)


def test_tied_scores_move_the_curve_together() -> None:
    fpr, tpr = roc_curve([0.8, 0.4, 0.4, 0.2], [1, 1, 0, 0])
    assert fpr.tolist() == [0.0, 0.0, 0.5, 1.0]
    assert tpr.tolist() == [0.0, 0.5, 1.0, 1.0]


def test_one_class_is_refused() -> None:
    with pytest.raises(ValueError, match="both classes"):
        auc([0.1, 0.2], [1, 1])


def test_curve_also_refuses_one_class() -> None:
    with pytest.raises(ValueError, match="both classes"):
        roc_curve([0.1, 0.2], [0, 0])


@given(
    st.lists(
        st.tuples(st.sampled_from([0.0, 0.25, 0.5, 0.75, 1.0]), st.integers(0, 1)),
        min_size=2,
        max_size=40,
    ).filter(lambda rows: len({y for _, y in rows}) == 2)
)
def test_rank_auc_equals_the_area_under_the_curve(
    rows: list[tuple[float, int]],
) -> None:
    scores, labels = zip(*rows, strict=True)
    fpr, tpr = roc_curve(scores, labels)
    assert auc(scores, labels) == pytest.approx(float(np.trapezoid(tpr, fpr)))
