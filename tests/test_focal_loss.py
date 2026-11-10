"""Task 2.4: focal loss (Lin et al., 2017), FL = -(1 - p_t)^γ · log p_t, on probability outputs.

Expected values are hand-derived in each test, never copied from a program run.
"""

from __future__ import annotations

import math

import keras
import numpy as np
import pytest

from src.losses.focal import FocalLoss


def _loss(loss: FocalLoss, labels: list[int], probs: list[list[float]]) -> float:
    return float(
        keras.ops.convert_to_numpy(loss(np.array(labels), np.array(probs, np.float32)))
    )


def test_hand_computed_value() -> None:
    """p_t = 0.8, γ = 2: (1 - 0.8)^2 · -ln 0.8 = 0.04 · ln 1.25."""
    want = 0.04 * math.log(1.25)
    assert _loss(FocalLoss(gamma=2.0), [1], [[0.2, 0.8]]) == pytest.approx(
        want, rel=1e-5
    )


def test_gamma_zero_is_cross_entropy() -> None:
    want = -math.log(0.3)
    assert _loss(FocalLoss(gamma=0.0), [0], [[0.3, 0.7]]) == pytest.approx(
        want, rel=1e-5
    )


def test_the_batch_loss_is_the_mean() -> None:
    """Rows: p_t = 0.8 → 0.04·ln 1.25; p_t = 0.5 → 0.25·ln 2."""
    want = (0.04 * math.log(1.25) + 0.25 * math.log(2.0)) / 2
    got = _loss(FocalLoss(gamma=2.0), [1, 0], [[0.2, 0.8], [0.5, 0.5]])
    assert got == pytest.approx(want, rel=1e-5)


def test_confident_correct_records_weigh_less_than_under_ce() -> None:
    focal = _loss(FocalLoss(gamma=2.0), [1], [[0.05, 0.95]])
    ce = _loss(FocalLoss(gamma=0.0), [1], [[0.05, 0.95]])
    assert focal < ce * 0.01  # (0.05)^2 = 0.0025


def test_negative_gamma_is_refused() -> None:
    with pytest.raises(ValueError):
        FocalLoss(gamma=-1.0)


def test_the_loss_survives_a_keras_round_trip() -> None:
    again = keras.saving.deserialize_keras_object(
        keras.saving.serialize_keras_object(FocalLoss(gamma=2.0))
    )
    assert again.gamma == 2.0
