"""Task 2.7: softmax KD, L = (1 - λ)·CE(y, p_S) + λ·τ²·KL(softmax(z_T/τ) ‖ softmax(z_S/τ)).

Expected values are derived by hand in the docstrings, never copied from a program run.
"""

from __future__ import annotations

import math

import keras
import numpy as np
import pytest

from src.losses.kd import KDLoss, kd_accuracy, pack_targets


def _softmax(z: list[float]) -> np.ndarray:
    e = np.exp(np.asarray(z, dtype=np.float64) - max(z))
    return (e / e.sum()).astype(np.float32)


def _loss(loss: KDLoss, y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(keras.ops.convert_to_numpy(loss(y_true, probs)))


def test_hand_computed_value() -> None:
    """z_S = (2, 0), z_T = (0, 2), y = 0, τ = 2, λ = 0.5.

    CE = -log σ(2) = ln(1 + e^-2). At τ = 2, p_T = (σ(-1), σ(1)) and p_S = (σ(1), σ(-1)), and
    ln(σ(1)/σ(-1)) = 1, so KL(p_T ‖ p_S) = -σ(-1) + σ(1) = tanh(1/2).
    """
    loss = KDLoss(temperature=2.0, lambda_kd=0.5)
    y = pack_targets(np.array([0]), np.array([[0.0, 2.0]], np.float32))
    want = 0.5 * math.log1p(math.exp(-2.0)) + 0.5 * 4.0 * math.tanh(0.5)
    assert _loss(loss, y, _softmax([2.0, 0.0])[None]) == pytest.approx(want, rel=1e-5)


def test_lambda_zero_is_plain_cross_entropy() -> None:
    loss = KDLoss(temperature=4.0, lambda_kd=0.0)
    y = pack_targets(np.array([1]), np.array([[3.0, -1.0]], np.float32))
    want = -math.log(1.0 / (1.0 + math.exp(-1.5)))  # z_S = (0, 1.5), y = 1
    assert _loss(loss, y, _softmax([0.0, 1.5])[None]) == pytest.approx(want, rel=1e-5)


def test_kl_term_vanishes_when_student_matches_teacher() -> None:
    """λ = 1 leaves only τ²·KL, which is 0 when z_S and z_T differ by a constant."""
    loss = KDLoss(temperature=4.0, lambda_kd=1.0)
    y = pack_targets(np.array([0]), np.array([[5.0, 2.0]], np.float32))
    assert _loss(loss, y, _softmax([3.0, 0.0])[None]) == pytest.approx(0.0, abs=1e-6)


def test_validation_labels_alone_score_cross_entropy() -> None:
    """A rank-1 integer label (validation, no teacher) gives the CE, i.e. the NLL §14 selects on."""
    loss = KDLoss(temperature=4.0, lambda_kd=0.7)
    want = math.log1p(math.exp(-2.0))
    assert _loss(loss, np.array([0]), _softmax([2.0, 0.0])[None]) == pytest.approx(
        want, rel=1e-5
    )


def test_batch_loss_is_the_mean() -> None:
    loss = KDLoss(temperature=2.0, lambda_kd=0.5)
    y = pack_targets(np.array([0, 1]), np.array([[0.0, 2.0], [0.0, 2.0]], np.float32))
    probs = np.stack([_softmax([2.0, 0.0]), _softmax([0.0, 2.0])])
    first = 0.5 * math.log1p(math.exp(-2.0)) + 0.5 * 4.0 * math.tanh(0.5)
    second = 0.5 * math.log1p(math.exp(-2.0))  # same tempered distributions: KL = 0
    assert _loss(loss, y, probs) == pytest.approx((first + second) / 2, rel=1e-5)


def test_accuracy_reads_the_label_column_of_packed_targets() -> None:
    y = pack_targets(np.array([0, 1, 1]), np.zeros((3, 2), np.float32))
    probs = np.stack([_softmax([2.0, 0.0]), _softmax([2.0, 0.0]), _softmax([0.0, 1.0])])
    got = keras.ops.convert_to_numpy(kd_accuracy(y, probs))
    assert got.tolist() == [1.0, 0.0, 1.0]
    assert keras.ops.convert_to_numpy(
        kd_accuracy(np.array([0, 1, 1]), probs)
    ).tolist() == [
        1.0,
        0.0,
        1.0,
    ]


def test_pack_refuses_misaligned_logits() -> None:
    with pytest.raises(ValueError, match="2 labels"):
        pack_targets(np.array([0, 1]), np.zeros((3, 2), np.float32))


@pytest.mark.parametrize(("tau", "lam"), [(0.0, 0.5), (4.0, -0.1), (4.0, 1.1)])
def test_out_of_range_settings_are_refused(tau: float, lam: float) -> None:
    with pytest.raises(ValueError):
        KDLoss(temperature=tau, lambda_kd=lam)


def test_the_loss_survives_a_keras_round_trip() -> None:
    loss = KDLoss(temperature=4.0, lambda_kd=0.5)
    again = keras.saving.deserialize_keras_object(
        keras.saving.serialize_keras_object(loss)
    )
    assert (again.temperature, again.lambda_kd) == (4.0, 0.5)
