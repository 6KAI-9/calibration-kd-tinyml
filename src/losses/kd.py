"""Task 2.7: softmax knowledge distillation (Hinton et al., 2015) for a softmax student.

``L = (1 - λ)·CE(y, p_S) + λ·τ²·KL(softmax(z_T/τ) ‖ softmax(z_S/τ))``

The student model outputs probabilities, not logits, so that training, checkpointing, resume and
INT8 export use the one model the baseline uses. Its logits are recovered as ``log p_S``: softmax
is shift-invariant, so ``softmax(log p_S / τ) = softmax(z_S / τ)`` exactly while ``p_S`` is above
the clip, which only binds past a logit gap of ~87 (float32's smallest normal).

Training targets are packed as ``[label, z_T0, z_T1]`` (``pack_targets``); a rank-1 integer label,
as validation yields, scores the plain CE, i.e. the validation NLL that §14 selects τ and λ on.
"""

from __future__ import annotations

from typing import Any

import keras  # type: ignore[import-untyped]  # Keras ships no stubs
import numpy as np

_TINY = float(np.finfo(np.float32).tiny)


def pack_targets(labels: np.ndarray, teacher_logits: np.ndarray) -> np.ndarray:
    """``float32 [N, 3]``: the label, then the teacher's two logits, for record ``i`` in row ``i``."""
    if teacher_logits.shape != (labels.size, 2):
        raise ValueError(
            f"{labels.size} labels but teacher logits of shape {teacher_logits.shape}"
        )
    return np.concatenate(
        [labels.reshape(-1, 1).astype(np.float32), teacher_logits.astype(np.float32)],
        axis=1,
    )


def _split(y_true: Any) -> tuple[Any, Any | None]:
    """Integer labels, and the teacher logits when ``y_true`` is packed."""
    if len(y_true.shape) == 2 and y_true.shape[-1] == 3:
        return keras.ops.cast(y_true[:, 0], "int32"), y_true[:, 1:]
    return keras.ops.cast(keras.ops.reshape(y_true, (-1,)), "int32"), None


@keras.saving.register_keras_serializable(package="ckd")
class KDLoss(keras.losses.Loss):  # type: ignore[misc]  # Loss is Any without stubs
    """Softmax KD on probability outputs; plain CE when no teacher logits come with the labels."""

    def __init__(
        self, temperature: float, lambda_kd: float, name: str = "kd", **kwargs: Any
    ) -> None:
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if not 0.0 <= lambda_kd <= 1.0:
            raise ValueError(f"lambda_kd must be in [0, 1], got {lambda_kd}")
        super().__init__(name=name, **kwargs)
        self.temperature = float(temperature)
        self.lambda_kd = float(lambda_kd)

    def call(self, y_true: Any, y_pred: Any) -> Any:
        labels, teacher = _split(y_true)
        y_pred = keras.ops.cast(y_pred, "float32")
        log_p = keras.ops.log(keras.ops.clip(y_pred, _TINY, 1.0))
        ce = -keras.ops.take_along_axis(log_p, labels[:, None], axis=1)[:, 0]
        if teacher is None:
            return ce
        tau = self.temperature
        log_student = keras.ops.log_softmax(log_p / tau, axis=-1)
        log_teacher = keras.ops.log_softmax(
            keras.ops.cast(teacher, "float32") / tau, axis=-1
        )
        kl = keras.ops.sum(
            keras.ops.exp(log_teacher) * (log_teacher - log_student), axis=-1
        )
        return (1.0 - self.lambda_kd) * ce + self.lambda_kd * tau**2 * kl

    def get_config(self) -> dict[str, Any]:
        config: dict[str, Any] = super().get_config()
        config.update(temperature=self.temperature, lambda_kd=self.lambda_kd)
        return config


def kd_accuracy(y_true: Any, y_pred: Any) -> Any:
    """Per-record 0/1 accuracy reading the label column of packed targets (or plain labels)."""
    labels, _ = _split(y_true)
    predicted = keras.ops.cast(keras.ops.argmax(y_pred, axis=-1), "int32")
    return keras.ops.cast(keras.ops.equal(predicted, labels), "float32")


kd_accuracy = keras.saving.register_keras_serializable(package="ckd")(kd_accuracy)
