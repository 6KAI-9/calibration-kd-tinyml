"""Task 2.4: focal loss (Lin et al., 2017) for Teacher B, on probability outputs.

``FL = -(1 - p_t)^γ · log p_t`` with ``p_t`` the probability of the true class, averaged over the
batch; no class weight α (the schema sets only ``teacher.focal_gamma``). ``γ = 0`` is plain CE.
"""

from __future__ import annotations

from typing import Any

import keras  # type: ignore[import-untyped]  # Keras ships no stubs
import numpy as np

_TINY = float(np.finfo(np.float32).tiny)


@keras.saving.register_keras_serializable(package="ckd")
class FocalLoss(keras.losses.Loss):  # type: ignore[misc]  # Loss is Any without stubs
    """Sparse-label focal loss on softmax probabilities."""

    def __init__(self, gamma: float, name: str = "focal", **kwargs: Any) -> None:
        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        super().__init__(name=name, **kwargs)
        self.gamma = float(gamma)

    def call(self, y_true: Any, y_pred: Any) -> Any:
        labels = keras.ops.cast(keras.ops.reshape(y_true, (-1,)), "int32")
        probs = keras.ops.clip(keras.ops.cast(y_pred, "float32"), _TINY, 1.0)
        p_t = keras.ops.take_along_axis(probs, labels[:, None], axis=1)[:, 0]
        return -keras.ops.power(1.0 - p_t, self.gamma) * keras.ops.log(p_t)

    def get_config(self) -> dict[str, Any]:
        config: dict[str, Any] = super().get_config()
        config.update(gamma=self.gamma)
        return config
