"""Evidential (Dirichlet) classification head, in both export variants (ROADMAP §9.3, §11.2).

Evidence ``e = ReLU(Wx + b)`` is non-negative; concentration ``alpha = e + 1``; strength
``S = sum(alpha)``; expected probability ``p = alpha / S``. ReLU — not softplus or exp — is
locked (§5) because it is piecewise linear and quantizes cleanly.

Two variants, both mandatory:

* ``full_int8``     — the whole chain to ``alpha / S`` lives inside the graph, so it is
  quantized with everything else. The honest deployed artifact.
* ``boundary_int8`` — the graph stops at the ReLU evidence; ``alpha / S`` is computed on the
  host in float32 after dequantizing with the output tensor's scale and zero point.

Their calibration gap is Table 2. Never drop ``full_int8`` as an optimization.
"""

from __future__ import annotations

from typing import Any

import keras
import numpy as np
from keras import ops

VARIANTS = ("full_int8", "boundary_int8")


@keras.saving.register_keras_serializable(package="calibration_kd")
class DirichletExpectation(keras.layers.Layer):
    """Map non-negative evidence to the Dirichlet expected probability ``(e + 1) / S``."""

    def call(self, evidence: Any) -> Any:
        alpha = ops.add(evidence, 1.0)
        strength = ops.sum(alpha, axis=-1, keepdims=True)
        return ops.divide(alpha, strength)

    def compute_output_shape(
        self, input_shape: tuple[int | None, ...]
    ) -> tuple[int | None, ...]:
        return input_shape


def attach_head(
    inputs: Any,
    features: Any,
    num_classes: int,
    variant: str,
    seed: int | None = None,
) -> keras.Model:
    """Build ``inputs -> features -> evidential head`` as a Keras model.

    ``features`` is a symbolic tensor computed from ``inputs`` (pass ``inputs`` itself for a
    head-only model); a spatial feature map is global-average-pooled first. The model
    outputs expected probabilities for ``full_int8`` and raw ReLU evidence for
    ``boundary_int8``. Layer names ``evidence_logits`` / ``evidence`` are shared by both
    variants so weights can be moved between them. ``seed`` fixes the dense kernel's
    initial draw (default: Keras's global RNG).
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    x = features
    if len(x.shape) > 2:
        x = keras.layers.GlobalAveragePooling2D(name="pool")(x)
    logits = keras.layers.Dense(
        num_classes,
        name="evidence_logits",
        kernel_initializer=keras.initializers.GlorotUniform(seed=seed),
    )(x)
    evidence = keras.layers.ReLU(name="evidence")(logits)
    output = (
        DirichletExpectation(name="expected_probability")(evidence)
        if variant == "full_int8"
        else evidence
    )
    return keras.Model(inputs, output, name=f"evidential_{variant}")


def dirichlet_from_evidence(
    evidence: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Host-side float32 ``(alpha, S, p)`` from evidence of shape ``(batch, K)``.

    ``S`` keeps its last axis (shape ``(batch, 1)``) so ``p = alpha / S`` broadcasts.
    """
    alpha = np.asarray(evidence, dtype=np.float32) + np.float32(1.0)
    strength = alpha.sum(axis=-1, keepdims=True, dtype=np.float32)
    return alpha, strength, alpha / strength


def boundary_host_probability(
    q_evidence: np.ndarray, scale: float, zero_point: int
) -> np.ndarray:
    """``boundary_int8`` host step: dequantize int8 evidence, then ``alpha / S`` in float32."""
    q = np.asarray(q_evidence, dtype=np.float32)
    evidence = (q - np.float32(zero_point)) * np.float32(scale)
    return dirichlet_from_evidence(evidence)[2]
