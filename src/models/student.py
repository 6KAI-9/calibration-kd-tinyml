"""Student: MobileNetV1 ×0.25 @ 96×96, ported from the MLPerf Tiny VWW reference (§5, Gate 1).

Reference: ``mlcommons/tiny`` ``benchmark/training/visual_wake_words/vww_model.py`` at
``4addd0f`` — a 3×3/2 stem conv with 8 filters, then 13 depthwise-separable blocks, every
conv followed by BatchNorm and plain ReLU (not ReLU6), regular conv kernels ``he_normal``
with L2 1e-4, biases kept. Depthwise kernels follow what the reference *actually* trained:
it passes ``kernel_*`` kwargs to ``DepthwiseConv2D``, which tf-keras ignores for the depthwise
kernel, so the effective init is ``glorot_uniform`` with no L2 (DECISIONS.md, student entry).

Heads. Every grid cell shares this backbone; only the head differs. Both heads pool with
``GlobalAveragePooling2D`` (numerically the reference's full-map ``AveragePooling2D`` +
``Flatten``). ``softmax``: ``Dense(2)`` logits (named ``logits``, kept for KD) + softmax, as
in the reference. ``evidential``: the P0 Dirichlet head (``src/models/evidential_head.py``)
in either export variant.

Initial weights are a pure function of ``seed``: every initializer gets its own seed drawn
from ``numpy.random.SeedSequence(seed)``, so no global RNG state reaches the build (§13.2).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import keras
import numpy as np
import yaml

from src.models.evidential_head import VARIANTS, attach_head

SCHEMA = Path(__file__).resolve().parents[2] / "configs" / "experiment_schema.yaml"
RESOLUTION = 96
NUM_CLASSES = 2
STEM_FILTERS = 8
# (depthwise stride, pointwise filters) for the 13 depthwise-separable blocks.
BLOCKS = (
    (1, 16), (2, 32), (1, 32), (2, 64), (1, 64), (2, 128),
    (1, 128), (1, 128), (1, 128), (1, 128), (1, 128), (2, 256), (1, 256),
)  # fmt: skip
L2 = 1e-4
HEADS = ("softmax", "evidential")


class _Seeds:
    """Distinct per-initializer seeds derived from one run seed."""

    def __init__(self, seed: int) -> None:
        self._state = iter(
            np.random.SeedSequence(seed).generate_state(4 * len(BLOCKS) + 8).tolist()
        )

    def next(self) -> int:
        return int(next(self._state))


def _conv_bn_relu(
    x: Any, filters: int, kernel: int, stride: int, name: str, seeds: _Seeds
) -> Any:
    x = keras.layers.Conv2D(
        filters, kernel, strides=stride, padding="same", name=name,
        kernel_initializer=keras.initializers.HeNormal(seed=seeds.next()),
        kernel_regularizer=keras.regularizers.L2(L2),
    )(x)  # fmt: skip
    x = keras.layers.BatchNormalization(name=f"{name}_bn")(x)
    return keras.layers.ReLU(name=f"{name}_relu")(x)


def _depthwise_bn_relu(x: Any, stride: int, name: str, seeds: _Seeds) -> Any:
    x = keras.layers.DepthwiseConv2D(
        3, strides=stride, padding="same", name=name,
        depthwise_initializer=keras.initializers.GlorotUniform(seed=seeds.next()),
    )(x)  # fmt: skip
    x = keras.layers.BatchNormalization(name=f"{name}_bn")(x)
    return keras.layers.ReLU(name=f"{name}_relu")(x)


def backbone(inputs: Any, seeds: _Seeds) -> Any:
    """The reference feature extractor: ``[B, 96, 96, 3] -> [B, 3, 3, 256]``."""
    x = _conv_bn_relu(inputs, STEM_FILTERS, 3, 2, "stem", seeds)
    for i, (stride, filters) in enumerate(BLOCKS, start=1):
        x = _depthwise_bn_relu(x, stride, f"block{i}_dw", seeds)
        x = _conv_bn_relu(x, filters, 1, 1, f"block{i}_pw", seeds)
    return x


def build_student(head: str, *, seed: int, variant: str = "full_int8") -> keras.Model:
    """MobileNetV1 ×0.25 with a ``softmax`` or ``evidential`` head, initialised from ``seed``.

    ``variant`` selects the evidential export variant (``full_int8`` | ``boundary_int8``)
    and is ignored for the softmax head.
    """
    if head not in HEADS:
        raise ValueError(f"head must be one of {HEADS}, got {head!r}")
    seeds = _Seeds(seed)
    inputs = keras.Input(shape=(RESOLUTION, RESOLUTION, 3), name="image")
    features = backbone(inputs, seeds)
    head_seed = seeds.next()
    if head == "evidential":
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        return attach_head(inputs, features, NUM_CLASSES, variant, seed=head_seed)
    pooled = keras.layers.GlobalAveragePooling2D(name="pool")(features)
    logits = keras.layers.Dense(
        NUM_CLASSES, name="logits",
        kernel_initializer=keras.initializers.GlorotUniform(seed=head_seed),
    )(pooled)  # fmt: skip
    probability = keras.layers.Softmax(name="probability")(logits)
    return keras.Model(inputs, probability, name="student_softmax")


def build_from_schema(
    *, seed: int, variant: str = "full_int8", path: Path = SCHEMA
) -> keras.Model:
    """The configured student (``model.student``, ``model.head``)."""
    with path.open(encoding="utf-8") as fh:
        model_cfg = yaml.safe_load(fh)["model"]
    if model_cfg["student"] != "mobilenet_v1_025":
        raise ValueError(f"unsupported student {model_cfg['student']!r}")
    return build_student(model_cfg["head"], seed=seed, variant=variant)
