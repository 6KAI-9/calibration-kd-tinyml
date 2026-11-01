"""Verify that a fixed seed reproduces training bit for bit (ROADMAP §0.4).

Trains a small MobileNet-style network (depthwise conv, batch norm, ReLU, dense) for a few
optimizer steps, twice, from scratch at one seed, and asserts the resulting weights are
byte-identical, under the flags in ``scripts/env.sh``. If this fails, nothing downstream is
reproducible. ``scripts/verify_training_determinism.py`` is the same claim across processes on
real shards.

Exit code 0 on identical weights, 1 otherwise.
"""

from __future__ import annotations

import os
import sys

import keras
import numpy as np
import tensorflow as tf

SEED = 42
STEPS = 2
BATCH = 16
RES = 32


def _build_model() -> keras.Model:
    """A miniature of the student's building blocks, so their kernels are exercised."""
    inputs = keras.Input(shape=(RES, RES, 3))
    x = keras.layers.Conv2D(8, 3, strides=2, padding="same", use_bias=False)(inputs)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.ReLU()(x)
    x = keras.layers.DepthwiseConv2D(3, padding="same", use_bias=False)(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.ReLU()(x)
    x = keras.layers.Conv2D(16, 1, use_bias=False)(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    outputs = keras.layers.Dense(2)(x)
    return keras.Model(inputs, outputs)


def train_steps(seed: int, steps: int) -> list[np.ndarray]:
    """Build a fresh model at ``seed``, run ``steps`` optimizer steps, return its weights.

    Data is synthesized from the same seed, so two calls with equal arguments must agree
    byte for byte when the stack is deterministic.
    """
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)

    rng = np.random.default_rng(seed)
    images = rng.uniform(-1.0, 1.0, size=(steps * BATCH, RES, RES, 3)).astype(
        np.float32
    )
    labels = rng.integers(0, 2, size=(steps * BATCH,)).astype(np.int32)

    model = _build_model()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-2),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    if steps > 0:
        model.fit(images, labels, batch_size=BATCH, epochs=1, shuffle=True, verbose=0)
    return [np.asarray(w) for w in model.get_weights()]


def main() -> int:
    """Run training twice at one seed and report whether the weights match exactly."""
    if "--xla_gpu_deterministic_ops=true" not in os.environ.get("XLA_FLAGS", ""):
        print("FAIL: determinism flags are not set; source scripts/env.sh first")
        return 1
    gpus = tf.config.list_physical_devices("GPU")
    print(f"tf {tf.__version__}  devices: {[g.name for g in gpus] or ['CPU only']}")

    first = train_steps(SEED, STEPS)
    second = train_steps(SEED, STEPS)
    mismatched = [
        i
        for i, (a, b) in enumerate(zip(first, second, strict=True))
        if a.tobytes() != b.tobytes()
    ]
    if mismatched:
        print(
            f"FAIL: {len(mismatched)}/{len(first)} weight tensors differ: {mismatched}"
        )
        return 1
    print(
        f"OK: {len(first)} weight tensors byte-identical after {STEPS} steps at seed {SEED}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
