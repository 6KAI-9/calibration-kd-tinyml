"""Image ops shared by the loader and the augmentation (ROADMAP §6.2).

Kept apart so ``augment.py`` can crop the decoded full-resolution image before the same
resize-and-normalize step the unaugmented path uses, without an import cycle with
``loader.py``. Choices recorded in DECISIONS.md (2026-10-29, loader entry).
"""

from __future__ import annotations

import tensorflow as tf


def decode(image_bytes: tf.Tensor) -> tf.Tensor:
    """Encoded PNG/JPEG -> ``uint8 [H, W, 3]`` RGB (grayscale expanded, alpha dropped)."""
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    return image


def to_model_input(image: tf.Tensor, resolution: int) -> tf.Tensor:
    """``[H, W, 3]`` pixels in ``[0, 255]`` -> ``float32 [r, r, 3]`` in ``[-1, 1]``."""
    resized = tf.image.resize(
        image, [resolution, resolution], method="bilinear", antialias=True
    )
    # The antialias filter's weights are non-negative and sum to 1, so the exact result is
    # within [0, 255]; float32 rounding can land ~1e-7 outside, which the clip removes.
    return tf.clip_by_value(resized / 127.5 - 1.0, -1.0, 1.0)
