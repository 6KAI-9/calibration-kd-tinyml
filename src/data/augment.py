"""Training augmentation: random resized crop + random horizontal flip, nothing else (§6.2).

The crop keeps a fraction of each axis drawn independently from ``crop_axis_fraction``
(config ``data.crop_axis_fraction``), at a uniformly random position, then resizes to the
model resolution exactly as the unaugmented path does. The default ``[0.9, 1.0]`` matches the
zoom-in envelope of the MLPerf Tiny VWW reference (``zoom_range=0.1``, per-axis
independent), i.e. kept area 0.81–1.0 and aspect 0.9–1.11 (DECISIONS.md, augmentation
entry). One configuration serves the P1 baseline and all four grid cells.

Label-independent by construction: no function here receives the label, so no
class-conditional rule can exist. Randomness is stateless — every draw is a function of the
``seed`` tensor alone — so a batch is fixed by (augment seed, record position) regardless of
``tf.data`` threading.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import tensorflow as tf
import yaml

from src.data.image import decode, to_model_input

SCHEMA = Path(__file__).resolve().parents[2] / "configs" / "experiment_schema.yaml"


@dataclass(frozen=True)
class AugmentConfig:
    """The §6.2 augmentation parameters."""

    horizontal_flip: bool
    crop_axis_fraction: tuple[float, float]

    def __post_init__(self) -> None:
        low, high = self.crop_axis_fraction
        if not 0.0 < low <= high <= 1.0:
            raise ValueError(
                f"crop_axis_fraction must satisfy 0 < low <= high <= 1, got {low}, {high}"
            )

    @classmethod
    def from_schema(cls, path: Path = SCHEMA) -> AugmentConfig:
        """The configured augmentation (``data.horizontal_flip``, ``data.crop_axis_fraction``)."""
        with path.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh)["data"]
        low, high = data["crop_axis_fraction"]
        return cls(bool(data["horizontal_flip"]), (float(low), float(high)))


def random_crop(
    image: tf.Tensor, seed: tf.Tensor, fraction_range: tuple[float, float]
) -> tf.Tensor:
    """A window of ``image`` keeping a per-axis fraction drawn from ``fraction_range``."""
    s_h, s_w, s_top, s_left = tf.unstack(
        tf.random.experimental.stateless_split(seed, 4)
    )
    low, high = fraction_range
    shape = tf.shape(image)
    height, width = shape[0], shape[1]

    def extent(size: tf.Tensor, draw_seed: tf.Tensor) -> tf.Tensor:
        fraction = tf.random.stateless_uniform([], draw_seed, low, high)
        kept = tf.cast(tf.round(fraction * tf.cast(size, tf.float32)), tf.int32)
        return tf.clip_by_value(kept, 1, size)

    crop_h, crop_w = extent(height, s_h), extent(width, s_w)
    top = tf.random.stateless_uniform([], s_top, 0, height - crop_h + 1, dtype=tf.int32)
    left = tf.random.stateless_uniform(
        [], s_left, 0, width - crop_w + 1, dtype=tf.int32
    )
    return image[top : top + crop_h, left : left + crop_w]


def random_flip(image: tf.Tensor, seed: tf.Tensor) -> tf.Tensor:
    """Mirror ``image`` left-to-right with probability one half."""
    flip = tf.random.stateless_uniform([], seed) < 0.5
    return tf.cond(flip, lambda: tf.reverse(image, axis=[1]), lambda: image)


def augment(
    image_bytes: tf.Tensor, resolution: int, seed: tf.Tensor, config: AugmentConfig
) -> tf.Tensor:
    """Encoded image -> augmented ``float32 [r, r, 3]`` in ``[-1, 1]``."""
    crop_seed, flip_seed = tf.unstack(tf.random.experimental.stateless_split(seed, 2))
    cropped = random_crop(decode(image_bytes), crop_seed, config.crop_axis_fraction)
    out = to_model_input(cropped, resolution)
    return random_flip(out, flip_seed) if config.horizontal_flip else out
