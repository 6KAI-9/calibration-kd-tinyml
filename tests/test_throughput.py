"""Input-pipeline vs GPU throughput, measured before the 50-epoch baseline.

The timings themselves depend on the machine, so these tests pin what can be wrong without
any timing being wrong: which images are counted, that the real training pipeline is what
runs, and how the verdict reads the rates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import keras
import numpy as np
import pytest
import tensorflow as tf

from src import throughput
from src.data import loader
from tests.test_loader import TRAIN_0, TRAIN_1, _fixture, _manifest

BATCH = 4


@pytest.fixture
def frame(tmp_path: Path) -> tuple[dict[str, Any], Path]:
    fixture = _fixture(
        tmp_path,
        {
            TRAIN_0: (list(range(0, 240, 20)), [0, 1] * 6),
            TRAIN_1: (list(range(10, 250, 20)), [1, 0] * 6),
        },
    )
    return _manifest(fixture), tmp_path


def test_input_rate_counts_only_images_after_the_warmup_batch(
    frame: tuple[dict[str, Any], Path],
) -> None:
    manifest, data_dir = frame
    records = loader.split_records(manifest, "wv_train_quality")
    timed = throughput.input_rate(
        manifest, records, data_dir, 96, BATCH, images=20, seed=1
    )
    assert (
        timed.images == 16
    )  # 20 images is 5 batches; the first only starts the pipeline
    assert timed.seconds > 0
    assert timed.per_second == pytest.approx(16 / timed.seconds)


def test_input_rate_stops_at_the_end_of_a_short_split(
    frame: tuple[dict[str, Any], Path],
) -> None:
    manifest, data_dir = frame
    records = loader.split_records(manifest, "wv_train_quality")
    timed = throughput.input_rate(
        manifest, records, data_dir, 96, BATCH, images=10_000, seed=1
    )
    assert timed.images == 24 - BATCH


def test_input_rate_runs_the_augmented_training_pipeline(
    frame: tuple[dict[str, Any], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Decode without augmentation would flatter the rate that decides the cache question."""
    manifest, data_dir = frame
    records = loader.split_records(manifest, "wv_train_quality")
    seen: dict[str, Any] = {}
    real = loader.make_dataset

    def spy(*args: Any, **kwargs: Any) -> tf.data.Dataset:
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(loader, "make_dataset", spy)
    throughput.input_rate(manifest, records, data_dir, 96, BATCH, images=8, seed=1)
    assert seen["augment_config"] is not None
    assert seen["augment_seed"] is not None and seen["shuffle_seed"] is not None


def test_shard_read_rate_covers_decode_free_access(
    frame: tuple[dict[str, Any], Path],
) -> None:
    manifest, data_dir = frame
    records = loader.split_records(manifest, "wv_train_quality")
    timed = throughput.shard_read_rate(manifest, records, data_dir, images=18, seed=1)
    assert timed.images == 18


def test_gpu_rate_excludes_warmup_steps() -> None:
    inputs = keras.Input((8, 8, 3))
    outputs = keras.layers.Dense(2, activation="softmax")(
        keras.layers.GlobalAveragePooling2D()(inputs)
    )
    timed = throughput.gpu_rate(
        keras.Model(inputs, outputs), resolution=8, batch_size=BATCH, steps=6, warmup=2
    )
    assert timed.images == 6 * BATCH


@pytest.mark.parametrize(
    ("input_rate", "gpu_rate", "bound"),
    [(100.0, 1000.0, True), (1000.0, 100.0, False), (500.0, 500.0, True)],
)
def test_the_pipeline_is_input_bound_when_it_cannot_outrun_the_gpu(
    input_rate: float, gpu_rate: float, bound: bool
) -> None:
    assert throughput.is_input_bound(input_rate, gpu_rate) is bound


def test_cache_size_is_the_uint8_array_bytes() -> None:
    assert throughput.cache_bytes(1000, 96) == 1000 * 96 * 96 * 3


def test_fixed_batch_is_random_not_constant() -> None:
    """A constant input could let a kernel take a shortcut the real data never would."""
    images, labels = throughput.fixed_batch(8, 4)
    assert images.shape == (4, 8, 8, 3) and labels.shape == (4,)
    assert float(np.std(images)) > 0
