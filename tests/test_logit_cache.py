"""Task 2.6: one hashed logit cache per teacher (ROADMAP §13.1 rows 8 and 13).

The cache is exercised with a small real Keras model carrying a ``logits`` layer, the contract a
teacher meets (``src/models/teachers.py``); the real ResNet-50 cache gets the same spot check from
``python -m src.logit_cache check`` before any KD student reads it.
"""

from __future__ import annotations

import json
from pathlib import Path

import keras
import numpy as np
import pytest
import tensorflow as tf

from src import logit_cache
from src.data.loader import Records

N = 150
RES = 8


def _model(seed: int = 0) -> keras.Model:
    keras.utils.set_random_seed(seed)
    x = keras.Input((RES, RES, 3))
    h = keras.layers.GlobalAveragePooling2D()(keras.layers.Conv2D(4, 3)(x))
    z = keras.layers.Dense(2, name="logits")(h)
    return keras.Model(x, keras.layers.Softmax(name="probabilities")(z))


def _records() -> Records:
    return Records(
        split="wv_train_quality",
        shard=np.repeat([0, 1, 2], N // 3),
        row=np.tile(np.arange(N // 3), 3),
        labels=(np.arange(N) % 2).astype(np.int32),
        n_dropped=0,
    )


def _images() -> np.ndarray:
    return np.random.default_rng(1).uniform(-1, 1, (N, RES, RES, 3)).astype(np.float32)


def _dataset(batch: int = 32) -> tf.data.Dataset:
    return tf.data.Dataset.from_tensor_slices((_images(), _records().labels)).batch(
        batch
    )


@pytest.fixture
def built(tmp_path: Path) -> tuple[Path, Path, keras.Model]:
    model = _model()
    teacher = tmp_path / "teacher_a_s1_fp32.keras"
    model.save(teacher)
    cache = logit_cache.build(
        model, _dataset(), _records(), teacher, tmp_path / "logits"
    )
    return cache, teacher, model


def test_logit_cache(built: tuple[Path, Path, keras.Model]) -> None:
    """100 random records: cached logits equal a live single-image forward pass."""
    cache, teacher, model = built
    cached = logit_cache.load(cache, teacher, _records())
    index = np.random.default_rng(0).choice(N, 100, replace=False)
    live = logit_cache.logits_model(model).predict(
        _images()[index], batch_size=1, verbose=0
    )
    np.testing.assert_allclose(cached[index], live, atol=1e-5)
    assert logit_cache.spot_check(model, cached, _images(), index) < 1e-5


def test_logit_cache_hash(built: tuple[Path, Path, keras.Model]) -> None:
    """A KD student refuses a cache whose SHA-256 does not match the one recorded at build."""
    cache, teacher, _ = built
    data = dict(np.load(cache))
    data["logits"] = data["logits"] + 1.0
    np.savez(cache, **data)
    with pytest.raises(logit_cache.CacheMismatch, match="SHA-256"):
        logit_cache.load(cache, teacher, _records())


def test_a_cache_of_another_teacher_is_refused(
    built: tuple[Path, Path, keras.Model], tmp_path: Path
) -> None:
    cache, teacher, _ = built
    _model(seed=9).save(teacher)  # same path, different weights
    with pytest.raises(logit_cache.CacheMismatch, match="teacher"):
        logit_cache.load(cache, teacher, _records())


def test_a_cache_for_other_records_is_refused(
    built: tuple[Path, Path, keras.Model],
) -> None:
    cache, teacher, _ = built
    records = _records()
    shuffled = Records(records.split, records.shard, records.row[::-1].copy(),
                       records.labels, 0)  # fmt: skip
    with pytest.raises(logit_cache.CacheMismatch, match="records"):
        logit_cache.load(cache, teacher, shuffled)


def test_the_sidecar_names_both_hashes(built: tuple[Path, Path, keras.Model]) -> None:
    cache, teacher, _ = built
    meta = json.loads(cache.with_suffix(".json").read_text("utf-8"))
    assert meta["cache_sha256"] == logit_cache.sha256(cache)
    assert meta["teacher_sha256"] == logit_cache.sha256(teacher)
    assert meta["n"] == N


def test_a_short_dataset_is_refused(tmp_path: Path) -> None:
    model = _model()
    teacher = tmp_path / "t.keras"
    model.save(teacher)
    with pytest.raises(ValueError, match="records"):
        logit_cache.build(model, _dataset().take(2), _records(), teacher, tmp_path)
