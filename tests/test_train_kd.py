"""KD student training (tasks 2.6/2.7): split from test_train.py so CI runs it in its own process."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src import train
from tests.conftest import release_keras_memory
from tests.test_loader import TRAIN_0, TRAIN_1, _fixture, _manifest
from tests.test_train import TINY, VAL_0, _run


@pytest.fixture(autouse=True)
def _release_after_each_test() -> Iterator[None]:
    yield
    release_keras_memory()


@pytest.fixture
def frame(tmp_path: Path) -> tuple[dict[str, Any], Path]:
    fixture = _fixture(
        tmp_path,
        {
            TRAIN_0: ([0, 40, 80, 120, 160, 200], [0, 1, 0, 1, 0, 1]),
            TRAIN_1: ([20, 60, 100, 140, 180, 220], [1, 0, 1, 0, 1, 0]),
            VAL_0: ([10, 90, 170, 250], [0, 1, 0, 1]),
        },
    )
    return _manifest(fixture), tmp_path


def _kd_setup(frame: tuple[dict[str, Any], Path], root: Path) -> train.KDSetup:
    """A real cache from a toy teacher with a ``logits`` layer, for the fixture's 12 records."""
    import keras
    import tensorflow as tf

    from src import logit_cache
    from src.data import loader

    manifest, _ = frame
    records = loader.split_records(manifest, "wv_train_quality")
    keras.utils.set_random_seed(3)
    x = keras.Input((4, 4, 3))
    z = keras.layers.Dense(2, name="logits")(keras.layers.Flatten()(x))
    teacher_model = keras.Model(x, keras.layers.Softmax()(z))
    teacher = root / "teacher_a_s1_fp32.keras"
    teacher_model.save(teacher)
    images = np.random.default_rng(0).normal(size=(12, 4, 4, 3)).astype(np.float32)
    ds = tf.data.Dataset.from_tensor_slices((images, records.labels)).batch(5)
    cache = logit_cache.build(teacher_model, ds, records, teacher, root / "logits")
    return train.KDSetup(teacher=teacher, cache=cache, temperature=4.0, lambda_kd=0.5)


def _run_kd(
    frame: tuple[dict[str, Any], Path], out: Path, kd: train.KDSetup
) -> dict[str, Any]:
    manifest, data_dir = frame
    return train.run_training(
        TINY, manifest, data_dir, out, seed=1, cell="c1", head="softmax",
        splits=("wv_train_quality", "wv_validation"), kd=kd,
    )  # fmt: skip


def test_kd_training_records_teacher_and_cache_in_provenance(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    from src import logit_cache

    kd = _kd_setup(frame, tmp_path)
    history = _run_kd(frame, tmp_path / "out", kd)
    prov = history["provenance"]["kd"]
    assert prov["teacher_sha256"] == logit_cache.sha256(kd.teacher)
    assert prov["cache_sha256"] == logit_cache.sha256(kd.cache)
    assert (prov["temperature"], prov["lambda_kd"]) == (4.0, 0.5)
    assert prov["target"] == "softmax"
    assert (tmp_path / "out" / "c1_s1_fp32.keras").is_file()
    for epoch in history["epochs"]:
        assert np.isfinite([epoch["loss"], epoch["val_loss"], epoch["accuracy"]]).all()


def test_kd_training_is_byte_deterministic(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    import keras

    kd = _kd_setup(frame, tmp_path)
    _run_kd(frame, tmp_path / "a", kd)
    _run_kd(frame, tmp_path / "b", kd)
    a = keras.saving.load_model(tmp_path / "a" / "c1_s1_fp32.keras").get_weights()
    b = keras.saving.load_model(tmp_path / "b" / "c1_s1_fp32.keras").get_weights()
    assert all(x.tobytes() == y.tobytes() for x, y in zip(a, b, strict=True))


def test_kd_training_refuses_a_tampered_cache(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    from src import logit_cache

    kd = _kd_setup(frame, tmp_path)
    with kd.cache.open("ab") as fh:
        fh.write(b"x")
    with pytest.raises(logit_cache.CacheMismatch):
        _run_kd(frame, tmp_path / "out", kd)


def test_kd_differs_from_plain_training(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    """The teacher term reaches the gradients: same seed, different trained weights."""
    import keras

    _run(frame, tmp_path / "plain")
    _run_kd(frame, tmp_path / "kd", _kd_setup(frame, tmp_path))
    a = keras.saving.load_model(
        tmp_path / "plain" / "baseline_s1_fp32.keras"
    ).get_weights()
    b = keras.saving.load_model(tmp_path / "kd" / "c1_s1_fp32.keras").get_weights()
    assert any(x.tobytes() != y.tobytes() for x, y in zip(a, b, strict=True))


def test_the_cli_reads_tau_and_lambda_from_the_schema_and_finds_the_cache() -> None:
    import yaml

    schema = yaml.safe_load(train.SCHEMA.read_text("utf-8"))
    teacher = Path("artifacts/teacher_a_s1_fp32.keras")
    kd = train.kd_from_cli(teacher, schema)
    assert kd is not None
    assert kd.cache == train.REPO / "artifacts" / "logits" / "teacher_a_s1_fp32.npz"
    assert (kd.temperature, kd.lambda_kd) == (
        float(schema["kd"]["temperature"]),
        float(schema["kd"]["lambda_kd"]),
    )
    assert train.kd_from_cli(None, schema) is None


def test_the_cli_refuses_a_teacher_when_kd_is_disabled() -> None:
    with pytest.raises(ValueError, match="kd.enabled"):
        train.kd_from_cli(Path("t.keras"), {"kd": {"enabled": False}})
