"""Task 1.1: `src/data/loader.py` — manifest-only `tf.data` loader (ROADMAP §6.2–6.4).

Synthetic shards are built with the real `scripts/build_manifest.py`, so the loader is
exercised against the same manifest format and provenance block as the locked manifest.
Expected values are derived from the definitions (§6.2 `[-1,1]`: v/127.5 − 1), not copied
from program output.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
import subprocess
import sys
import textwrap
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import polars as pl
import pytest
import tensorflow as tf

from src.data import loader, sealing

REPO = Path(__file__).resolve().parents[1]
BUILDER = REPO / "scripts" / "build_manifest.py"


@cache
def _bm() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_manifest_for_loader", BUILDER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _png(value: int, height: int, width: int) -> bytes:
    pixels = tf.fill([height, width, 3], tf.constant(value, tf.uint8))
    return bytes(tf.io.encode_png(pixels).numpy())


def _write_shard(path: Path, values: list[int], labels: list[int], tag: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "filename": [f"{tag}_{i}.png" for i in range(len(values))],
            "person": labels,
            "image": [{"bytes": _png(v, 40, 60), "path": None} for v in values],
        }
    ).write_parquet(path)


def _fixture(
    root: Path, shards: dict[str, tuple[list[int], list[int]]]
) -> tuple[Path, str]:
    """Write ``shards`` (path -> (pixel values, labels)), build and write their manifest."""
    listed = []
    for rel, (values, labels) in shards.items():
        out = root / rel
        _write_shard(out, values, labels, out.stem)
        digest = hashlib.sha256(out.read_bytes()).hexdigest()
        listed.append(_bm().Shard(rel, out.stat().st_size, digest))
    splits = sorted({s.split for s in listed})
    manifest_path = root / "splits.json"
    _bm().write_manifest(_bm().build_manifest(root, listed, splits), manifest_path)
    return manifest_path, hashlib.sha256(manifest_path.read_bytes()).hexdigest()


TRAIN_0 = "data/train_quality_part_0-00000-of-00030.parquet"
TRAIN_1 = "data/train_quality_part_0-00001-of-00030.parquet"
TEST_0 = "data/test-00000-of-00032.parquet"


@pytest.fixture
def clean(tmp_path: Path) -> tuple[Path, str]:
    return _fixture(
        tmp_path,
        {
            TRAIN_0: ([0, 51, 102, 153], [0, 1, 0, 1]),
            TRAIN_1: ([204, 255, 25, 75], [1, 0, 1, 0]),
            TEST_0: ([0, 255, 128], [1, -1, 0]),
        },
    )


def _manifest(fixture: tuple[Path, str]) -> dict[str, Any]:
    path, sha = fixture
    return loader.read_manifest(path, expected_sha256=sha)


@pytest.fixture
def unsealed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The state P5 runs in, for tests of how the loader treats a sealed split once open."""
    monkeypatch.setattr(sealing, "SHIFT_UNSEALED", True)


# --- manifest integrity ---


def test_manifest_hash_mismatch_is_refused(clean: tuple[Path, str]) -> None:
    with pytest.raises(ValueError, match="SHA-256"):
        loader.read_manifest(clean[0], expected_sha256="0" * 64)


def test_default_expected_hash_is_the_locked_one() -> None:
    manifest = loader.read_manifest()
    assert set(manifest["splits"]) == {"validation", "test", "train_quality"}


# --- labels: reject on the training path, filter only at evaluation ---


def test_train_records_carry_manifest_labels(clean: tuple[Path, str]) -> None:
    records = loader.split_records(_manifest(clean), "wv_train_quality")
    assert records.labels.tolist() == [0, 1, 0, 1, 1, 0, 1, 0]
    assert records.n_dropped == 0


@pytest.mark.usefixtures("unsealed")
def test_unlabelled_record_is_rejected_by_default(clean: tuple[Path, str]) -> None:
    with pytest.raises(ValueError, match="label"):
        loader.split_records(_manifest(clean), "wv_test")


def test_unlabelled_training_record_is_rejected(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path, {TRAIN_0: ([0, 1], [1, -1])})
    with pytest.raises(ValueError, match="label"):
        loader.split_records(_manifest(fixture), "wv_train_quality")


@pytest.mark.usefixtures("unsealed")
def test_label_outside_the_binary_set_is_rejected_even_when_filtering(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path, {TEST_0: ([0, 1, 2], [1, 2, -1])})
    with pytest.raises(ValueError, match="label"):
        loader.split_records(_manifest(fixture), "wv_test", drop_unlabelled=True)


@pytest.mark.usefixtures("unsealed")
def test_evaluation_filter_drops_the_sentinel_with_a_logged_count(
    clean: tuple[Path, str], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="src.data.loader"):
        records = loader.split_records(
            _manifest(clean), "wv_test", drop_unlabelled=True
        )
    assert records.labels.tolist() == [1, 0]
    assert records.n_dropped == 1
    assert "dropped 1 unlabelled" in caplog.text


def test_filtering_is_refused_on_a_training_split(clean: tuple[Path, str]) -> None:
    with pytest.raises(ValueError, match="sealed"):
        loader.split_records(_manifest(clean), "wv_train_quality", drop_unlabelled=True)


def test_unknown_split_is_refused(clean: tuple[Path, str]) -> None:
    with pytest.raises(ValueError, match="unknown split"):
        loader.split_records(_manifest(clean), "wv_train_large")


@pytest.mark.usefixtures("unsealed")
def test_real_test_split_evaluates_on_55762_records() -> None:
    """User decision 2026-10-29: the one unlabelled test record is filtered; N = 55,762."""
    records = loader.split_records(
        loader.read_manifest(), "wv_test", drop_unlabelled=True
    )
    assert (records.labels.size, records.n_dropped) == (55_762, 1)


@pytest.mark.parametrize(
    ("split", "n"), [("wv_train_quality", 104_020), ("wv_validation", 18_582)]
)
def test_real_training_splits_load_without_filtering(split: str, n: int) -> None:
    assert loader.split_records(loader.read_manifest(), split).labels.size == n


# --- sealing: the loader refuses shift-test splits from every caller ---


def _run_as(tmp_path: Path, entry: str, split: str) -> subprocess.CompletedProcess[str]:
    script = tmp_path / entry
    script.write_text(
        textwrap.dedent(
            f"""
            from src.data import loader
            loader.split_records({{"splits": {{}}}}, {split!r}, drop_unlabelled=True)
            """
        ),
        encoding="utf-8",
    )
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    return subprocess.run(
        [sys.executable, str(script)], check=False, capture_output=True, text=True,
        cwd=tmp_path, env=env, timeout=300,
    )  # fmt: skip


@pytest.mark.parametrize("entry", ["train.py", "sweep.py", "evaluate.py", "other.py"])
@pytest.mark.parametrize("split", ["wv_test", "wv_test_lighting_dark"])
def test_sealed_split_raises_from_any_caller(
    tmp_path: Path, entry: str, split: str
) -> None:
    result = _run_as(tmp_path, entry, split)
    assert result.returncode != 0
    assert "RuntimeError" in result.stderr and "sealed" in result.stderr


def test_records_relabelled_as_another_split_cannot_read_sealed_pixels(
    clean: tuple[Path, str], tmp_path: Path
) -> None:
    """The shard's own split is checked, so a hand-built ``Records`` is no way around."""
    manifest = _manifest(clean)
    index = [s["path"] for s in manifest["source"]["shards"]].index(TEST_0)
    forged = loader.Records(
        split="wv_validation", shard=np.array([index]), row=np.array([0]),
        labels=np.array([1], dtype=np.int32), n_dropped=0,
    )  # fmt: skip
    with pytest.raises(RuntimeError, match="sealed"):
        loader.make_dataset(manifest, forged, tmp_path, 96, batch_size=1)


# --- preprocessing: §6.2, deterministic ---


@pytest.mark.parametrize("resolution", [96, 224])
@pytest.mark.parametrize("value", [0, 51, 255])
def test_preprocess_resizes_and_maps_to_minus_one_one(
    resolution: int, value: int
) -> None:
    out = loader.preprocess(tf.constant(_png(value, 40, 60)), resolution).numpy()
    assert out.shape == (resolution, resolution, 3)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, value / 127.5 - 1.0, atol=1e-6)


def test_preprocess_is_byte_identical_across_calls() -> None:
    noise = np.random.default_rng(0).integers(0, 256, (70, 50, 3), dtype=np.uint8)
    png = tf.io.encode_png(tf.constant(noise))
    first = loader.preprocess(png, 96).numpy().tobytes()
    assert all(loader.preprocess(png, 96).numpy().tobytes() == first for _ in range(3))


@pytest.mark.parametrize("resolution", [96, 224])
def test_preprocess_never_leaves_minus_one_one(resolution: int) -> None:
    """§6.2 range is a hard bound: antialiased resize rounding must not overshoot it."""
    rng = np.random.default_rng(1)
    for shape in [(480, 640, 3), (333, 517, 3), (97, 95, 3)]:
        pixels = rng.choice(np.array([0, 255], dtype=np.uint8), size=shape)
        out = loader.preprocess(
            tf.io.encode_png(tf.constant(pixels)), resolution
        ).numpy()
        assert out.min() >= -1.0 and out.max() <= 1.0, shape


def test_grayscale_and_alpha_decode_to_three_channels() -> None:
    gray = tf.io.encode_png(tf.fill([8, 8, 1], tf.constant(255, tf.uint8)))
    rgba = tf.io.encode_png(tf.fill([8, 8, 4], tf.constant(0, tf.uint8)))
    assert loader.preprocess(gray, 96).shape == (96, 96, 3)
    assert loader.preprocess(rgba, 96).shape == (96, 96, 3)


# --- the dataset ---


def _batches(
    fixture: tuple[Path, str], seed: int | None
) -> list[tuple[bytes, list[int]]]:
    manifest = _manifest(fixture)
    records = loader.split_records(manifest, "wv_train_quality")
    ds = loader.make_dataset(
        manifest, records, fixture[0].parent, resolution=96, batch_size=3,
        shuffle_seed=seed,
    )  # fmt: skip
    return [(x.numpy().tobytes(), y.numpy().tolist()) for x, y in ds]


def test_unshuffled_dataset_follows_manifest_order(clean: tuple[Path, str]) -> None:
    labels = [y for _, ys in _batches(clean, None) for y in ys]
    assert labels == [0, 1, 0, 1, 1, 0, 1, 0]


def test_dataset_images_match_their_records(clean: tuple[Path, str]) -> None:
    manifest = _manifest(clean)
    records = loader.split_records(manifest, "wv_train_quality")
    ds = loader.make_dataset(manifest, records, clean[0].parent, 96, batch_size=8)
    images, _ = next(iter(ds))
    expected = [v / 127.5 - 1.0 for v in (0, 51, 102, 153, 204, 255, 25, 75)]
    np.testing.assert_allclose(images.numpy()[:, 0, 0, 0], expected, atol=1e-6)


def test_seeded_shuffle_is_byte_identical_across_builds(
    clean: tuple[Path, str],
) -> None:
    assert _batches(clean, 7) == _batches(clean, 7)


def test_shuffle_seed_changes_the_order(clean: tuple[Path, str]) -> None:
    orders = {tuple(y for _, ys in _batches(clean, s) for y in ys) for s in range(6)}
    assert len(orders) > 1


def test_shuffle_keeps_every_record_once(clean: tuple[Path, str]) -> None:
    labels = sorted(y for _, ys in _batches(clean, 3) for y in ys)
    assert labels == sorted([0, 1, 0, 1, 1, 0, 1, 0])


def test_shard_with_wrong_size_on_disk_is_refused(clean: tuple[Path, str]) -> None:
    manifest = _manifest(clean)
    records = loader.split_records(manifest, "wv_train_quality")
    with (clean[0].parent / TRAIN_0).open("ab") as fh:
        fh.write(b"x")
    ds = loader.make_dataset(manifest, records, clean[0].parent, 96, batch_size=8)
    with pytest.raises(Exception, match="size"):
        list(ds)


def test_src_data_never_globs_a_directory() -> None:
    """§6.3: the loader reads only the manifest — no directory globbing in src/data."""
    for module in (REPO / "src" / "data").iterdir():
        if module.suffix == ".py":
            text = module.read_text(encoding="utf-8")
            assert "glob(" not in text and "listdir(" not in text, module.name


# --- teacher logits for KD (task 2.6/2.7) ---


def _kd_pairs(
    fixture: tuple[Path, str], seed: int | None, augment: bool
) -> list[tuple[float, list[float]]]:
    """(pixel value seen, packed target) per record; record i's logits are (v_i, -v_i)."""
    from src.data.augment import AugmentConfig

    manifest = _manifest(fixture)
    records = loader.split_records(manifest, "wv_train_quality")
    values = np.array([0, 51, 102, 153, 204, 255, 25, 75], np.float32)
    logits = np.stack([values, -values], axis=1)
    ds = loader.make_dataset(
        manifest, records, fixture[0].parent, 96, batch_size=3, shuffle_seed=seed,
        augment_config=AugmentConfig.from_schema() if augment else None,
        augment_seed=5 if augment else None, teacher_logits=logits,
    )  # fmt: skip
    return [
        (float((x[48, 48, 0] + 1.0) * 127.5), y.tolist())
        for xs, ys in ds
        for x, y in zip(xs.numpy(), ys.numpy(), strict=True)
    ]


@pytest.mark.parametrize("augment", [False, True])
def test_teacher_logits_travel_with_their_record(
    clean: tuple[Path, str], augment: bool
) -> None:
    pairs = _kd_pairs(clean, seed=3, augment=augment)
    labels = {0: 0, 51: 1, 102: 0, 153: 1, 204: 1, 255: 0, 25: 1, 75: 0}
    assert len(pairs) == 8
    for pixel, (label, z0, z1) in pairs:
        assert pixel == pytest.approx(
            z0, abs=0.01
        )  # constant image: crop keeps the value
        assert z1 == -z0
        assert label == labels[round(z0)]


def test_teacher_logits_must_cover_every_record(clean: tuple[Path, str]) -> None:
    manifest = _manifest(clean)
    records = loader.split_records(manifest, "wv_train_quality")
    with pytest.raises(ValueError, match="teacher logits"):
        loader.make_dataset(
            manifest, records, clean[0].parent, 96, batch_size=3,
            teacher_logits=np.zeros((7, 2), np.float32),
        )  # fmt: skip
