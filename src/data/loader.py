"""Manifest-only `tf.data` loader (ROADMAP §6.2–§6.4, task 1.1).

Everything the loader reads is named by ``manifests/splits_v1.json``: the split's records
(shard index, row, label) and, through its provenance block, each shard's path and size.
No directory is ever listed or globbed. The manifest's SHA-256 is checked against the hash
locked in ``configs/experiment_schema.yaml`` before anything is read.

Labels. Every ``person`` label must be 0 or 1. The release marks an unlabelled record with
-1; the training path rejects it outright. Dropping it is possible only on a sealed split,
at evaluation time, and is logged with a count (user decision 2026-10-29: the one -1 test
record is filtered, test N = 55,762). A sealed split raises from every caller until P5
(``src/data/sealing.py``), by requested name here and by shard path in ``make_dataset``.

Preprocessing (§6.2): decode to RGB, resize to ``resolution x resolution`` (bilinear,
antialiased), map ``[0, 255] -> [-1, 1]``. Augmentation is task 1.2 and lives elsewhere.

Order. Unshuffled, records come in manifest order. With ``shuffle_seed`` the order is a
two-level permutation drawn from that seed — shard order, then rows within each shard — so
each shard is read once per pass and the order is fixed by the seed alone, independent of
``tf.data`` threading (DECISIONS.md 2026-10-29, loader entry).
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import tensorflow as tf
import yaml

from src.data.augment import AugmentConfig, augment
from src.data.image import decode, to_model_input
from src.data.sealing import is_sealed, require_unsealed

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "manifests" / "splits_v1.json"
SCHEMA = REPO / "configs" / "experiment_schema.yaml"
DATA_DIR = Path.home() / "data" / "wake_vision_hf"
SPLITS = {
    "wv_train_quality": "train_quality",
    "wv_validation": "validation",
    "wv_test": "test",
}
TRAIN_SPLIT = "wv_train_quality"  # the only split that is ever augmented
LABELS = (0, 1)
UNLABELLED = -1

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Records:
    """One split's records, in manifest order, after label validation."""

    split: str
    shard: np.ndarray
    row: np.ndarray
    labels: np.ndarray
    n_dropped: int


def locked_manifest_sha256() -> str:
    """The manifest hash locked by task 0.8 in the experiment schema."""
    with SCHEMA.open(encoding="utf-8") as fh:
        return str(yaml.safe_load(fh)["run"]["manifest_sha256"])


def read_manifest(
    path: Path = MANIFEST, expected_sha256: str | None = None
) -> dict[str, Any]:
    """Load the manifest after checking its SHA-256 (default: the locked hash)."""
    raw = path.read_bytes()
    expected = expected_sha256 or locked_manifest_sha256()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected:
        raise ValueError(
            f"{path}: SHA-256 {actual} does not match the locked {expected}"
        )
    manifest: dict[str, Any] = json.loads(raw)
    return manifest


def split_records(
    manifest: dict[str, Any], split: str, *, drop_unlabelled: bool = False
) -> Records:
    """Validated records of config split ``split`` (e.g. ``wv_train_quality``).

    Raises ``RuntimeError`` for a sealed split while the seal is closed, and
    ``ValueError`` for an unknown split or any label outside {0, 1} that is not filtered.
    """
    require_unsealed(split)
    if drop_unlabelled and not is_sealed(split):
        raise ValueError(
            f"drop_unlabelled is for evaluating sealed splits only, not {split!r}: "
            "the training path rejects unlabelled records"
        )
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(SPLITS)}")
    columns = manifest["splits"][SPLITS[split]]["columns"]
    labels = np.asarray(columns["person"], dtype=np.int64)
    keep = np.isin(labels, LABELS)
    unlabelled = labels == UNLABELLED
    bad = ~keep & ~unlabelled if drop_unlabelled else ~keep
    if bad.any():
        values = sorted(set(labels[bad].tolist()))
        raise ValueError(
            f"{split}: {int(bad.sum())} record(s) with person label outside {{0, 1}}: "
            f"{values}"
        )
    n_dropped = int(unlabelled.sum()) if drop_unlabelled else 0
    if n_dropped:
        log.warning(
            "%s: dropped %d unlabelled record(s) at evaluation", split, n_dropped
        )
    return Records(
        split=split,
        shard=np.asarray(columns["shard"], dtype=np.int64)[keep],
        row=np.asarray(columns["row"], dtype=np.int64)[keep],
        labels=labels[keep].astype(np.int32),
        n_dropped=n_dropped,
    )


def preprocess(image_bytes: tf.Tensor, resolution: int) -> tf.Tensor:
    """Encoded image -> ``float32 [resolution, resolution, 3]`` in ``[-1, 1]`` (§6.2)."""
    return to_model_input(decode(image_bytes), resolution)


def _order(records: Records, shuffle_seed: int | None) -> list[np.ndarray]:
    """Record indices grouped by shard, in the order they are read."""
    shards = list(dict.fromkeys(records.shard.tolist()))
    groups = {s: np.flatnonzero(records.shard == s) for s in shards}
    if shuffle_seed is None:
        return [groups[s] for s in shards]
    rng = np.random.default_rng(shuffle_seed)
    return [rng.permutation(groups[shards[i]]) for i in rng.permutation(len(shards))]


def _require_shards_unsealed(manifest: dict[str, Any], records: Records) -> None:
    """Check each shard's own split, whatever ``records`` calls itself."""
    names = {split: config for config, split in SPLITS.items()}
    for shard in set(records.shard.tolist()):
        path = Path(manifest["source"]["shards"][shard]["path"])
        split = path.name.split("-")[0]
        require_unsealed(names.get(split, split))


def _shard_images(manifest: dict[str, Any], data_dir: Path, shard: int) -> pl.Series:
    """The encoded images of manifest shard ``shard``, after checking its size."""
    source = manifest["source"]["shards"][shard]
    path = data_dir / source["path"]
    size = path.stat().st_size
    if size != source["size"]:
        raise ValueError(f"{path}: size {size} != manifest size {source['size']}")
    images = pl.read_parquet(path, columns=["image"])["image"]
    return images.struct.field("bytes")


def make_dataset(
    manifest: dict[str, Any],
    records: Records,
    data_dir: Path,
    resolution: int,
    batch_size: int,
    shuffle_seed: int | None = None,
    augment_config: AugmentConfig | None = None,
    augment_seed: int | None = None,
    teacher_logits: np.ndarray | None = None,
) -> tf.data.Dataset:
    """Batches of ``(images float32 [B, r, r, 3], labels int32 [B])`` for ``records``.

    With ``augment_config`` (training split only), record ``i`` of the pass is augmented
    with the stateless seed ``(augment_seed, i)``; the label never reaches the augmentation.
    With ``teacher_logits`` (``[N, 2]``, row ``i`` for record ``i``), each label becomes the
    packed KD target ``float32 [label, z_T0, z_T1]`` (``src.losses.kd.pack_targets``).
    """
    if augment_config is not None:
        if records.split != TRAIN_SPLIT:
            raise ValueError(
                f"augmentation is for {TRAIN_SPLIT} only, not {records.split}"
            )
        if augment_seed is None:
            raise ValueError("augment_config needs an augment_seed")
    _require_shards_unsealed(manifest, records)
    order = _order(records, shuffle_seed)
    targets: np.ndarray = records.labels
    target_spec = tf.TensorSpec([], tf.int32)
    if teacher_logits is not None:
        from src.losses.kd import pack_targets

        if teacher_logits.shape != (records.labels.size, 2):
            raise ValueError(
                f"teacher logits of shape {teacher_logits.shape} for "
                f"{records.labels.size} records"
            )
        targets = pack_targets(records.labels, teacher_logits)
        target_spec = tf.TensorSpec([3], tf.float32)

    def generate() -> Iterator[tuple[bytes, Any]]:
        for indices in order:
            images = _shard_images(manifest, data_dir, int(records.shard[indices[0]]))
            for i in indices:
                yield images[int(records.row[i])], targets[i]

    dataset = tf.data.Dataset.from_generator(
        generate,
        output_signature=(tf.TensorSpec([], tf.string), target_spec),
    )
    if augment_config is None:
        mapped = dataset.map(
            lambda image, label: (preprocess(image, resolution), label),
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=True,
        )
    else:
        base = tf.constant(augment_seed, tf.int64)
        mapped = dataset.enumerate().map(
            lambda i, pair: (
                augment(pair[0], resolution, tf.stack([base, i]), augment_config),
                pair[1],
            ),
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=True,
        )
    return mapped.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def load_split(
    split: str,
    resolution: int,
    batch_size: int,
    *,
    shuffle_seed: int | None = None,
    drop_unlabelled: bool = False,
    augment_config: AugmentConfig | None = None,
    augment_seed: int | None = None,
    manifest_path: Path = MANIFEST,
    data_dir: Path = DATA_DIR,
) -> tf.data.Dataset:
    """Manifest -> validated records -> batched dataset, for one config split."""
    require_unsealed(split)
    manifest = read_manifest(manifest_path)
    records = split_records(manifest, split, drop_unlabelled=drop_unlabelled)
    return make_dataset(
        manifest, records, data_dir, resolution, batch_size, shuffle_seed,
        augment_config=augment_config, augment_seed=augment_seed,
    )  # fmt: skip
