"""Representative datasets for post-training INT8 calibration (ROADMAP §11.1, §11.3).

``cleanrep`` is ``quant.rep_samples`` images drawn without replacement from clean
``validation`` with the fixed ``quant.rep_seed``, so every cell and seed calibrates its INT8
ranges on the same images (DECISIONS.md 2026-10-31). It is never drawn from any other split:
``test`` is sealed and the training split is augmented. Images get the evaluation
preprocessing, with no augmentation. ``shiftrep`` (P4, task 4.3) is not built here yet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.data import loader

REP_SPLIT = "wv_validation"


def select_positions(records: loader.Records, n: int, seed: int) -> np.ndarray:
    """``n`` distinct positions into ``records`` (validation only), drawn with ``seed``."""
    if records.split != REP_SPLIT:
        raise ValueError(
            f"a representative set is drawn from {REP_SPLIT} only, not {records.split!r}"
        )
    available = len(records.labels)
    if n > available:
        raise ValueError(f"asked for {n} rep samples, {records.split} has {available}")
    rng = np.random.default_rng(seed)
    return rng.choice(available, size=n, replace=False).astype(np.int64)


def rep_images(
    manifest: dict[str, Any],
    records: loader.Records,
    positions: np.ndarray,
    data_dir: Path,
    resolution: int,
) -> np.ndarray:
    """Evaluation inputs ``float32 [n, r, r, 3]`` for ``records`` at ``positions``, in order."""
    subset = loader.Records(
        split=records.split,
        shard=records.shard[positions],
        row=records.row[positions],
        labels=records.labels[positions],
        n_dropped=0,
    )
    dataset = loader.make_dataset(manifest, subset, data_dir, resolution, batch_size=64)
    read = np.concatenate([images.numpy() for images, _ in dataset])
    # The loader reads shard by shard; undo that grouping so image i is positions[i].
    read_order = np.concatenate(loader._order(subset, shuffle_seed=None))
    images = np.empty_like(read)
    images[read_order] = read
    return images
