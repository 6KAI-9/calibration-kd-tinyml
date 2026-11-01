"""Is training limited by the input pipeline or the GPU? Measured before committing to a run.

Four rates, in images per second, on real shards with op determinism on, as in training:

* ``shard_read``: parquet load and per-row access, with no decode (the generator's own cost).
* ``input``: the real augmented training pipeline (read, decode, crop, flip, batch), no model.
* ``gpu``: a real train step on one fixed in-memory batch, so the input costs nothing.
* ``end_to_end``: the real pipeline feeding the real student, the only rate training will see.

The input side runs at 96 and at 224, because the proposal it informs caches both. The 224 GPU
rate uses a stock ResNet-50: the project's teacher is task 2.2, so that rate is indicative.
Rates describe this machine on this day, so they print and go to a gitignored file, never into
``results/``.

Usage (inside WSL, from the repo root, after ``source scripts/env.sh``, no fetch running):
    python -m src.throughput [--images 8000] [--end-to-end-images 3200]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import keras
import numpy as np
import tensorflow as tf

from src import train
from src.data import loader
from src.data.augment import AugmentConfig
from src.models.student import RESOLUTION, build_student

REPO = Path(__file__).resolve().parents[1]
TRAIN_SPLIT = "wv_train_quality"
TEACHER_RESOLUTION = 224
CHANNELS = 3
WARMUP_STEPS = 20
GPU_STEPS = 200


@dataclass(frozen=True)
class Timed:
    """Images processed in a timed window."""

    images: int
    seconds: float

    @property
    def per_second(self) -> float:
        return self.images / self.seconds


def is_input_bound(input_per_second: float, gpu_per_second: float) -> bool:
    """True if the input pipeline cannot outrun the GPU, so the GPU would wait for data."""
    return input_per_second <= gpu_per_second


def cache_bytes(n_images: int, resolution: int) -> int:
    """Size of ``n_images`` as a pre-resized uint8 array."""
    return n_images * resolution * resolution * CHANNELS


def fixed_batch(resolution: int, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    """One seeded random batch in the model's input range, held in memory."""
    rng = np.random.default_rng(0)
    shape = (batch_size, resolution, resolution, CHANNELS)
    images = rng.uniform(-1.0, 1.0, shape).astype(np.float32)
    return images, rng.integers(0, 2, batch_size).astype(np.int32)


def _training_dataset(
    manifest: dict[str, Any],
    records: loader.Records,
    data_dir: Path,
    resolution: int,
    batch_size: int,
    seed: int,
) -> tf.data.Dataset:
    shuffle_seed, augment_seed = train.epoch_seeds(seed, 0)
    return loader.make_dataset(
        manifest, records, data_dir, resolution, batch_size, shuffle_seed=shuffle_seed,
        augment_config=AugmentConfig.from_schema(), augment_seed=augment_seed,
    )  # fmt: skip


def input_rate(
    manifest: dict[str, Any],
    records: loader.Records,
    data_dir: Path,
    resolution: int,
    batch_size: int,
    *,
    images: int,
    seed: int,
) -> Timed:
    """The training pipeline with no model; the first batch only starts it and is not counted."""
    dataset = _training_dataset(
        manifest, records, data_dir, resolution, batch_size, seed
    )
    batches = iter(dataset.take(images // batch_size))
    next(batches)
    start = time.perf_counter()
    counted = sum(int(batch.shape[0]) for batch, _ in batches)
    return Timed(counted, time.perf_counter() - start)


def shard_read_rate(
    manifest: dict[str, Any],
    records: loader.Records,
    data_dir: Path,
    *,
    images: int,
    seed: int,
) -> Timed:
    """Read shards in the training order and fetch each row's bytes, with no decode."""
    shuffle_seed, _ = train.epoch_seeds(seed, 0)
    counted = 0
    start = time.perf_counter()
    for indices in loader._order(records, shuffle_seed):
        column = loader._shard_images(
            manifest, data_dir, int(records.shard[indices[0]])
        )
        for i in indices[: images - counted]:
            _ = column[int(records.row[i])]
            counted += 1
        if counted >= images:
            break
    return Timed(counted, time.perf_counter() - start)


def gpu_rate(
    model: keras.Model,
    resolution: int,
    batch_size: int,
    *,
    steps: int = GPU_STEPS,
    warmup: int = WARMUP_STEPS,
) -> Timed:
    """Train steps on one in-memory batch; ``warmup`` steps absorb tracing and are not counted."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(),
    )
    batch = tf.data.Dataset.from_tensors(fixed_batch(resolution, batch_size)).repeat()
    model.fit(batch, steps_per_epoch=warmup, epochs=1, verbose=0)
    start = time.perf_counter()
    model.fit(batch, steps_per_epoch=steps, epochs=1, verbose=0)
    return Timed(steps * batch_size, time.perf_counter() - start)


def end_to_end_rate(
    model: keras.Model,
    manifest: dict[str, Any],
    records: loader.Records,
    data_dir: Path,
    batch_size: int,
    *,
    images: int,
    seed: int,
) -> Timed:
    """The real pipeline feeding a real training step, as ``train.run_training`` does."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(),
    )
    dataset = _training_dataset(
        manifest, records, data_dir, RESOLUTION, batch_size, seed
    )
    model.fit(dataset.take(WARMUP_STEPS), epochs=1, verbose=0)
    steps = images // batch_size
    start = time.perf_counter()
    model.fit(dataset.skip(WARMUP_STEPS).take(steps), epochs=1, verbose=0)
    return Timed(steps * batch_size, time.perf_counter() - start)


def _report(rates: dict[str, Timed], batch_size: int, n_train: int) -> dict[str, Any]:
    per_second = {name: timed.per_second for name, timed in rates.items()}
    return {
        "batch_size": batch_size,
        "n_train": n_train,
        "rates": {name: asdict(timed) for name, timed in rates.items()},
        "per_second": per_second,
        "input_bound_96": is_input_bound(per_second["input_96"], per_second["gpu_96"]),
        "input_bound_224": is_input_bound(
            per_second["input_224"], per_second["gpu_224"]
        ),
        "train_epoch_seconds_96": n_train / per_second["end_to_end_96"],
        "cache_gb_96": cache_bytes(n_train, RESOLUTION) / 1e9,
        "cache_gb_224": cache_bytes(n_train, TEACHER_RESOLUTION) / 1e9,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: measure every rate on the training frame and print the verdict."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", type=int, default=8000)
    parser.add_argument("--end-to-end-images", type=int, default=3200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--data-dir", type=Path, default=loader.DATA_DIR)
    parser.add_argument(
        "--out", type=Path, default=REPO / "artifacts" / "throughput.json"
    )
    args = parser.parse_args(argv)
    keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    manifest = loader.read_manifest()
    records = loader.split_records(manifest, TRAIN_SPLIT)
    batch = train.TrainConfig.from_schema().batch_size
    common = (manifest, records, args.data_dir)
    size = {"images": args.images, "seed": args.seed}
    rates = {
        "shard_read": shard_read_rate(*common, **size),
        "input_96": input_rate(*common, RESOLUTION, batch, **size),
        "input_224": input_rate(*common, TEACHER_RESOLUTION, batch, **size),
        "gpu_96": gpu_rate(build_student("softmax", seed=args.seed), RESOLUTION, batch),
        "gpu_224": gpu_rate(
            keras.applications.ResNet50(
                weights=None, classes=2,
                input_shape=(TEACHER_RESOLUTION, TEACHER_RESOLUTION, CHANNELS),
            ),
            TEACHER_RESOLUTION, batch,
        ),
        "end_to_end_96": end_to_end_rate(
            build_student("softmax", seed=args.seed), *common, batch,
            images=args.end_to_end_images, seed=args.seed,
        ),
    }  # fmt: skip
    report = _report(rates, batch, len(records.labels))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), "utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
