"""Task 2.6: one hashed logit cache per teacher (ROADMAP §8.1, §13.1 rows 8 and 13).

The teacher's ``logits`` layer is run once over the training split, unaugmented, in manifest
order, and saved as ``artifacts/logits/{teacher stem}.npz`` (logits, shard, row) beside a JSON
sidecar holding the cache's and the teacher checkpoint's SHA-256. ``load`` refuses a cache whose
bytes, teacher or records differ from what was recorded, so a KD student cannot read a stale one.

**One view per image (DECISIONS.md 2026-11-10, KD entry).** The student trains on random crops
and flips; the cached logits are of the full, unflipped image. Accepted for now and recorded.

Usage (inside WSL, repo root, ``source scripts/env.sh``, ``CKD_TEACHER_NO_DETERMINISM=1``):
    python -m src.logit_cache build artifacts/teacher_a_s1_fp32.keras
    python -m src.logit_cache check artifacts/teacher_a_s1_fp32.keras
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from src.models.io import load_for_inference

REPO = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO / "artifacts" / "logits"
SPOT_CHECK = 100
SPOT_TOLERANCE = 0.05  # mixed-precision ResNet-50: batch-size-dependent fp16 rounding
SPLIT = "wv_train_quality"


class CacheMismatch(ValueError):
    """The cache is not the one recorded for this teacher and these records."""


def sha256(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def logits_model(model: Any) -> Any:
    """``model`` truncated at its ``logits`` layer, outputs as float32."""
    import keras

    z = model.get_layer("logits").output
    return keras.Model(model.inputs, keras.ops.cast(z, "float32"))


def build(model: Any, dataset: Any, records: Any, teacher: Path, out_dir: Path) -> Path:
    """Cache ``model``'s logits over ``dataset`` (batches aligned with ``records``)."""
    head = logits_model(model)
    logits = np.concatenate(
        [np.asarray(head(x, training=False), np.float32) for x, _ in dataset]
    )
    if logits.shape != (records.labels.size, 2):
        raise ValueError(
            f"dataset gave {logits.shape[0]} logits for {records.labels.size} records"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / f"{teacher.stem}.npz"
    np.savez(cache, logits=logits, shard=records.shard, row=records.row)
    meta = {
        "teacher": teacher.name, "teacher_sha256": sha256(teacher),
        "cache_sha256": sha256(cache), "split": records.split, "n": int(logits.shape[0]),
        "view": "full image, unaugmented, single view",
    }  # fmt: skip
    cache.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
    return cache


def load(cache: Path, teacher: Path, records: Any) -> np.ndarray:
    """The cached logits, after checking the cache, its teacher and its records."""
    meta = json.loads(cache.with_suffix(".json").read_text("utf-8"))
    actual = sha256(cache)
    if actual != meta["cache_sha256"]:
        raise CacheMismatch(
            f"{cache}: SHA-256 {actual} != recorded {meta['cache_sha256']}"
        )
    if sha256(teacher) != meta["teacher_sha256"]:
        raise CacheMismatch(f"{cache} was built from another teacher than {teacher}")
    data = np.load(cache)
    if not (
        np.array_equal(data["shard"], records.shard)
        and np.array_equal(data["row"], records.row)
    ):
        raise CacheMismatch(f"{cache} was built for other records than {records.split}")
    return np.asarray(data["logits"], np.float32)


def spot_check(
    model: Any, cached: np.ndarray, images: np.ndarray, index: np.ndarray
) -> float:
    """Largest |cached - live| over ``index``, the live pass one image at a time."""
    head = logits_model(model)
    live = np.concatenate(
        [np.asarray(head(images[i : i + 1], training=False), np.float32) for i in index]
    )
    return float(np.max(np.abs(cached[index] - live)))


def _real_check(
    teacher: Path, cache: Path
) -> float:  # pragma: no cover - needs real shards

    from src.data import loader
    from src.data.loader import Records
    from src.models import teachers

    manifest = loader.read_manifest()
    records = loader.split_records(manifest, SPLIT)
    cached = load(cache, teacher, records)
    index = np.sort(
        np.random.default_rng(0).choice(records.labels.size, SPOT_CHECK, False)
    )
    subset = Records(
        SPLIT, records.shard[index], records.row[index], records.labels[index], 0
    )
    ds = loader.make_dataset(manifest, subset, loader.DATA_DIR, teachers.RESOLUTION, 1)
    images = np.concatenate([x.numpy() for x, _ in ds])
    model = load_for_inference(teacher)
    return spot_check(model, cached[index], images, np.arange(SPOT_CHECK))


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - needs real shards
    """CLI: ``build`` or ``check`` the cache of one teacher checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("build", "check"))
    parser.add_argument("teacher", type=Path)
    # 64 = src.evaluate.PREDICT_BATCH, which fits the 8 GB GPU; 128 ran out of memory (2026-11-10)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)
    cache = CACHE_DIR / f"{args.teacher.stem}.npz"
    if args.action == "check":
        worst = _real_check(args.teacher, cache)
        print(f"spot check, {SPOT_CHECK} records: max |cached - live| = {worst:.6f}")
        return 0 if worst <= SPOT_TOLERANCE else 1

    from src.data import loader
    from src.models import teachers

    manifest = loader.read_manifest()
    records = loader.split_records(manifest, SPLIT)
    ds = loader.make_dataset(
        manifest, records, loader.DATA_DIR, teachers.RESOLUTION, args.batch_size
    )
    model = load_for_inference(args.teacher)
    print(f"cache: {build(model, ds, records, args.teacher, CACHE_DIR)}", flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
