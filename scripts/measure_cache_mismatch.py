"""Measure the single-view logit cache mismatch (DECISIONS 2026-11-10, provisional KD settings).

The cache stores each teacher's logits on the un-augmented training image (224 px). A student
trains on augmented views of that image. This script draws a fixed random sample of training
records, runs the teacher on augmented views (the training augmentation, at the teacher's
resolution, stateless seeds) and compares them with the cached logits:

* ``mean_abs_dp`` / ``max_abs_dp``: |p_cached(person) - p_live(person)|
* ``mean_kl_tau``: KL(softmax(z_cached / tau) || softmax(z_live / tau)), tau = the KD temperature
* ``flip_rate``: share of records whose teacher decision changes

Usage (WSL, repo root, GPU free): ``python scripts/measure_cache_mismatch.py
artifacts/teacher_a_s1_fp32.keras [--n 2048]``. Writes
``results/diagnostics/cache_mismatch_{teacher stem}.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return np.asarray(e / e.sum(axis=1, keepdims=True))


def mismatch_stats(
    cached: np.ndarray, live: np.ndarray, temperature: float
) -> dict[str, Any]:
    """Distance between cached and live teacher logits (``[N, 2]`` each)."""
    if cached.shape != live.shape:
        raise ValueError(f"cached {cached.shape} vs live {live.shape}")
    cached, live = cached.astype(np.float64), live.astype(np.float64)
    dp = np.abs(_softmax(cached)[:, 1] - _softmax(live)[:, 1])
    pc, pl = _softmax(cached / temperature), _softmax(live / temperature)
    kl = np.sum(pc * (np.log(pc) - np.log(pl)), axis=1)
    flips = np.argmax(cached, axis=1) != np.argmax(live, axis=1)
    return {
        "n": int(cached.shape[0]),
        "temperature": float(temperature),
        "mean_abs_dp": float(dp.mean()),
        "max_abs_dp": float(dp.max()),
        "mean_kl_tau": float(kl.mean()),
        "flip_rate": float(flips.mean()),
    }


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - needs real shards
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("teacher", type=Path)
    parser.add_argument("--n", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    import yaml

    from src import logit_cache
    from src.data import loader
    from src.data.augment import AugmentConfig
    from src.data.loader import Records
    from src.models import teachers
    from src.models.io import load_for_inference
    from src.train import kd_from_cli

    manifest = loader.read_manifest()
    records = loader.split_records(manifest, logit_cache.SPLIT)
    cache = logit_cache.CACHE_DIR / f"{args.teacher.stem}.npz"
    cached = logit_cache.load(cache, args.teacher, records)
    rng = np.random.default_rng(args.seed)
    index = np.sort(rng.choice(records.labels.size, args.n, replace=False))
    subset = Records(
        records.split,
        records.shard[index],
        records.row[index],
        records.labels[index],
        0,
    )
    ds = loader.make_dataset(
        manifest, subset, loader.DATA_DIR, teachers.RESOLUTION, 64,
        augment_config=AugmentConfig.from_schema(), augment_seed=args.seed,
    )  # fmt: skip
    head = logit_cache.logits_model(load_for_inference(args.teacher))
    live = np.concatenate(
        [np.asarray(head(x, training=False), np.float32) for x, _ in ds]
    )
    with loader.SCHEMA.open("r", encoding="utf-8") as fh:
        kd = kd_from_cli(args.teacher, yaml.safe_load(fh))
    assert kd is not None
    temperature = kd.temperature
    stats = mismatch_stats(cached[index], live, temperature)
    stats.update(
        teacher=args.teacher.name, cache_sha256=logit_cache.sha256(cache),
        sample_seed=args.seed, augmentation="training augmentation at 224 px, stateless "
        "seeds (sample_seed, i); one view per record",
    )  # fmt: skip
    out = REPO / "results" / "diagnostics" / f"cache_mismatch_{args.teacher.stem}.json"
    out.write_text(json.dumps(stats, indent=2) + "\n", "utf-8")
    print(json.dumps(stats, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
