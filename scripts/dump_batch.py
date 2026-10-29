"""Dump one augmented training batch at a fixed seed and assert its pixel range (§6.2, 1.3).

``artifacts/batch_s42.npz`` is the single source of truth for "what the model actually
sees": the real loader, the real augmentation, the student resolution from the config, and
seed 42 for both the read order and the augmentation. It is the first thing to check when
accuracy is unexpectedly low (§15 Gate 1 loop-back). The batch carries its provenance
(split, seed, resolution, manifest SHA-256, git commit).

Usage:
    python scripts/dump_batch.py [--out artifacts/batch_s42.npz] [--batch-size 64]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import loader
from src.data.augment import AugmentConfig

REPO = Path(__file__).resolve().parents[1]
SCHEMA = REPO / "configs" / "experiment_schema.yaml"
SPLIT = loader.TRAIN_SPLIT
SEED = 42


def check_pixel_range(images: np.ndarray) -> None:
    """Raise ``ValueError`` unless every pixel is finite and within ``[-1, 1]`` (§6.2)."""
    finite = np.isfinite(images)
    if not finite.all() or images.min() < -1.0 or images.max() > 1.0:
        raise ValueError(
            f"pixel range violated: min={np.nanmin(images)}, max={np.nanmax(images)}, "
            f"non-finite={int((~finite).sum())} — expected [-1, 1]"
        )


def _git_sha() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    """CLI: load, augment, check the range, write the batch with provenance."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=REPO / "artifacts" / "batch_s42.npz"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--data-dir", type=Path, default=loader.DATA_DIR)
    args = parser.parse_args(argv)
    with SCHEMA.open(encoding="utf-8") as fh:
        resolution = int(yaml.safe_load(fh)["data"]["student_res"])
    dataset = loader.load_split(
        SPLIT, resolution, args.batch_size, shuffle_seed=SEED,
        augment_config=AugmentConfig.from_schema(), augment_seed=SEED,
        data_dir=args.data_dir,
    )  # fmt: skip
    images, labels = (t.numpy() for t in next(iter(dataset)))
    check_pixel_range(images)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out, images=images, labels=labels, seed=SEED, split=SPLIT,
        resolution=resolution, augmented=True,
        manifest_sha256=loader.locked_manifest_sha256(), git_commit=_git_sha(),
    )  # fmt: skip
    print(
        f"wrote {args.out}  shape={images.shape}  range=[{images.min():.4f}, "
        f"{images.max():.4f}]  person={int(labels.sum())}/{labels.size}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
