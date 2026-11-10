"""Measure ECE's bootstrap noise on the in-definition frame and fix Gate 2's absolute gap floor.

DECISIONS.md 2026-11-02 requires this before spike 1.6c or any teacher ECE is read, so it uses
only the seed-1 student: images are resampled with replacement and top-label adaptive ECE (the form
Gate 2 selects on) is recomputed each time.

The floor is ``1.96 * sqrt(2) * sd``: the 95% noise of a gap between two independently noisy ECEs.
Two teachers scored on the same images share some of that noise, so this errs conservative.

Usage (inside WSL, from the repo root, after ``source scripts/env.sh``):
    python scripts/ece_noise_floor.py
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.metrics.ece import ADAPTIVE_BINS, ece_adaptive, top_label

Z_95 = 1.959964
RESAMPLES = 2000
SEED = 0


def floor_from_sd(sd: float) -> float:
    """The 95% noise of a difference between two independent estimates, each with this sd."""
    return Z_95 * math.sqrt(2) * sd


def bootstrap_sd(
    probs: np.ndarray, labels: np.ndarray, *, resamples: int, seed: int
) -> float:
    """Standard deviation of top-label adaptive ECE over image resamples."""
    confidence, correct = top_label(probs, labels)
    rng = np.random.default_rng(seed)
    n = labels.size
    values = [
        ece_adaptive(confidence[index], correct[index], ADAPTIVE_BINS)
        for index in (rng.integers(0, n, n) for _ in range(resamples))
    ]
    return float(np.std(values, ddof=1))


def main() -> int:
    """Predict with the seed-1 student on the frame; write the noise and the floor."""
    import keras

    from src.data import frames, loader
    from src.models.student import RESOLUTION

    artifact = REPO / "artifacts" / "baseline_s1_fp32.keras"
    model = keras.saving.load_model(artifact)
    manifest = loader.read_manifest()
    records = frames.in_definition_records(
        manifest, loader.split_records(manifest, frames.VALIDATION_SPLIT)
    )
    stream = loader.make_dataset(manifest, records, loader.DATA_DIR, RESOLUTION, 64)
    pairs = [(model(x, training=False).numpy()[:, 1], y.numpy()) for x, y in stream]
    probs = np.concatenate([p for p, _ in pairs]).astype(np.float64)
    labels = np.concatenate([y for _, y in pairs])
    sd = bootstrap_sd(probs, labels, resamples=RESAMPLES, seed=SEED)
    confidence, correct = top_label(probs, labels)
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    report = {
        "purpose": "Gate 2 absolute ECE-gap floor, fixed before any teacher ECE is read",
        "metric": "top_label_adaptive15",
        "frame": "in-definition validation",
        "model": "baseline_s1_fp32 (student; no teacher was read)",
        "n": int(labels.size),
        "resamples": RESAMPLES,
        "seed": SEED,
        "ece": ece_adaptive(confidence, correct, ADAPTIVE_BINS),
        "bootstrap_sd": sd,
        "floor": floor_from_sd(sd),
        "floor_rule": "1.96 * sqrt(2) * bootstrap_sd",
        "git_commit": git,
    }
    out = REPO / "results" / "diagnostics" / "gate2_ece_noise_floor.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
