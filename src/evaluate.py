"""Evaluate a trained artifact on one split and write its results file (task 1.9).

``vww_test`` is gated at P1. ``wv_validation`` is recorded at P1 and not gated: when the VWW
floor fails, it tells a domain gap (validation healthy, VWW low) from a pipeline bug (both low).
Any other split goes to the loader, so the sealed Wake Vision test splits raise here as they do
everywhere until the P5 commit tagged ``shift-unsealed`` (``src/data/sealing.py``).

``.keras`` is scored in float32, ``.tflite`` through ``src.quant.export.run_int8``. Both see
images from ``loader.preprocess``, the path every other split uses. Results are named
``{artifact stem}_{split}.json`` and validated by ``src.results`` before being written.

Usage (inside WSL, from the repo root, after ``source scripts/env.sh``):
    python -m src.evaluate artifacts/baseline_s1_fp32.keras --cell baseline --seed 1
    python -m src.evaluate artifacts/baseline_s1_int8_cleanrep.tflite --cell baseline --seed 1
    python -m src.evaluate artifacts/baseline_s1_fp32.keras --cell baseline --seed 1 \\
        --split wv_validation
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from src.data import loader, vww
from src.data.sealing import is_sealed
from src.metrics.report import score_predictions
from src.models.io import load_for_inference
from src.models.student import RESOLUTION
from src.quant import export, footprint
from src.results import parse_result, result_to_dict
from src.train import manifest_sha256

REPO = Path(__file__).resolve().parents[1]
VWW_SPLIT = "vww_test"
PERSON = 1  # index of the person class in the softmax output
BASELINE = "none"
PREDICT_BATCH = 64


@dataclass(frozen=True)
class EvalData:
    """Images and labels in matching order, and the hash of the manifest that named them."""

    images: np.ndarray
    labels: np.ndarray
    manifest_sha256: str


def load_images(
    test_set: vww.VwwTestSet, archive: Path, resolution: int
) -> np.ndarray:  # fmt: skip
    """Every test image through the shared preprocessing, in manifest order."""
    images = [
        loader.preprocess(tf.constant(raw), resolution).numpy()
        for raw in vww.iter_image_bytes(archive, test_set.file_names)
    ]
    return np.stack(images)


def _read_vww(manifest: Path, archive: Path) -> EvalData:
    test_set = vww.read_vww_manifest(manifest)
    images = load_images(test_set, archive, RESOLUTION)
    return EvalData(images, test_set.labels, test_set.manifest_sha256)


def _read_wake_vision(
    split: str, manifest: dict[str, Any] | None, data_dir: Path
) -> EvalData:
    """A Wake Vision split; the loader enforces the seal before anything is read."""
    source = loader.read_manifest() if manifest is None else manifest
    records = loader.split_records(source, split, drop_unlabelled=is_sealed(split))
    dataset = loader.make_dataset(source, records, data_dir, RESOLUTION, PREDICT_BATCH)
    batches = [(images.numpy(), labels.numpy()) for images, labels in dataset]
    return EvalData(
        np.concatenate([images for images, _ in batches]),
        np.concatenate([labels for _, labels in batches]),
        manifest_sha256(source),
    )


def _git_sha() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


Scored = tuple[dict[str, Any], np.ndarray]


def _score_keras(artifact: Path, images: np.ndarray, labels: np.ndarray) -> Scored:
    model = load_for_inference(artifact)
    probs = model.predict(images, batch_size=PREDICT_BATCH, verbose=0)
    return score_predictions(probs[:, PERSON], labels), probs[:, PERSON]


def _score_tflite(artifact: Path, images: np.ndarray, labels: np.ndarray) -> Scored:
    flatbuffer = artifact.read_bytes()
    probs = export.run_int8(flatbuffer, images)
    metrics = score_predictions(
        probs[:, PERSON],
        labels,
        size_kb=footprint.size_kb(flatbuffer),
        arena_kb=footprint.arena_bytes(flatbuffer) / 1000,
    )
    return metrics, probs[:, PERSON]


def _tflite_identity(artifact: Path, cell: str, seed: int) -> tuple[str, str]:
    """``(precision, rep)`` from the export sidecar, refusing a mismatched artifact."""
    sidecar = json.loads(artifact.with_suffix(".json").read_text("utf-8"))
    if sidecar["cell"] != cell:
        raise ValueError(f"{artifact}: cell {sidecar['cell']}, expected {cell}")
    if sidecar["seed"] != seed:
        raise ValueError(f"{artifact}: seed {sidecar['seed']}, expected {seed}")
    return str(sidecar["precision"]), str(sidecar["rep"])


def evaluate_artifact(
    artifact: Path,
    *,
    cell: str,
    seed: int,
    split: str = VWW_SPLIT,
    manifest: Path = vww.VWW_MANIFEST,
    archive: Path = vww.VAL2014_ZIP,
    wv_manifest: dict[str, Any] | None = None,
    data_dir: Path = loader.DATA_DIR,
    out_dir: Path = REPO / "results",
) -> Path:
    """Score one artifact on ``split``; write and return its validated results file."""
    if artifact.suffix not in (".keras", ".tflite"):
        raise ValueError(f"unknown artifact suffix {artifact.suffix!r}: {artifact}")
    identity: tuple[str, str | None] = ("fp32", None)
    if artifact.suffix == ".tflite":
        identity = _tflite_identity(artifact, cell, seed)
    data = (
        _read_vww(manifest, archive)
        if split == VWW_SPLIT
        else _read_wake_vision(split, wv_manifest, data_dir)
    )
    score = _score_keras if artifact.suffix == ".keras" else _score_tflite
    metrics, p_person = score(artifact, data.images, data.labels)
    raw = {
        "provenance": {
            "cell": cell, "seed": seed, "precision": identity[0], "rep": identity[1],
            "manifest_sha256": data.manifest_sha256, "git_commit": _git_sha(),
            "tf_version": tf.__version__,
            "timestamp": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "eval": {"split": split, "n": len(data.labels), "baseline": BASELINE},
        "metrics": metrics,
    }  # fmt: skip
    result = parse_result(raw)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{artifact.stem}_{split}.json"
    path.write_text(json.dumps(result_to_dict(result), indent=2), "utf-8")
    np.savez(  # per image, for the demo and AUC; named as src.evaluate_teacher names its own
        artifact.parent / f"{artifact.stem}_{split}_predictions.npz",
        p_person=np.asarray(p_person, np.float32), labels=data.labels,
    )  # fmt: skip
    return path


def main(argv: list[str] | None = None) -> int:
    """CLI: score one artifact on one split."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", default=VWW_SPLIT)
    parser.add_argument("--out", type=Path, default=REPO / "results")
    args = parser.parse_args(argv)
    path = evaluate_artifact(
        args.artifact,
        cell=args.cell,
        seed=args.seed,
        split=args.split,
        out_dir=args.out,
    )
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
