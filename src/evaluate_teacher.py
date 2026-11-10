"""Score a trained teacher on one split, streaming, and write its results file.

``src.evaluate`` stacks every image in memory, which at 224 px would need about 11 GB for Wake Vision
validation against WSL's 8 GB cap, so teachers stream batches instead. The results file has the same
validated schema; the per-image predictions go beside the artifact for the report and the demo.
Sealed splits raise through the loader, as everywhere else.

Usage (inside WSL, from the repo root; ``make eval-teacher`` runs both splits and the report):
    CKD_TEACHER_NO_DETERMINISM=1 python -m src.evaluate_teacher \\
        artifacts/teacher_a_s1_fp32.keras --cell teacher_a --seed 1 [--split wv_validation]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from src.data import loader, vww
from src.data.sealing import is_sealed
from src.evaluate import BASELINE, PERSON, PREDICT_BATCH, VWW_SPLIT, _git_sha
from src.metrics.report import score_predictions
from src.models import teachers  # noqa: F401  (registers the teacher's input layer)
from src.models.io import load_for_inference
from src.models.teachers import RESOLUTION
from src.results import parse_result, result_to_dict
from src.train import manifest_sha256

REPO = Path(__file__).resolve().parents[1]


def _vww_stream(manifest: Path, archive: Path) -> tuple[tf.data.Dataset, str]:
    test_set = vww.read_vww_manifest(manifest)
    images = tf.data.Dataset.from_generator(
        lambda: vww.iter_image_bytes(archive, test_set.file_names),
        output_signature=tf.TensorSpec([], tf.string),
    ).map(
        lambda raw: loader.preprocess(raw, RESOLUTION),
        tf.data.AUTOTUNE,
        deterministic=True,
    )
    labels = tf.data.Dataset.from_tensor_slices(test_set.labels.astype(np.int32))
    stream = tf.data.Dataset.zip((images, labels)).batch(PREDICT_BATCH)
    return stream.prefetch(tf.data.AUTOTUNE), test_set.manifest_sha256


def _wake_vision_stream(
    split: str, manifest: dict[str, Any] | None, data_dir: Path
) -> tuple[tf.data.Dataset, str]:
    source = loader.read_manifest() if manifest is None else manifest
    records = loader.split_records(source, split, drop_unlabelled=is_sealed(split))
    stream = loader.make_dataset(source, records, data_dir, RESOLUTION, PREDICT_BATCH)
    return stream, manifest_sha256(source)


def evaluate(
    artifact: Path,
    *,
    cell: str,
    seed: int,
    split: str = VWW_SPLIT,
    vww_manifest: Path = vww.VWW_MANIFEST,
    archive: Path = vww.VAL2014_ZIP,
    wv_manifest: dict[str, Any] | None = None,
    data_dir: Path = loader.DATA_DIR,
    out_dir: Path = REPO / "results",
    predictions_dir: Path | None = None,
) -> Path:
    """Score ``artifact`` on ``split``; write and return its validated results file."""
    if not artifact.stem.startswith(f"{cell}_s{seed}_"):
        raise ValueError(f"{artifact.name} is not {cell} seed {seed}")
    stream, manifest_hash = (
        _vww_stream(vww_manifest, archive)
        if split == VWW_SPLIT
        else _wake_vision_stream(split, wv_manifest, data_dir)
    )
    model = load_for_inference(artifact)
    probabilities, labels = [], []
    for images, batch_labels in stream:
        probabilities.append(np.asarray(model(images, training=False))[:, PERSON])
        labels.append(batch_labels.numpy())
    p_person, y = np.concatenate(probabilities), np.concatenate(labels)
    raw = {
        "provenance": {
            "cell": cell, "seed": seed, "precision": "fp32", "rep": None,
            "manifest_sha256": manifest_hash, "git_commit": _git_sha(),
            "tf_version": tf.__version__,
            "timestamp": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "eval": {"split": split, "n": len(y), "baseline": BASELINE},
        "metrics": score_predictions(p_person, y),
    }  # fmt: skip
    result = parse_result(raw)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{artifact.stem}_{split}.json"
    path.write_text(json.dumps(result_to_dict(result), indent=2), "utf-8")
    predictions = (
        predictions_dir or artifact.parent
    ) / f"{artifact.stem}_{split}_predictions.npz"
    np.savez(predictions, p_person=p_person, labels=y)
    return path


def main(argv: list[str] | None = None) -> int:
    """CLI: score one artifact on one split."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", default=VWW_SPLIT)
    args = parser.parse_args(argv)
    path = evaluate(args.artifact, cell=args.cell, seed=args.seed, split=args.split)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
