"""TFLite post-training INT8 export (ROADMAP §11.1), int8 input and output.

Converter settings are Gate 0's (``scripts/test_tflite_ops.py``): ``Optimize.DEFAULT``,
``TFLITE_BUILTINS_INT8`` only, int8 in/out, calibrated on a representative set
(``src/quant/rep_dataset.py``). Artifacts follow §8.1 — ``{cell}_s{seed}_{precision}_{rep}``
— and each ``.tflite`` gets a ``.json`` sidecar with the rep positions, manifest SHA, git
commit SHA and TF version. ``precision`` is ``int8`` for a softmax head and
``full_int8`` / ``boundary_int8`` for the two evidential variants (§11.2).

Usage (inside WSL, from the repo root, after ``source scripts/env.sh``):
    python -m src.quant.export artifacts/baseline_s1_fp32.keras --cell baseline --seed 1
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
import yaml

from src.data import loader
from src.models.io import load_for_inference
from src.quant import rep_dataset

REPO = Path(__file__).resolve().parents[2]
PRECISIONS = ("int8", "full_int8", "boundary_int8")
REPS = ("cleanrep", "shiftrep")


def convert_int8(model: keras.Model, rep_images: np.ndarray) -> bytes:
    """Full-integer INT8 flatbuffer of ``model``, ranges calibrated on ``rep_images``."""

    def representative() -> Iterator[list[np.ndarray]]:
        for image in rep_images:
            yield [image[np.newaxis].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return bytes(converter.convert())


def run_int8(tflite_model: bytes, images: np.ndarray) -> np.ndarray:
    """Float32 outputs of the INT8 model: quantize each input, invoke, dequantize."""
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    in_scale, in_zero = inp["quantization"]
    out_scale, out_zero = out["quantization"]
    info = np.iinfo(np.int8)
    outputs = []
    for image in images:
        q = np.round(image / in_scale + in_zero).clip(info.min, info.max)
        interpreter.set_tensor(inp["index"], q[np.newaxis].astype(np.int8))
        interpreter.invoke()
        raw = interpreter.get_tensor(out["index"])[0].astype(np.float32)
        outputs.append((raw - np.float32(out_zero)) * np.float32(out_scale))
    return np.stack(outputs).astype(np.float32)


def artifact_stem(cell: str, seed: int, precision: str, rep: str) -> str:
    """§8.1 name ``{cell}_s{seed}_{precision}_{rep}``."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    if rep not in REPS:
        raise ValueError(f"rep must be one of {REPS}, got {rep!r}")
    return f"{cell}_s{seed}_{precision}_{rep}"


def _git_sha() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def write_artifact(
    tflite_model: bytes,
    out_dir: Path,
    *,
    cell: str,
    seed: int,
    precision: str,
    rep: str,
    rep_positions: np.ndarray,
    manifest_sha256: str,
) -> Path:
    """Write ``<stem>.tflite`` and its ``<stem>.json`` provenance; return the flatbuffer path."""
    stem = artifact_stem(cell, seed, precision, rep)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}.tflite"
    path.write_bytes(tflite_model)
    provenance = {
        "cell": cell, "seed": seed, "precision": precision, "rep": rep,
        "rep_positions": [int(p) for p in rep_positions],
        "manifest_sha256": manifest_sha256, "git_commit": _git_sha(),
        "tf_version": tf.__version__, "size_bytes": len(tflite_model),
    }  # fmt: skip
    path.with_suffix(".json").write_text(json.dumps(provenance, indent=2), "utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    """CLI: export a trained checkpoint to INT8 against the schema's clean rep set."""
    with loader.SCHEMA.open(encoding="utf-8") as fh:
        schema = yaml.safe_load(fh)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--precision", default="int8", choices=PRECISIONS)
    parser.add_argument("--out", type=Path, default=REPO / "artifacts")
    parser.add_argument("--data-dir", type=Path, default=loader.DATA_DIR)
    args = parser.parse_args(argv)
    if schema["quant"]["rep_dataset"] != "clean":
        raise ValueError("only the clean rep set exists before P4 (task 4.3)")
    manifest = loader.read_manifest()
    records = loader.split_records(manifest, rep_dataset.REP_SPLIT)
    positions = rep_dataset.select_positions(
        records, int(schema["quant"]["rep_samples"]), int(schema["quant"]["rep_seed"])
    )
    images = rep_dataset.rep_images(
        manifest, records, positions, args.data_dir, int(schema["data"]["student_res"])
    )
    model = load_for_inference(args.checkpoint)
    path = write_artifact(
        convert_int8(model, images), args.out, cell=args.cell, seed=args.seed,
        precision=args.precision, rep="cleanrep", rep_positions=positions,
        manifest_sha256=loader.locked_manifest_sha256(),
    )  # fmt: skip
    print(f"wrote {path} ({path.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
