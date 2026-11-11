"""Build what the demo serves into ``artifacts/demo/``, from trained artifacts and results files.

* ``models/*.tflite`` and ``models.json``: every available model as TFLite (INT8 students as
  exported; FP32 models converted here, the mixed-precision teacher rebuilt in float32 first and
  checked against its Keras self), so the demo needs only the LiteRT runtime.
* ``items.json`` + ``images/``: a stratified sample of VWW test and Wake Vision validation with every
  model's p(person) from the per-image predictions the evaluators wrote. **Deliberately not
  representative** (stratified so the Errors filter is never empty); accuracy comes from results.
* ``parity.npz``: 32 encoded images and their TF-preprocessed inputs at 96 and 224, so the demo's
  PIL preprocessing is tested against the project's own on Windows.
* ``model_table.json`` (also ``results/diagnostics/demo_model_table.json``): accuracy, ECE and NLL
  copied from ``results/*.json``; AUC, reliability bins and VWW recall by person size computed from
  the predictions. Single seed, no spread: every row says so.

``wv_test`` is never read. Run inside WSL from the repo root, ``source scripts/env.sh``, with
``CKD_TEACHER_NO_DETERMINISM=1`` and ``CUDA_VISIBLE_DEVICES=-1``:
    python scripts/build_demo_assets.py
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.metrics.roc import auc

SPLITS = ("vww_test", "wv_validation")
PER_GROUP = 60  # per (label, any model wrong) group, per split
TEACHER_PARITY = (
    0.02  # max |p_keras - p_tflite| on 32 images; float16 vs float32 compute
)
STUDENT = "MobileNetV1 ×0.25 @ 96×96"
MODELS: list[dict[str, Any]] = [
    {"key": "teacher_a", "label": "Teacher A — ResNet-50, CE", "stem": "teacher_a_s1_fp32",
     "artifact": "teacher_a_s1_fp32.keras", "precision": "FP32", "resolution": 224,
     "on_device": False, "arch": "ResNet-50 @ 224×224",
     "role": "accurate reference — not the on-device model"},
    {"key": "teacher_b", "label": "Teacher B — ResNet-50, focal", "stem": "teacher_b_s1_fp32",
     "artifact": "teacher_b_s1_fp32.keras", "precision": "FP32", "resolution": 224,
     "on_device": False, "arch": "ResNet-50 @ 224×224",
     "role": "calibration-aware reference — not the on-device model"},
    {"key": "baseline_fp32", "label": "Baseline student, FP32", "stem": "baseline_s1_fp32",
     "artifact": "baseline_s1_fp32.keras", "precision": "FP32", "resolution": 96,
     "on_device": False, "arch": STUDENT, "role": "student trained on labels only (no KD)"},
    {"key": "baseline_int8", "label": "Baseline student, INT8", "stem": "baseline_s1_int8_cleanrep",
     "artifact": "baseline_s1_int8_cleanrep.tflite", "precision": "INT8", "resolution": 96,
     "on_device": True, "arch": STUDENT, "role": "deployable: labels only (no KD)"},
    {"key": "c1_fp32", "label": "KD student C1, FP32", "stem": "c1_s1_fp32",
     "artifact": "c1_s1_fp32.keras", "precision": "FP32", "resolution": 96,
     "on_device": False, "arch": STUDENT, "role": "distilled from Teacher A"},
    {"key": "c1_int8", "label": "KD student C1, INT8", "stem": "c1_s1_int8_cleanrep",
     "artifact": "c1_s1_int8_cleanrep.tflite", "precision": "INT8", "resolution": 96,
     "on_device": True, "arch": STUDENT, "role": "deployable: distilled from Teacher A"},
    {"key": "c3_fp32", "label": "KD student C3, FP32", "stem": "c3_s1_fp32",
     "artifact": "c3_s1_fp32.keras", "precision": "FP32", "resolution": 96,
     "on_device": False, "arch": STUDENT, "role": "distilled from Teacher B"},
    {"key": "c3_int8", "label": "KD student C3, INT8", "stem": "c3_s1_int8_cleanrep",
     "artifact": "c3_s1_int8_cleanrep.tflite", "precision": "INT8", "resolution": 96,
     "on_device": True, "arch": STUDENT, "role": "deployable: distilled from Teacher B"},
]  # fmt: skip


def available(spec: dict[str, Any], root: Path = REPO) -> bool:
    """The artifact, both results files and both prediction files exist."""
    artifacts, results = root / "artifacts", root / "results"
    needed = [artifacts / spec["artifact"]]
    for split in SPLITS:
        needed += [
            results / f"{spec['stem']}_{split}.json",
            artifacts / f"{spec['stem']}_{split}_predictions.npz",
        ]
    return all(p.is_file() for p in needed)


def reliability(
    p: np.ndarray, y: np.ndarray, n_bins: int = 15
) -> list[dict[str, float]]:
    """Top-label equal-width bins over [0.5, 1]: mean confidence, accuracy, count; empty dropped."""
    predicted = p > 0.5
    confidence = np.where(predicted, p, 1.0 - p)
    correct = predicted == (y == 1)
    index = np.minimum(((confidence - 0.5) / (0.5 / n_bins)).astype(int), n_bins - 1)
    return [
        {"confidence": float(confidence[index == b].mean()),
         "accuracy": float(correct[index == b].mean()), "n": int((index == b).sum())}
        for b in range(n_bins) if (index == b).any()
    ]  # fmt: skip


def sample_indices(
    labels: np.ndarray, preds: dict[str, np.ndarray], per_group: int, seed: int
) -> list[int]:
    """Up to ``per_group`` records from each (label, any model wrong) group, sorted."""
    wrong = np.zeros(labels.size, bool)
    for p in preds.values():
        wrong |= (p > 0.5) != (labels == 1)
    rng = np.random.default_rng(seed)
    picked: list[int] = []
    for label in (0, 1):
        for is_wrong in (False, True):
            group = np.flatnonzero((labels == label) & (wrong == is_wrong))
            take = min(per_group, group.size)
            picked += rng.choice(group, take, replace=False).tolist() if take else []
    return sorted(int(i) for i in picked)


def table_row(
    spec: dict[str, Any],
    results: dict[str, dict[str, Any]],
    preds: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    size_kb: float,
    params: int,
) -> dict[str, Any]:
    """One model's row: metrics copied from results, AUC from the predictions."""
    row: dict[str, Any] = {
        key: spec[key]
        for key in ("key", "label", "role", "arch", "precision", "on_device")
    }
    row.update(size_kb=size_kb, params=params, seeds=1,
               git_commit=results[SPLITS[0]]["provenance"]["git_commit"])  # fmt: skip
    for split in SPLITS:
        metrics, (p, y) = results[split]["metrics"], preds[split]
        row[split] = {
            "n": results[split]["eval"]["n"], "accuracy": metrics["accuracy"],
            "auc": auc(p, y), "nll": metrics["nll"],
            "ece_top_label": metrics["ece"]["top_label_adaptive15"],
            "ece_positive_class": metrics["ece"]["positive_class_adaptive15"],
            "reliability": reliability(p, y),
        }  # fmt: skip
    return row


SPREAD_KEYS = ("accuracy", "nll", "ece_top_label", "ece_positive_class")


def _spread_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    return {
        "accuracy": metrics["accuracy"], "nll": metrics["nll"],
        "ece_top_label": metrics["ece"]["top_label_adaptive15"],
        "ece_positive_class": metrics["ece"]["positive_class_adaptive15"],
    }  # fmt: skip


def seed_spread(stem: str, split: str, results_dir: Path) -> dict[str, Any]:
    """Min and max of each headline metric over every seed of ``stem`` with a result file.

    ``stem`` names seed 1 (``c1_s1_int8_cleanrep``); other seeds differ only in ``_s{n}_``.
    """
    cell, rest = stem.split("_s1_", 1)
    seeds, values = [], []
    for path in sorted(results_dir.glob(f"{cell}_s*_{rest}_{split}.json")):
        seed = path.name[len(cell) + 2 :].split("_", 1)[0]
        if not seed.isdigit():
            continue
        seeds.append(int(seed))
        values.append(_spread_metrics(json.loads(path.read_text("utf-8"))["metrics"]))
    order = sorted(range(len(seeds)), key=seeds.__getitem__)
    out: dict[str, Any] = {"seeds": [seeds[i] for i in order]}
    for key in SPREAD_KEYS:
        column = [v[key] for v in values]
        out[key] = [min(column), max(column)]
    return out


def table_note(seed_counts: list[int]) -> str:
    """The table's honesty line, from how many seeds each row covers."""
    if max(seed_counts) <= 1:
        return "single seed per model, no seed spread"
    return (
        "seed-1 values, with the min to max range over the seeds available "
        f"(up to {max(seed_counts)})"
    )


def _teacher_report() -> Any:
    spec = importlib.util.spec_from_file_location(
        "tr", REPO / "scripts" / "teacher_report.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _float_tflite(spec: dict[str, Any], images224: np.ndarray) -> tuple[bytes, int]:
    """FP32 TFLite of a Keras model; a teacher is rebuilt in float32 and checked first."""
    import keras
    import tensorflow as tf

    from src.models import teachers

    model = keras.saving.load_model(
        REPO / "artifacts" / spec["artifact"], compile=False
    )
    params = int(model.count_params())
    if spec["resolution"] == 224:
        twin = teachers.build_teacher(seed=1, weights=None, mixed_precision=False)
        twin.set_weights(model.get_weights())
        flat = tf.lite.TFLiteConverter.from_keras_model(twin).convert()
        gap = _tflite_gap(flat, model, images224)
        print(
            f"{spec['key']}: max |p_keras - p_tflite| on 32 images = {gap:.5f}",
            flush=True,
        )
        if gap > TEACHER_PARITY:
            raise RuntimeError(
                f"{spec['key']}: float32 rebuild drifts {gap} > {TEACHER_PARITY}"
            )
        return flat, params
    return tf.lite.TFLiteConverter.from_keras_model(model).convert(), params


def _tflite_gap(flat: bytes, model: Any, images: np.ndarray) -> float:
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_content=flat)
    interpreter.allocate_tensors()
    i, o = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    gaps = []
    for image in images:
        interpreter.set_tensor(i["index"], image[None])
        interpreter.invoke()
        live = float(model(image[None], training=False).numpy()[0, 1])
        gaps.append(abs(live - float(interpreter.get_tensor(o["index"])[0, 1])))
    return max(gaps)


def _split_images(split: str, index: list[int]) -> list[bytes]:
    """Encoded bytes of the chosen records, in the evaluators' order for that split."""
    from src.data import loader, vww

    if split == "vww_test":
        names = vww.read_vww_manifest().file_names
        return list(vww.iter_image_bytes(vww.VAL2014_ZIP, [names[i] for i in index]))
    manifest = loader.read_manifest()
    records = loader.split_records(manifest, split)
    out: dict[int, bytes] = {}
    for shard in sorted({int(records.shard[i]) for i in index}):
        images = loader._shard_images(manifest, loader.DATA_DIR, shard)
        for i in index:
            if int(records.shard[i]) == shard:
                out[i] = images[int(records.row[i])]
    return [out[i] for i in index]


def _thumbnail(raw: bytes) -> bytes:
    import tensorflow as tf

    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    scale = 320 / max(int(image.shape[0]), int(image.shape[1]))
    if scale < 1:
        size = [round(int(image.shape[0]) * scale), round(int(image.shape[1]) * scale)]
        image = tf.cast(tf.image.resize(image, size, antialias=True), tf.uint8)
    return bytes(tf.io.encode_jpeg(image, quality=88).numpy())


def main() -> int:  # pragma: no cover - needs real artifacts
    """Build every asset for the models that are available now."""
    out = REPO / "artifacts" / "demo"
    (out / "models").mkdir(parents=True, exist_ok=True)
    specs = [m for m in MODELS if available(m)]
    print("available:", [m["key"] for m in specs], flush=True)
    preds = {
        m["key"]: {s: np.load(REPO / "artifacts" / f"{m['stem']}_{s}_predictions.npz")
                   for s in SPLITS}
        for m in specs
    }  # fmt: skip
    labels = {s: preds[specs[0]["key"]][s]["labels"] for s in SPLITS}
    for m in specs:
        for s in SPLITS:
            if not np.array_equal(preds[m["key"]][s]["labels"], labels[s]):
                raise RuntimeError(
                    f"{m['key']} {s}: predictions in another record order"
                )
    index = {
        s: sample_indices(labels[s], {k: v[s]["p_person"] for k, v in preds.items()},
                          PER_GROUP, seed=0)
        for s in SPLITS
    }  # fmt: skip
    raw = {s: _split_images(s, index[s]) for s in SPLITS}
    parity = np.stack([_model_input(r, 224) for r in raw["vww_test"][:32]])
    np.savez(  # the demo's PIL preprocessing is tested against the project's own on these
        out / "parity.npz", x96=np.stack([_model_input(r, 96) for r in raw["vww_test"][:32]]),
        x224=parity, raw_bytes=np.frombuffer(b"".join(raw["vww_test"][:32]), np.uint8),
        raw_offsets=np.cumsum([0] + [len(r) for r in raw["vww_test"][:32]]),
    )  # fmt: skip
    rows, registry = [], []
    report = _teacher_report()
    area = report._vww_person_area(_vww_names())
    for m in specs:
        path = REPO / "artifacts" / m["artifact"]
        if path.suffix == ".tflite":
            flat, params = path.read_bytes(), _params_from_fp32(m)
        else:
            flat, params = _float_tflite(m, parity)
        (out / "models" / f"{m['key']}.tflite").write_bytes(flat)
        results = {s: json.loads((REPO / "results" / f"{m['stem']}_{s}.json").read_text())
                   for s in SPLITS}  # fmt: skip
        p = {s: (preds[m["key"]][s]["p_person"], labels[s]) for s in SPLITS}
        row = table_row(m, results, p, size_kb=len(flat) / 1000, params=params)
        row["vww_recall_by_size"] = report.recall_by_size(*p["vww_test"], area)
        for split in SPLITS:
            row[split]["spread"] = seed_spread(m["stem"], split, REPO / "results")
        row["seeds"] = len(row[SPLITS[0]]["spread"]["seeds"])
        rows.append(row)
        registry.append({**{k: m[k] for k in ("key", "label", "role", "arch", "precision",
                                              "resolution", "on_device")},
                         "file": f"models/{m['key']}.tflite"})  # fmt: skip
    _write_items(out, index, raw, labels, preds)
    (out / "models.json").write_text(json.dumps(registry, indent=2), "utf-8")
    table = {"note": table_note([r["seeds"] for r in rows]), "models": rows}
    for target in (
        out / "model_table.json",
        REPO / "results" / "diagnostics" / "demo_model_table.json",
    ):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(table, indent=2) + "\n", "utf-8")
    print(f"wrote {out}", flush=True)
    return 0


def _vww_names() -> list[str]:  # pragma: no cover
    from src.data import vww

    return vww.read_vww_manifest().file_names


def _model_input(raw: bytes, resolution: int) -> np.ndarray:  # pragma: no cover
    import tensorflow as tf

    from src.data.loader import preprocess

    return np.asarray(preprocess(tf.constant(raw), resolution))


def _params_from_fp32(spec: dict[str, Any]) -> int:  # pragma: no cover
    import keras

    fp32 = (
        REPO
        / "artifacts"
        / spec["artifact"].replace("_int8_cleanrep.tflite", "_fp32.keras")
    )
    return int(keras.saving.load_model(fp32, compile=False).count_params())


def _write_items(out: Path, index: dict[str, list[int]], raw: dict[str, list[bytes]],
                 labels: dict[str, np.ndarray], preds: dict[str, Any]) -> None:  # pragma: no cover  # fmt: skip
    images = out / "images"
    shutil.rmtree(images, ignore_errors=True)
    items = []
    for split in SPLITS:
        (images / split).mkdir(parents=True)
        for i, data in zip(index[split], raw[split], strict=True):
            name = f"images/{split}/{i}.jpg"
            (out / name).write_bytes(_thumbnail(data))
            items.append({"split": split, "index": i, "file": name,
                          "label": int(labels[split][i]),
                          "p": {k: float(v[split]["p_person"][i]) for k, v in preds.items()}})  # fmt: skip
    (out / "items.json").write_text(json.dumps(items), "utf-8")


if __name__ == "__main__":
    sys.exit(main())
