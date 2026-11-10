"""Teacher A's accuracy, AUC, confusion matrix and recall by person size, from its predictions.

Reads the per-image predictions ``src.evaluate_teacher`` wrote. Writes
``results/diagnostics/teacher_a_s{seed}_fp32_report.json``, outside the glob behind the paper's tables.

Usage (inside WSL, from the repo root, after ``source scripts/env.sh``):
    python scripts/teacher_report.py [--seed 1]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data import vww
from src.metrics.roc import auc

COCO_ANNOTATIONS = Path.home() / "data" / "coco2014" / "annotations_trainval2014.zip"
SIZE_EDGES = (0.005, 0.025, 0.05, 0.10, 0.25, 1.01)
SIZE_NAMES = ("0.5-2.5%", "2.5-5%", "5-10%", "10-25%", ">25%")


def confusion_matrix(probs: np.ndarray, labels: np.ndarray) -> dict[str, int]:
    """Counts under src.metrics' rule: ``p > 0.5`` predicts person."""
    called, positive = probs > 0.5, labels == 1
    return {
        "tp": int((called & positive).sum()),
        "fn": int((~called & positive).sum()),
        "fp": int((called & ~positive).sum()),
        "tn": int((~called & ~positive).sum()),
    }


def recall_by_size(
    probs: np.ndarray, labels: np.ndarray, area: np.ndarray
) -> dict[str, Any]:
    """Recall per person-area bucket; every positive must land in exactly one bucket."""
    positive = labels == 1
    counts: list[int] = []
    recall: list[float | None] = []
    for low, high in itertools.pairwise(SIZE_EDGES):
        mask = positive & (area > low) & (area <= high)
        counts.append(int(mask.sum()))
        recall.append(float((probs[mask] > 0.5).mean()) if mask.any() else None)
    if sum(counts) != int(positive.sum()):
        raise ValueError("a positive falls outside every size bucket")
    return {"bucket": list(SIZE_NAMES), "n": counts, "recall": recall}


def _summary(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    counts = confusion_matrix(probs, labels)
    return {
        "n": int(labels.size),
        "accuracy": (counts["tp"] + counts["tn"]) / labels.size,
        "auc": auc(probs, labels),
        "confusion": counts,
        "recall": counts["tp"] / (counts["tp"] + counts["fn"]),
        "specificity": counts["tn"] / (counts["tn"] + counts["fp"]),
    }


def _vww_person_area(names: list[str]) -> np.ndarray:
    """Largest person segmentation area per image, as the VWW label reads it."""
    with (
        zipfile.ZipFile(COCO_ANNOTATIONS) as z,
        z.open("annotations/instances_val2014.json") as fh,
    ):
        coco = json.load(fh)
    person = next(c["id"] for c in coco["categories"] if c["name"] == "person")
    images = {i["id"]: i for i in coco["images"]}
    largest: dict[str, float] = {}
    for ann in coco["annotations"]:
        if ann["category_id"] == person:
            info = images[ann["image_id"]]
            share = ann["area"] / (info["height"] * info["width"])
            largest[info["file_name"]] = max(largest.get(info["file_name"], 0.0), share)
    return np.array([largest.get(n, 0.0) for n in names])


def main(argv: list[str] | None = None) -> int:
    """Write this seed's report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    stem = f"teacher_a_s{args.seed}_fp32"
    artifacts = REPO / "artifacts"
    history = json.loads((artifacts / f"{stem}.history.json").read_text("utf-8"))
    selected = history["selected_epoch"]
    report: dict[str, Any] = {
        "provenance": history["provenance"],
        "selected_epoch": selected,
        "selected_frame_accuracy": history["epochs"][selected]["val_accuracy"],
        "epoch_seconds": [e["seconds"] for e in history["epochs"]],
    }
    for split in ("vww_test", "wv_validation"):
        saved = np.load(artifacts / f"{stem}_{split}_predictions.npz")
        report[split] = _summary(saved["p_person"], saved["labels"])
        if split == "vww_test":
            test = vww.read_vww_manifest()
            if not np.array_equal(test.labels, saved["labels"]):
                raise RuntimeError("predictions are not in VWW manifest order")
            report["vww_recall_by_size"] = recall_by_size(
                saved["p_person"], saved["labels"], _vww_person_area(test.file_names)
            )
    out = REPO / "results" / "diagnostics" / f"{stem}_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
