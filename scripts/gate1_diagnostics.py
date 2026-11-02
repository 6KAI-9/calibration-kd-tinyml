"""Post-hoc Gate 1 diagnostics for one baseline (DECISIONS.md, Gate 1 first failure).

Everything written here was chosen after Gate 1 failed. It explains that failure and is never
a gate input: ``src.gate1`` does not read this file and the failure stays on record. Output goes
to ``results/diagnostics/``, outside the ``results/*.json`` glob that builds the paper's tables.

Open Images boxes locate each validation person's size. They are external data used only here;
the validation labels themselves stay those of the locked manifest.

Usage (inside WSL, from the repo root, after ``source scripts/env.sh``):
    python scripts/gate1_diagnostics.py --seed 1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

OI_DIR = Path.home() / "data" / "openimages_val"
COCO_ANNOTATIONS = Path.home() / "data" / "coco2014" / "annotations_trainval2014.zip"
# Person, Man, Woman, Boy, Girl: Open Images' person family.
OI_PERSON = {"/m/01g317", "/m/04yx4", "/m/03bt1vf", "/m/01bl7v", "/m/05r655"}
DISTANCE = ("near", "medium_distance", "far")
PERSON_FLOOR = 0.80  # §15 Gate 1, repeated only to state the recorded failure
AREA_RULES = {"silicon_labs_bbox_2p5": 0.025, "wake_vision_bbox_5": 0.05}
LABEL = "POST-HOC DIAGNOSTIC: not a gate input. Gate 1 stays FAILED on record."


def confusion(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Counts, rates and calibration-in-the-large (mean p minus base rate) at threshold 0.5."""
    called = probs >= 0.5
    positive = labels == 1
    tp, fn = int((called & positive).sum()), int((~called & positive).sum())
    fp, tn = int((called & ~positive).sum()), int((~called & ~positive).sum())
    mean_p, base_rate = float(probs.mean()), float(positive.mean())
    return {
        "n": int(labels.size), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "accuracy": (tp + tn) / labels.size,
        "recall": tp / (tp + fn) if tp + fn else math.nan,
        "specificity": tn / (tn + fp) if tn + fp else math.nan,
        "base_rate": base_rate, "mean_p": mean_p,
        "calibration_in_the_large": mean_p - base_rate,
    }  # fmt: skip


def distance_groups(
    tags: dict[str, np.ndarray], labels: np.ndarray
) -> dict[str, np.ndarray]:
    """Positives split by distance tag; ``untagged`` holds positives carrying none."""
    stacked = np.stack([tags[name] == 1 for name in DISTANCE])
    if (stacked.sum(axis=0) > 1).any():
        raise ValueError("a record has more than one distance tag")
    positive = labels == 1
    if (stacked.any(axis=0) & ~positive).any():
        raise ValueError("a distance tag on a negative")
    groups = {name: stacked[i] for i, name in enumerate(DISTANCE)}
    groups["untagged"] = positive & ~stacked.any(axis=0)
    return groups


def in_definition_mask(tags: dict[str, np.ndarray], labels: np.ndarray) -> np.ndarray:
    """Negatives plus near and medium positives."""
    groups = distance_groups(tags, labels)
    return (labels == 0) | groups["near"] | groups["medium_distance"]


def miss_table(
    probs: np.ndarray, labels: np.ndarray, groups: dict[str, np.ndarray]
) -> dict[str, dict[str, Any]]:
    """Each group's recall and its share of all false negatives."""
    total = int(((probs < 0.5) & (labels == 1)).sum())
    table: dict[str, dict[str, Any]] = {}
    for name, mask in groups.items():
        missed = int((probs[mask] < 0.5).sum())
        table[name] = {
            "n": int(mask.sum()), "misses": missed,
            "recall": 1 - missed / mask.sum() if mask.any() else math.nan,
            "share_of_misses": missed / total if total else math.nan,
        }  # fmt: skip
    return table


def box_buckets(areas: np.ndarray) -> np.ndarray:
    """Area fraction to its bucket; NaN means no box. Each edge belongs to the bucket above,
    except 60%, because the paper's near set is strictly above it."""
    names = np.array(["<0.5%", "0.5-5%", "5-10%", "10-60%", ">60%"], dtype=object)
    index = np.digitize(np.nan_to_num(areas), [0.005, 0.05, 0.10], right=False)
    index = np.where(areas > 0.60, 4, index)
    return np.where(np.isnan(areas), "no_box", names[index])


def area_rule(
    largest: np.ndarray, *, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """``(keep, labels)`` under a drop-the-small-persons rule, as the Silicon Labs builder does:
    over the threshold is person, no person annotation (NaN) is non-person, otherwise dropped."""
    over = largest > threshold
    none = np.isnan(largest)
    return over | none, over.astype(np.int64)


def proportion_se(p: float, n: int) -> float:
    """Binomial standard error of a proportion."""
    return math.sqrt(p * (1 - p) / n)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _largest_oi_person(names: list[str]) -> tuple[np.ndarray, dict[str, set[str]]]:
    """Largest non-depiction person box per file name, and every box label by file name."""
    wanted = set(names)
    image_of: dict[str, str] = {}
    with (OI_DIR / "images.csv").open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            name = row["OriginalURL"].rsplit("/", 1)[-1]
            if name in wanted:
                image_of[row["ImageID"]] = name
    largest: dict[str, float] = {}
    labels_of: dict[str, set[str]] = defaultdict(set)
    with (OI_DIR / "bbox.csv").open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            name = image_of.get(row["ImageID"])
            if name is None:
                continue
            labels_of[name].add(row["LabelName"])
            if row["LabelName"] in OI_PERSON and row["IsDepiction"] != "1":
                area = (float(row["XMax"]) - float(row["XMin"])) * (
                    float(row["YMax"]) - float(row["YMin"])
                )
                largest[name] = max(largest.get(name, 0.0), area)
    areas = np.array([largest.get(n, math.nan) for n in names])
    return areas, labels_of


def _top_labels(
    names: list[str], labels_of: dict[str, set[str]], limit: int = 12
) -> dict[str, Any]:
    """The commonest box labels on these images, named from the Open Images class list."""
    with (OI_DIR / "class-descriptions-boxable.csv").open(encoding="utf-8") as fh:
        readable = {mid: text for mid, text in csv.reader(fh)}
    counts: Counter[str] = Counter()
    with_any = 0
    for name in names:
        found = labels_of.get(name, set())
        with_any += bool(found)
        counts.update(readable.get(mid, mid) for mid in found)
    return {"images_with_any_box": with_any, "top": dict(counts.most_common(limit))}


def _vww_largest_bbox(names: list[str]) -> np.ndarray:
    """Largest non-crowd COCO person bbox as a fraction of the image; NaN if there is none."""
    with (
        zipfile.ZipFile(COCO_ANNOTATIONS) as z,
        z.open("annotations/instances_val2014.json") as fh,
    ):
        coco = json.load(fh)
    person = next(c["id"] for c in coco["categories"] if c["name"] == "person")
    images = {i["id"]: i for i in coco["images"]}
    largest: dict[str, float] = {}
    for ann in coco["annotations"]:
        if ann["category_id"] == person and not ann["iscrowd"]:
            info = images[ann["image_id"]]
            fraction = (
                ann["bbox"][2] * ann["bbox"][3] / (info["height"] * info["width"])
            )
            largest[info["file_name"]] = max(
                largest.get(info["file_name"], 0.0), fraction
            )
    return np.array([largest.get(n, math.nan) for n in names])


def main(argv: list[str] | None = None) -> int:
    """Write this seed's diagnostics file."""
    import keras
    import tensorflow as tf

    from src import evaluate
    from src.data import loader, vww
    from src.metrics.report import score_predictions
    from src.models.student import RESOLUTION

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    artifact = REPO / "artifacts" / f"baseline_s{args.seed}_fp32.keras"
    model = keras.saving.load_model(artifact)

    def predict(images: np.ndarray) -> np.ndarray:
        return model.predict(images, batch_size=64, verbose=0)[:, evaluate.PERSON]

    manifest = loader.read_manifest()

    # The whole training frame, unaugmented, in inference mode.
    records = loader.split_records(manifest, "wv_train_quality")
    dataset = loader.make_dataset(manifest, records, loader.DATA_DIR, RESOLUTION, 64)
    batches = [(predict(x.numpy()), y.numpy()) for x, y in dataset]
    train_p = np.concatenate([b[0] for b in batches])
    train_y = np.concatenate([b[1] for b in batches])
    del batches

    # Wake Vision validation, aligned to its manifest tags.
    records = loader.split_records(manifest, "wv_validation")
    data = evaluate._read_wake_vision("wv_validation", manifest, loader.DATA_DIR)
    order = np.concatenate(loader._order(records, None))
    if not np.array_equal(records.labels[order], data.labels):
        raise RuntimeError("validation tags do not align with the evaluated order")
    val_p, val_y = predict(data.images), data.labels
    del data
    columns = manifest["splits"]["validation"]["columns"]
    names = [columns["filename"][i] for i in order]
    tags = {
        k: np.asarray(v)[order]
        for k, v in columns.items()
        if k not in ("filename", "shard", "row")
    }
    groups = distance_groups(tags, val_y)
    in_definition = in_definition_mask(tags, val_y)
    excluded_from_frame = ~in_definition

    areas, labels_of = _largest_oi_person(names)
    buckets = box_buckets(areas)
    untagged = groups["untagged"]
    untagged_names = [n for n, u in zip(names, untagged, strict=True) if u]
    by_tag_and_box = {
        group: dict(Counter(buckets[mask].tolist())) for group, mask in groups.items()
    }
    by_tag_and_box["negative"] = dict(Counter(buckets[val_y == 0].tolist()))
    positive = val_y == 1
    recall_by_box = {
        name: {
            "n": int((positive & (buckets == name)).sum()),
            "recall": float((val_p[positive & (buckets == name)] >= 0.5).mean()),
            "mean_p": float(val_p[positive & (buckets == name)].mean()),
        }
        for name in ("no_box", "<0.5%", "0.5-5%", "5-10%", "10-60%", ">60%")
    }
    frame_positive = in_definition & positive
    flag_names = sorted(k for k in tags if k not in (*DISTANCE, "person"))

    # VWW test, under its own labels and under the drop-the-small-persons rules.
    test = vww.read_vww_manifest()
    images = evaluate.load_images(test, vww.VAL2014_ZIP, RESOLUTION)
    vww_p = predict(images)
    del images
    vww_largest = _vww_largest_bbox(test.file_names)
    accuracy = confusion(vww_p, test.labels)
    aligned: dict[str, Any] = {}
    for rule, threshold in AREA_RULES.items():
        keep, labels = area_rule(vww_largest, threshold=threshold)
        aligned[rule] = {
            "threshold": threshold, "dropped": int((~keep).sum()),
            **confusion(vww_p[keep], labels[keep]),
        }  # fmt: skip

    git = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    report = {
        "label": LABEL,
        "provenance": {
            "cell": "baseline",
            "seed": args.seed,
            "precision": "fp32",
            "artifact_sha256": _sha256(artifact),
            "git_commit": git,
            "tf_version": tf.__version__,
            "manifest_sha256": evaluate.manifest_sha256(manifest),
            "vww_manifest_sha256": test.manifest_sha256,
            "open_images_sha256": {
                f: _sha256(OI_DIR / f)
                for f in ("bbox.csv", "images.csv", "class-descriptions-boxable.csv")
            },
        },
        "gate1_floor": {
            "outcome": "FAILED",
            "floor": PERSON_FLOOR,
            "accuracy": accuracy["accuracy"],
            "n": accuracy["n"],
            "se": proportion_se(accuracy["accuracy"], accuracy["n"]),
        },
        "training_frame": confusion(train_p, train_y),
        "validation_full": {
            **confusion(val_p, val_y),
            "scores": score_predictions(val_p, val_y),
        },
        "validation_in_definition": {
            **confusion(val_p[in_definition], val_y[in_definition]),
            "scores": score_predictions(val_p[in_definition], val_y[in_definition]),
        },
        "validation_outside_frame_recall": float(
            (val_p[excluded_from_frame] >= 0.5).mean()
        ),
        "misses_by_distance": miss_table(val_p, val_y, groups),
        "box_area_by_distance_tag": by_tag_and_box,
        "recall_by_box_area": recall_by_box,
        "frame_positives_under_5pct_or_no_box": {
            "n": int(frame_positive.sum()),
            "under_5pct": int(
                np.isin(buckets[frame_positive], ["<0.5%", "0.5-5%"]).sum()
            ),
            "no_box": int((buckets[frame_positive] == "no_box").sum()),
        },
        "untagged": {
            "n": int(untagged.sum()),
            "flag_counts": {k: int((tags[k][untagged] == 1).sum()) for k in flag_names},
            "flag_constant_across_validation": sorted(
                k for k in flag_names if np.unique(tags[k]).size == 1
            ),
            "mean_p": float(val_p[untagged].mean()),
            "open_images_boxes": _top_labels(untagged_names, labels_of),
        },
        "vww_full": accuracy,
        "vww_area_rules_post_hoc": aligned,
    }
    out = (
        REPO
        / "results"
        / "diagnostics"
        / f"baseline_s{args.seed}_fp32_gate1_diagnostics.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
