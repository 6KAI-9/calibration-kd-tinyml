"""Build the VWW test manifest: COCO2014 minival + the VWW labelling rule (task 1.8b).

Definition (Chowdhery et al., arXiv:1906.05721; DECISIONS.md 2026-10-29): accuracy is
evaluated on the COCO2014 minival image ids. The labelling rule is the reference
implementation's, ``tensorflow/models``
``research/slim/datasets/download_and_convert_visualwakewords_lib.py`` at ``feec308``: an
image is *person* (1) iff some annotation of the ``person`` category has
``area / (height * width) > 0.005`` — strictly greater, segmentation area, no ``iscrowd``
filter — else 0. Minival ids: ``research/object_detection/data/mscoco_minival_ids.txt``.

Minival images whose Flickr photo id also names an image of the training frame are excluded
and listed (user rule, DECISIONS.md 2026-10-29). No TensorFlow: annotations only; image
bytes are read from ``val2014.zip`` by ``file_name`` at evaluation time.

Usage:
    python scripts/build_vww_manifest.py   # writes manifests/vww_minival_v1.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
COCO = Path.home() / "data" / "coco2014"
OUT = REPO / "manifests" / "vww_minival_v1.json"
SPLITS = REPO / "manifests" / "splits_v1.json"
ANNOTATIONS_MEMBER = "annotations/instances_val2014.json"
AREA_THRESHOLD = 0.005  # small_object_area_threshold, strict ">"
FOREGROUND = "person"
SOURCE = "tensorflow/models@feec308b23edb6a3c5745a2d11890db3601cc0b5"
_FLICKR = re.compile(r"/(\d+)_[0-9a-f]+(?:_[a-z])?\.jpg$")
_FRAME = re.compile(r"^(\d+)_")


def _flickr_id(url: str) -> str:
    match = _FLICKR.search(url)
    if match is None:
        raise ValueError(f"cannot parse a Flickr photo id from {url!r}")
    return match.group(1)


def build_vww_manifest(
    annotations_zip: Path, minival_ids: Path, frame_filenames: list[str]
) -> dict[str, Any]:
    """Labelled minival records, minus training-frame Flickr overlaps."""
    with zipfile.ZipFile(annotations_zip) as z, z.open(ANNOTATIONS_MEMBER) as fh:
        data = json.load(io.TextIOWrapper(fh, encoding="utf-8"))
    person = next(c["id"] for c in data["categories"] if c["name"] == FOREGROUND)
    images = {im["id"]: im for im in data["images"]}
    positive: set[int] = set()
    for ann in data["annotations"]:
        image = images[ann["image_id"]]
        area = image["height"] * image["width"]
        if int(ann["category_id"]) == person and ann["area"] / area > AREA_THRESHOLD:
            positive.add(ann["image_id"])
    wanted = sorted({int(x) for x in minival_ids.read_text(encoding="utf-8").split()})
    missing = [i for i in wanted if i not in images]
    if missing:
        raise ValueError(f"minival ids not in {ANNOTATIONS_MEMBER}: {missing[:10]}")
    frame = {m.group(1) for name in frame_filenames if (m := _FRAME.match(name))}
    kept: list[int] = []
    excluded: list[int] = []
    for i in wanted:
        (excluded if _flickr_id(images[i]["flickr_url"]) in frame else kept).append(i)
    return {
        "version": 1,
        "definition": {
            "test_set": "COCO2014 minival (arXiv:1906.05721)",
            "rule": f"person iff a '{FOREGROUND}' annotation has area/(h*w) > {AREA_THRESHOLD}",
            "source": SOURCE,
        },
        "n_minival": len(wanted),
        "n": len(kept),
        "excluded_frame_overlap": excluded,
        "records": {
            "coco_id": kept,
            "file_name": [images[i]["file_name"] for i in kept],
            "label": [int(i in positive) for i in kept],
        },
    }


def write_manifest(manifest: dict[str, Any], out: Path) -> None:
    """Canonical JSON (sorted keys, no whitespace, trailing newline), so the hash is stable."""
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    out.write_bytes((text + "\n").encode("ascii"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    """CLI: build from the downloaded COCO files and the locked frame manifest."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coco-dir", type=Path, default=COCO)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    annotations = args.coco_dir / "annotations_trainval2014.zip"
    ids = args.coco_dir / "mscoco_minival_ids.txt"
    splits = json.loads(SPLITS.read_bytes())
    manifest = build_vww_manifest(
        annotations, ids, splits["splits"]["train_quality"]["columns"]["filename"]
    )
    manifest["provenance"] = {
        "annotations_sha256": _sha256(annotations),
        "minival_ids_sha256": _sha256(ids),
        "frame_manifest_sha256": _sha256(SPLITS),
    }
    write_manifest(manifest, args.out)
    labels = manifest["records"]["label"]
    print(
        f"wrote {args.out}  n={manifest['n']} of {manifest['n_minival']} minival  "
        f"excluded={len(manifest['excluded_frame_overlap'])}  person={sum(labels)}  "
        f"sha256={_sha256(args.out)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
