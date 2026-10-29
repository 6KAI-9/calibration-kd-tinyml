"""Task 1.8b: `scripts/build_vww_manifest.py` — the VWW test set (COCO2014 minival).

The labelling rule is transcribed from `tensorflow/models`
`research/slim/datasets/download_and_convert_visualwakewords_lib.py` (commit `feec308`):
an image is *person* iff some annotation of the person category has
`area / (height * width) > 0.005` — strictly greater, no `iscrowd` filter. Minival ids come
from `research/object_detection/data/mscoco_minival_ids.txt`. Minival images whose Flickr
photo id also names a training-frame image are excluded (DECISIONS.md 2026-10-29).
"""

from __future__ import annotations

import importlib.util
import io
import json
import re
import sys
import zipfile
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build_vww_manifest.py"
COCO = Path.home() / "data" / "coco2014"
PERSON, DOG = 1, 18


@cache
def _vb() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_vww_script", SCRIPT)
    assert spec is not None and spec.loader is not None, f"cannot load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _image(i: int, flickr: int, h: int = 100, w: int = 100) -> dict[str, Any]:
    return {
        "id": i, "file_name": f"COCO_val2014_{i:012d}.jpg", "height": h, "width": w,
        "flickr_url": f"http://farm1.staticflickr.com/1/{flickr}_abcdef0123_z.jpg",
    }  # fmt: skip


def _ann(image_id: int, category: int, area: float) -> dict[str, Any]:
    return {"image_id": image_id, "category_id": category, "area": area, "iscrowd": 0}


def _annotations_zip(
    path: Path, images: list[dict[str, Any]], anns: list[dict[str, Any]]
) -> Path:
    data = {
        "images": images,
        "annotations": anns,
        "categories": [{"id": PERSON, "name": "person"}, {"id": DOG, "name": "dog"}],
    }
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("annotations/instances_val2014.json", json.dumps(data))
    return path


@pytest.fixture
def coco(tmp_path: Path) -> dict[str, Path]:
    images = [_image(i, 9000 + i) for i in range(1, 8)]
    anns = [
        _ann(1, PERSON, 50.0),  # exactly 0.5% of 100x100 -> NOT person (strict >)
        _ann(2, PERSON, 50.01),  # just over -> person
        _ann(3, DOG, 5000.0),  # large non-person -> not person
        _ann(4, PERSON, 10.0), _ann(4, PERSON, 900.0),  # one small, one large -> person
        # image 5: no annotations at all -> not person
        _ann(6, PERSON, 3000.0),  # person, but its Flickr id is in the frame -> excluded
        _ann(7, PERSON, 3000.0),  # person, but not a minival id -> absent
    ]  # fmt: skip
    ann_zip = _annotations_zip(tmp_path / "ann.zip", images, anns)
    ids = tmp_path / "minival.txt"
    ids.write_text("1\n2\n3\n4\n5\n6\n", encoding="utf-8")
    frame = tmp_path / "frame.txt"
    frame.write_text("9006_deadbeef_o.jpg\n12345_cafe_o.jpg\n", encoding="utf-8")
    return {"annotations": ann_zip, "minival": ids, "frame_files": frame}


def _build(coco: dict[str, Path]) -> dict[str, Any]:
    frame = coco["frame_files"].read_text(encoding="utf-8").split()
    return _vb().build_vww_manifest(coco["annotations"], coco["minival"], frame)


def test_labels_follow_the_strict_half_percent_rule(coco: dict[str, Path]) -> None:
    labels = dict(
        zip(*(_build(coco)["records"][k] for k in ("coco_id", "label")), strict=True)
    )
    assert labels == {1: 0, 2: 1, 3: 0, 4: 1, 5: 0}


def test_only_minival_ids_are_kept(coco: dict[str, Path]) -> None:
    assert 7 not in _build(coco)["records"]["coco_id"]


def test_flickr_overlap_with_the_frame_is_excluded_and_listed(
    coco: dict[str, Path],
) -> None:
    out = _build(coco)
    assert 6 not in out["records"]["coco_id"]
    assert out["excluded_frame_overlap"] == [6]
    assert out["n"] == 5 and out["n_minival"] == 6


def test_records_carry_the_image_file_name(coco: dict[str, Path]) -> None:
    names = _build(coco)["records"]["file_name"]
    assert names[0] == "COCO_val2014_000000000001.jpg"


def test_output_is_deterministic(coco: dict[str, Path], tmp_path: Path) -> None:
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    _vb().write_manifest(_build(coco), a)
    _vb().write_manifest(_build(coco), b)
    assert a.read_bytes() == b.read_bytes()


def test_minival_id_missing_from_val2014_is_refused(coco: dict[str, Path]) -> None:
    coco["minival"].write_text("1\n99\n", encoding="utf-8")
    with pytest.raises(ValueError, match="99"):
        _build(coco)


def test_unparseable_flickr_url_is_refused(tmp_path: Path) -> None:
    image = _image(1, 1) | {"flickr_url": "http://example.com/nothing.png"}
    ann_zip = _annotations_zip(tmp_path / "a.zip", [image], [])
    ids = tmp_path / "ids.txt"
    ids.write_text("1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Flickr"):
        _vb().build_vww_manifest(ann_zip, ids, [])


# --- the real minival (needs ~/data/coco2014 annotations; skipped if absent) ---

needs_coco = pytest.mark.skipif(
    not (COCO / "annotations_trainval2014.zip").is_file(),
    reason="COCO annotations absent",
)


@cache
def _real() -> dict[str, Any]:
    splits = json.loads((REPO / "manifests" / "splits_v1.json").read_bytes())
    frame = splits["splits"]["train_quality"]["columns"]["filename"]
    return _vb().build_vww_manifest(
        COCO / "annotations_trainval2014.zip", COCO / "mscoco_minival_ids.txt", frame
    )


@needs_coco
def test_real_minival_accounts_for_every_id() -> None:
    ids = (COCO / "mscoco_minival_ids.txt").read_text(encoding="utf-8").split()
    out = _real()
    assert out["n_minival"] == len(set(ids))
    assert out["n"] + len(out["excluded_frame_overlap"]) == out["n_minival"]


@needs_coco
def test_real_exclusions_are_exactly_the_frame_overlap() -> None:
    """Re-derive the overlap independently from the raw annotations and the frame."""
    archive = COCO / "annotations_trainval2014.zip"
    with (
        zipfile.ZipFile(archive) as z,
        z.open("annotations/instances_val2014.json") as fh,
    ):
        images = {
            im["id"]: im for im in json.load(io.TextIOWrapper(fh, "utf-8"))["images"]
        }
    splits = json.loads((REPO / "manifests" / "splits_v1.json").read_bytes())
    frame_ids = {
        n.split("_")[0]
        for n in splits["splits"]["train_quality"]["columns"]["filename"]
    }
    minival = {int(x) for x in (COCO / "mscoco_minival_ids.txt").read_text().split()}
    photo = re.compile(r"/(\d+)_[0-9a-f]+(?:_[a-z])?\.jpg$")
    expected = sorted(
        i
        for i in minival
        if photo.search(images[i]["flickr_url"]).group(1) in frame_ids
    )
    assert _real()["excluded_frame_overlap"] == expected
