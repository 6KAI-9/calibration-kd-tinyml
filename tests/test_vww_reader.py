"""Reading the VWW test set from its manifest and the COCO zip (task 1.9)."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from src.data import vww


def _manifest(tmp_path: Path, **overrides: object) -> Path:
    records = {"coco_id": [1, 2], "file_name": ["a.jpg", "b.jpg"], "label": [1, 0]}
    data = {"n": 2, "records": records} | overrides
    path = tmp_path / "vww.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_reads_labels_names_and_the_file_hash(tmp_path: Path) -> None:
    path = _manifest(tmp_path)
    test_set = vww.read_vww_manifest(path)
    assert test_set.file_names == ["a.jpg", "b.jpg"]
    assert test_set.labels.tolist() == [1, 0]
    assert test_set.manifest_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


def test_rejects_a_count_that_disagrees_with_the_records(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="n=3"):
        vww.read_vww_manifest(_manifest(tmp_path, n=3))


def test_rejects_columns_of_different_lengths(tmp_path: Path) -> None:
    records = {"coco_id": [1, 2], "file_name": ["a.jpg", "b.jpg"], "label": [1]}
    with pytest.raises(ValueError, match="n=2"):
        vww.read_vww_manifest(_manifest(tmp_path, records=records))


def test_rejects_a_label_outside_zero_one(tmp_path: Path) -> None:
    records = {"coco_id": [1, 2], "file_name": ["a.jpg", "b.jpg"], "label": [1, -1]}
    with pytest.raises(ValueError, match="label"):
        vww.read_vww_manifest(_manifest(tmp_path, records=records))


def test_image_bytes_follow_the_requested_order(tmp_path: Path) -> None:
    archive = tmp_path / "val2014.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("val2014/a.jpg", b"AAA")
        z.writestr("val2014/b.jpg", b"BBB")
    assert list(vww.iter_image_bytes(archive, ["b.jpg", "a.jpg"])) == [b"BBB", b"AAA"]


def test_a_missing_image_raises_instead_of_shrinking_the_test_set(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "val2014.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("val2014/a.jpg", b"AAA")
    with pytest.raises(KeyError, match=r"b\.jpg"):
        list(vww.iter_image_bytes(archive, ["a.jpg", "b.jpg"]))
