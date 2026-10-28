"""Acceptance tests for scripts/build_manifest.py (ROADMAP §6.0, §6.3, task 0.7).

Runs on small synthetic parquet shards that carry the real Wake Vision column schema, so
the builder's behaviour is checked without the dataset on disk.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from functools import cache
from pathlib import Path
from types import ModuleType

import polars as pl
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_manifest.py"

FLAGS = [
    "age_unknown", "body_part", "bright", "dark", "depiction", "far", "gender_unknown",
    "medium_distance", "middle_age", "near", "non-person_depiction",
    "non-person_non-depiction", "normal_lighting", "older", "person", "person_depiction",
    "predominantly_female", "predominantly_male", "young",
]  # fmt: skip


@cache
def _bm() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_manifest_script", SCRIPT)
    assert spec is not None and spec.loader is not None, f"cannot load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_shard(path: Path, n: int, offset: int) -> None:
    """A parquet shard with the real schema; flag values vary with the row index."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, object] = {
        f: [(offset + i + k) % 2 for i in range(n)] for k, f in enumerate(FLAGS)
    }
    data["filename"] = [f"img_{offset + i:05d}.jpg" for i in range(n)]
    data["image"] = [{"bytes": b"\xff\xd8 fake jpeg", "path": None} for _ in range(n)]
    pl.DataFrame(data).write_parquet(path)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture()
def dataset(tmp_path: Path) -> tuple[Path, Path]:
    """Two validation shards (3 + 2 rows) and one test shard (4 rows), plus a shard list."""
    root = tmp_path / "wv"
    specs = [
        ("data/validation-00000-of-00002.parquet", 3, 0),
        ("data/validation-00001-of-00002.parquet", 2, 3),
        ("data/test-00000-of-00001.parquet", 4, 100),
    ]
    lines = []
    for rel, n, off in specs:
        _write_shard(root / rel, n, off)
        lines.append(f"{rel}\t{(root / rel).stat().st_size}\t{_sha(root / rel)}")
    shard_list = tmp_path / "shards.tsv"
    shard_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root, shard_list


def test_records_cover_every_row_with_shard_and_row_index(
    dataset: tuple[Path, Path],
) -> None:
    root, shard_list = dataset
    bm = _bm()
    manifest = bm.build_manifest(root, bm.load_shard_list(shard_list), ["validation"])
    val = manifest["splits"]["validation"]
    assert val["n"] == 5
    cols = val["columns"]
    assert cols["row"] == [0, 1, 2, 0, 1]
    shard_paths = [manifest["source"]["shards"][i]["path"] for i in cols["shard"]]
    assert shard_paths == [
        "data/validation-00000-of-00002.parquet",
        "data/validation-00000-of-00002.parquet",
        "data/validation-00000-of-00002.parquet",
        "data/validation-00001-of-00002.parquet",
        "data/validation-00001-of-00002.parquet",
    ]
    assert cols["filename"] == [f"img_{i:05d}.jpg" for i in range(5)]


def test_labels_and_every_subgroup_flag_are_carried(dataset: tuple[Path, Path]) -> None:
    root, shard_list = dataset
    bm = _bm()
    cols = bm.build_manifest(root, bm.load_shard_list(shard_list), ["validation"])[
        "splits"
    ]["validation"]["columns"]
    for k, flag in enumerate(FLAGS):
        assert cols[flag] == [(i + k) % 2 for i in range(5)], flag


def test_image_bytes_are_not_in_the_manifest(dataset: tuple[Path, Path]) -> None:
    root, shard_list = dataset
    bm = _bm()
    manifest = bm.build_manifest(root, bm.load_shard_list(shard_list), ["validation"])
    assert "image" not in manifest["splits"]["validation"]["columns"]


def test_only_requested_splits_are_included(dataset: tuple[Path, Path]) -> None:
    root, shard_list = dataset
    bm = _bm()
    manifest = bm.build_manifest(root, bm.load_shard_list(shard_list), ["validation"])
    assert list(manifest["splits"]) == ["validation"]
    assert {s["split"] for s in manifest["source"]["shards"]} == {"validation"}


def test_provenance_records_sha256_and_rows_per_shard(
    dataset: tuple[Path, Path],
) -> None:
    root, shard_list = dataset
    bm = _bm()
    shards = bm.build_manifest(
        root, bm.load_shard_list(shard_list), ["validation", "test"]
    )["source"]["shards"]
    by_path = {s["path"]: s for s in shards}
    for rel, rows in [
        ("data/validation-00000-of-00002.parquet", 3),
        ("data/validation-00001-of-00002.parquet", 2),
        ("data/test-00000-of-00001.parquet", 4),
    ]:
        assert by_path[rel]["sha256"] == _sha(root / rel)
        assert by_path[rel]["rows"] == rows


def test_corrupted_shard_is_rejected(dataset: tuple[Path, Path]) -> None:
    root, shard_list = dataset
    bm = _bm()
    shard = root / "data/validation-00001-of-00002.parquet"
    shard.write_bytes(shard.read_bytes()[:-1] + b"\x00")
    with pytest.raises(ValueError, match="SHA-256"):
        bm.build_manifest(root, bm.load_shard_list(shard_list), ["validation"])


def test_train_large_is_refused(tmp_path: Path) -> None:
    """§5: train_large is banned; the builder must not even accept it in a shard list."""
    bad = tmp_path / "shards.tsv"
    bad.write_text(
        "data/train_large-00000-of-00010.parquet\t10\t" + "0" * 64 + "\n", "utf-8"
    )
    with pytest.raises(ValueError, match="train_large"):
        _bm().load_shard_list(bad)


def test_output_is_byte_identical_across_builds(
    dataset: tuple[Path, Path], tmp_path: Path
) -> None:
    """The §6.3 hash is only meaningful if the same inputs give the same bytes."""
    root, shard_list = dataset
    bm = _bm()
    shards = bm.load_shard_list(shard_list)
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    bm.write_manifest(bm.build_manifest(root, shards, ["validation", "test"]), a)
    bm.write_manifest(bm.build_manifest(root, shards, ["test", "validation"]), b)
    assert a.read_bytes() == b.read_bytes()
    assert json.loads(a.read_text(encoding="utf-8"))["splits"]["test"]["n"] == 4
