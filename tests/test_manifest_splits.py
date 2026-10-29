"""Task 0.7 acceptance: the committed manifest covers every split of the acquisition frame.

Expected sizes are transcribed from ROADMAP §6.1 (validation, test) and §5.2 (the
``train_quality`` parts 0–1 frame), never from program output. The provenance block must
list exactly the committed shard list, so the §6.3 hash stays tied to a known acquisition.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "manifests" / "splits_v1.json"
SHARD_LIST = REPO / "manifests" / "hf_shards_v1.tsv"
EXPECTED_N = {
    "validation": 18_582,  # §6.1
    "test": 55_763,  # §6.1
    "train_quality": 104_020,  # §5.2 frame: parts 0–1
}


@cache
def _manifest() -> dict[str, Any]:
    with MANIFEST.open(encoding="utf-8") as fh:
        return json.load(fh)


def test_manifest_holds_exactly_the_frame_splits() -> None:
    assert set(_manifest()["splits"]) == set(EXPECTED_N)


@pytest.mark.parametrize("split", sorted(EXPECTED_N))
def test_split_size_matches_published_count(split: str) -> None:
    assert _manifest()["splits"][split]["n"] == EXPECTED_N[split]


@pytest.mark.parametrize("split", sorted(EXPECTED_N))
def test_every_column_has_one_entry_per_record(split: str) -> None:
    body = _manifest()["splits"][split]
    assert {len(v) for v in body["columns"].values()} == {body["n"]}


def test_provenance_lists_exactly_the_committed_shard_list() -> None:
    listed = set()
    for line in SHARD_LIST.read_text(encoding="utf-8").splitlines():
        if line.strip():
            path, size, sha = line.split("\t")
            listed.add((path, int(size), sha))
    recorded = {
        (s["path"], s["size"], s["sha256"]) for s in _manifest()["source"]["shards"]
    }
    assert recorded == listed


@pytest.mark.parametrize("split", sorted(EXPECTED_N))
def test_provenance_rows_sum_to_split_size(split: str) -> None:
    shards = _manifest()["source"]["shards"]
    assert sum(s["rows"] for s in shards if s["split"] == split) == EXPECTED_N[split]
