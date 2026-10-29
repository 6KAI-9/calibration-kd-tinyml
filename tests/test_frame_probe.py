"""Frame probe (user decision 2026-10-29, item 4): do distant parts match parts 0–1?

One shard each from `train_quality` parts 10 and 20, check-only. The 0.7b statistic is
reused unchanged — chi-square homogeneity with a seeded Monte Carlo null — over the groups
{frame, probe shard 1, probe shard 2}, at the same α fixed before the frame check ran.
The probe shards must never enter the training frame.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "frame_check.py"
MANIFEST = REPO / "manifests" / "splits_v1.json"
PROBE_MANIFEST = REPO / "manifests" / "probe_v1.json"
PROBE_LIST = REPO / "manifests" / "hf_probe_shards_v1.tsv"
ALPHA = 0.01  # the 0.7b α, unchanged
DRAWS = 2_000


@cache
def _fc() -> ModuleType:
    spec = importlib.util.spec_from_file_location("frame_check_script", SCRIPT)
    assert spec is not None and spec.loader is not None, f"cannot load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _manifest(shards: list[int], person: list[int]) -> dict[str, Any]:
    cols = {"shard": shards, "person": person, "depiction": [0] * len(person)}
    return {"splits": {"train_quality": {"n": len(person), "columns": cols}}}


def test_probe_matching_the_frame_rate_is_homogeneous() -> None:
    frame = _manifest([0] * 8, [1, 0] * 4)
    probe = _manifest([0] * 4 + [1] * 4, [1, 0] * 4)
    result = _fc().probe_check(frame, probe, draws=DRAWS, seed=0)
    assert result["person"]["chi2"] == 0.0
    assert result["person"]["groups"] == 3


def test_probe_off_the_frame_rate_is_flagged() -> None:
    frame = _manifest([0] * 200, [1, 0] * 100)
    probe = _manifest([0] * 100 + [1] * 100, [1] * 200)
    result = _fc().probe_check(frame, probe, draws=DRAWS, seed=0)
    assert result["person"]["p_value"] == 1 / (DRAWS + 1)


# --- the real probe ---


def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


@cache
def _report() -> dict[str, Any]:
    return _fc().probe_check(
        _load(MANIFEST), _load(PROBE_MANIFEST), draws=DRAWS, seed=0
    )


def test_probe_manifest_holds_exactly_the_probe_list() -> None:
    listed = {
        line.split("\t")[0]
        for line in PROBE_LIST.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert {s["path"] for s in _load(PROBE_MANIFEST)["source"]["shards"]} == listed


def test_probe_shards_are_not_in_the_training_frame() -> None:
    frame_paths = {s["path"] for s in _load(MANIFEST)["source"]["shards"]}
    probe_paths = {s["path"] for s in _load(PROBE_MANIFEST)["source"]["shards"]}
    assert not frame_paths & probe_paths
    frame_files = set(_load(MANIFEST)["splits"]["train_quality"]["columns"]["filename"])
    probe_files = _load(PROBE_MANIFEST)["splits"]["train_quality"]["columns"][
        "filename"
    ]
    assert not frame_files & set(probe_files)


@pytest.mark.parametrize("label", ["person", "depiction"])
def test_distant_parts_match_the_frame(label: str) -> None:
    assert _report()[label]["p_value"] >= ALPHA
