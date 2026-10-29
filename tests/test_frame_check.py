"""Task 0.7b: the `train_quality` parts 0–1 frame shows no ordering artefact.

Parts 0–1 are a contiguous slice of the mirror's ordering, not a drawn sample (DECISIONS.md
CORRECTION). If the mirror were sorted — by label, source, or tag — the slice would show
shard-to-shard drift in its label rates. The check is a chi-square homogeneity statistic
across the frame's shards with a seeded Monte Carlo null; the significance level is fixed
here before the real frame is tested.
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
ALPHA = 0.01  # declared before the real frame was tested
DRAWS = 2_000


@cache
def _fc() -> ModuleType:
    spec = importlib.util.spec_from_file_location("frame_check_script", SCRIPT)
    assert spec is not None and spec.loader is not None, f"cannot load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_label_rate_ignores_the_unlabelled_sentinel() -> None:
    assert _fc().label_rate([1, 0, -1, 1]) == (2, 3)


def test_identical_shards_are_perfectly_homogeneous() -> None:
    shards = [0] * 4 + [1] * 4
    labels = [1, 1, 0, 0] * 2
    result = _fc().shard_homogeneity(shards, labels, draws=DRAWS, seed=0)
    assert result["chi2"] == 0.0
    assert result["p_value"] == 1.0


def test_label_sorted_shards_are_flagged() -> None:
    shards = [0] * 100 + [1] * 100
    labels = [1] * 100 + [0] * 100
    result = _fc().shard_homogeneity(shards, labels, draws=DRAWS, seed=0)
    assert result["p_value"] == 1 / (DRAWS + 1)


def test_homogeneity_skips_unlabelled_records() -> None:
    shards = [0, 0, 0, 1, 1, 1]
    labels = [1, 0, -1, 1, 0, -1]
    result = _fc().shard_homogeneity(shards, labels, draws=DRAWS, seed=0)
    assert result["n"] == 4
    assert result["chi2"] == 0.0


def test_homogeneity_is_deterministic_at_a_fixed_seed() -> None:
    shards = [i % 5 for i in range(500)]
    labels = [(i * 7) % 3 == 0 for i in range(500)]
    labels_int = [int(v) for v in labels]
    a = _fc().shard_homogeneity(shards, labels_int, draws=DRAWS, seed=3)
    b = _fc().shard_homogeneity(shards, labels_int, draws=DRAWS, seed=3)
    assert a == b


def test_tag_availability_counts_labelled_values() -> None:
    columns = {"a": [1, 0, -1], "b": [-1, -1, -1]}
    assert _fc().tag_availability(columns, ["a", "b"]) == {"a": 2, "b": 0}


# --- the real frame ---


@cache
def _report() -> dict[str, Any]:
    with MANIFEST.open(encoding="utf-8") as fh:
        manifest = json.load(fh)
    return _fc().frame_check(manifest, draws=DRAWS, seed=0)


@pytest.mark.parametrize("label", ["person", "depiction"])
def test_frame_shows_no_shard_ordering_artefact(label: str) -> None:
    assert _report()["homogeneity"][label]["p_value"] >= ALPHA


def test_frame_spans_all_sixty_shards() -> None:
    assert _report()["homogeneity"]["person"]["shards"] == 60


def test_frame_carries_no_fine_grained_subgroup_tags() -> None:
    """The release tags subgroups on validation/test only; the frame cannot be compared on
    them, which the check must report rather than silently skip."""
    available = _report()["tag_availability"]["train_quality"]
    assert set(available.values()) == {0}
    assert set(_report()["tag_availability"]["validation"].values()) != {0}
