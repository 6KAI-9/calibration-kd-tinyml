"""ROADMAP §13.1 row 4 / task 0.10: subgroup counts — §21 reference vs measured manifest.

Validation column only for now; the test column is added when the test shards are audited.

Operative values (DECISIONS.md, "Subgroup counts: measured manifest supersedes paper Table
5"): the paper's Table 5 where the release reproduces it; the measured manifest count where
it does not (distance, depiction). The paper values below are transcribed from ROADMAP §21.
The superseding values are measured regression pins (§13.3), not independently derived; the
structural tests at the bottom are the independent check on them.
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
MANIFEST = REPO / "manifests" / "splits_v1.json"
SCRIPT = REPO / "scripts" / "audit_subgroups.py"

# ROADMAP §21 / Wake Vision arXiv:2405.00892 Table 5, Val column — published reference.
PAPER_TABLE_5_VALIDATION: dict[str, dict[str, int]] = {
    "gender": {"female": 684, "male": 1_310, "unknown": 1_612},
    "age": {"young": 275, "middle": 2_133, "older": 90, "unknown": 1_299},
    "distance": {"near": 5_457, "medium": 2_213, "far": 398},
    "lighting": {"dark": 3_255, "normal": 14_315, "bright": 1_012},
    "depiction": {"person": 356, "non_person": 352, "none": 8_583},
}

# Measured from the Hugging Face release; supersedes the paper per the DECISIONS.md ADR.
MEASURED_SUPERSEDING_VALIDATION: dict[str, dict[str, int]] = {
    "distance": {"near": 5_514, "medium": 2_193, "far": 907},
    "depiction": {"person": 369, "non_person": 368, "none": 8_554},
}

OPERATIVE_VALIDATION = {**PAPER_TABLE_5_VALIDATION, **MEASURED_SUPERSEDING_VALIDATION}

CASES = [
    (axis, group, count)
    for axis, groups in OPERATIVE_VALIDATION.items()
    for group, count in groups.items()
]


@cache
def _audit() -> ModuleType:
    spec = importlib.util.spec_from_file_location("audit_subgroups_script", SCRIPT)
    assert spec is not None and spec.loader is not None, f"cannot load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@cache
def _manifest() -> dict[str, Any]:
    with MANIFEST.open(encoding="utf-8") as fh:
        return json.load(fh)


@cache
def _validation_counts() -> dict[str, dict[str, int]]:
    return _audit().subgroup_counts(_manifest(), "validation")


@pytest.mark.parametrize(("axis", "group", "expected"), CASES)
def test_subgroup_counts_validation(axis: str, group: str, expected: int) -> None:
    assert _validation_counts()[axis][group] == expected


def test_audit_covers_exactly_the_table_5_subgroups() -> None:
    counts = _validation_counts()
    assert {axis: set(g) for axis, g in counts.items()} == {
        axis: set(g) for axis, g in PAPER_TABLE_5_VALIDATION.items()
    }


def test_minus_one_sentinel_is_not_counted() -> None:
    """The release marks an unlabelled record with -1 in every flag; only == 1 counts."""
    flags = {f for groups in _audit().SUBGROUPS.values() for f in groups.values()}
    columns = {f: [1, 0, -1] for f in flags}
    manifest = {"splits": {"s": {"n": 3, "columns": columns}}}
    counts = _audit().subgroup_counts(manifest, "s")
    assert all(n == 1 for groups in counts.values() for n in groups.values())


def test_divergence_is_confined_to_the_documented_axes() -> None:
    """Any new mismatch with the paper outside distance/depiction is a fresh stop-and-ask."""
    counts = _validation_counts()
    for axis, groups in PAPER_TABLE_5_VALIDATION.items():
        if axis not in MEASURED_SUPERSEDING_VALIDATION:
            assert counts[axis] == groups, axis


# --- Independent structural checks (derived from the flag definitions, not from output) ---


def _columns() -> dict[str, list[int]]:
    return _manifest()["splits"]["validation"]["columns"]


@pytest.mark.parametrize("axis", list(PAPER_TABLE_5_VALIDATION))
def test_each_axis_is_mutually_exclusive(axis: str) -> None:
    cols = _columns()
    flags = [cols[f] for f in _audit().SUBGROUPS[axis].values()]
    assert max(sum(tags) for tags in zip(*flags, strict=True)) <= 1


def test_distance_tags_only_on_person_images() -> None:
    cols = _columns()
    for flag in _audit().SUBGROUPS["distance"].values():
        assert all(p == 1 for p, f in zip(cols["person"], cols[flag], strict=True) if f)


def test_depiction_tags_only_on_no_person_images() -> None:
    cols = _columns()
    for flag in _audit().SUBGROUPS["depiction"].values():
        assert all(p == 0 for p, f in zip(cols["person"], cols[flag], strict=True) if f)
