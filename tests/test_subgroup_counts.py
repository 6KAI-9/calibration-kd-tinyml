"""ROADMAP §13.1 row 4 / task 0.10: subgroup counts — §21 reference vs measured manifest.

Validation and test columns. Operative values (DECISIONS.md, "Subgroup counts: measured manifest supersedes paper Table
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

# ROADMAP §21 / Wake Vision arXiv:2405.00892 Table 5, Test column — published reference.
PAPER_TABLE_5_TEST: dict[str, dict[str, int]] = {
    "gender": {"female": 2_157, "male": 3_918, "unknown": 4_940},
    "age": {"young": 884, "middle": 6_595, "older": 276, "unknown": 3_837},
    "distance": {"near": 16_333, "medium": 6_876, "far": 1_140},
    "lighting": {"dark": 9_420, "normal": 43_010, "bright": 3_332},
    "depiction": {"person": 978, "non_person": 1_101, "none": 25_802},
}

# Measured from the Hugging Face release; supersedes the paper per the DECISIONS.md ADR (the
# same two axes as validation). Test `medium` includes the one unlabelled record below.
MEASURED_SUPERSEDING_TEST: dict[str, dict[str, int]] = {
    "distance": {"near": 16_515, "medium": 6_807, "far": 2_648},
    "depiction": {"person": 1_028, "non_person": 1_120, "none": 25_733},
}

OPERATIVE_TEST = {**PAPER_TABLE_5_TEST, **MEASURED_SUPERSEDING_TEST}

SPLITS = ("validation", "test")
SPLIT_SIZE = {"validation": 18_582, "test": 55_763}  # §21 split table

# Records whose `person` label is the -1 "unlabelled" sentinel (DECISIONS.md, 2026-10-29).
# Pinned exactly: any change to this set is a data change, not noise.
UNLABELLED = {"validation": set(), "test": {"13674278795_586e706fde_o.jpg"}}
RESTRICTED_THRESHOLD = (
    1_000  # §12.4.3: no 15-bin ECE on a slice below ~1,000 test samples
)

CASES = [
    (axis, group, count)
    for axis, groups in OPERATIVE_VALIDATION.items()
    for group, count in groups.items()
]
TEST_CASES = [
    (axis, group, count)
    for axis, groups in OPERATIVE_TEST.items()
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


@cache
def _test_counts() -> dict[str, dict[str, int]]:
    return _audit().subgroup_counts(_manifest(), "test")


@pytest.mark.parametrize(("axis", "group", "expected"), CASES)
def test_subgroup_counts_validation(axis: str, group: str, expected: int) -> None:
    assert _validation_counts()[axis][group] == expected


@pytest.mark.parametrize(("axis", "group", "expected"), TEST_CASES)
def test_subgroup_counts_test(axis: str, group: str, expected: int) -> None:
    assert _test_counts()[axis][group] == expected


def test_test_divergence_is_confined_to_the_documented_axes() -> None:
    """Same rule as validation: a mismatch outside distance/depiction is a stop-and-ask."""
    counts = _test_counts()
    for axis, groups in PAPER_TABLE_5_TEST.items():
        if axis not in MEASURED_SUPERSEDING_VALIDATION:
            assert counts[axis] == groups, axis


# --- Hash-lock condition (b), user decision 2026-10-29: test diverges like validation ---

DIVERGENT_AXES = ("distance", "depiction")
FAR_RATIO_TOLERANCE = 0.25  # "within roughly ±25% of validation's ratio"


def _sign(x: int) -> int:
    return (x > 0) - (x < 0)


@pytest.mark.parametrize(
    ("axis", "group"),
    [(a, g) for a in DIVERGENT_AXES for g in PAPER_TABLE_5_TEST[a]],
)
def test_test_divergence_has_the_validation_direction(axis: str, group: str) -> None:
    val = _validation_counts()[axis][group] - PAPER_TABLE_5_VALIDATION[axis][group]
    test = _test_counts()[axis][group] - PAPER_TABLE_5_TEST[axis][group]
    assert _sign(test) == _sign(val) != 0


def test_test_far_ratio_tracks_validation() -> None:
    val = (
        _validation_counts()["distance"]["far"]
        / PAPER_TABLE_5_VALIDATION["distance"]["far"]
    )
    test = _test_counts()["distance"]["far"] / PAPER_TABLE_5_TEST["distance"]["far"]
    assert abs(test / val - 1.0) <= FAR_RATIO_TOLERANCE


# --- §12.4.3 restricted-metric slices, recomputed from measured test counts (ADR item 3) ---


def test_restricted_slices_are_those_below_the_threshold() -> None:
    counts = {"a": {"x": 999, "y": 1_000}, "b": {"z": 3}}
    assert _audit().restricted_slices(counts, RESTRICTED_THRESHOLD) == [
        ("a", "x"),
        ("b", "z"),
    ]


def test_restricted_slices_from_measured_test_counts() -> None:
    expected = sorted(
        (axis, group)
        for axis, groups in OPERATIVE_TEST.items()
        for group, n in groups.items()
        if n < RESTRICTED_THRESHOLD
    )
    assert _audit().restricted_slices(_test_counts(), RESTRICTED_THRESHOLD) == expected


FROZEN_RESTRICTED = [("age", "older"), ("age", "young"), ("depiction", "person")]


def test_restricted_list_is_frozen() -> None:
    """User decision 2026-10-29 (DECISIONS.md): frozen before any model runs. Depiction:
    Person stays restricted although its measured count is just over the round cutoff."""
    assert _audit().RESTRICTED_SLICES == FROZEN_RESTRICTED


def test_frozen_list_covers_every_slice_the_rule_catches() -> None:
    caught = _audit().restricted_slices(_test_counts(), RESTRICTED_THRESHOLD)
    assert set(caught) <= set(_audit().RESTRICTED_SLICES)


def test_age_older_stays_a_restricted_slice() -> None:
    """§12.4.4: Age: Older is reported with restricted metrics, never dropped."""
    restricted = _audit().restricted_slices(_test_counts(), RESTRICTED_THRESHOLD)
    assert ("age", "older") in restricted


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


def _columns(split: str) -> dict[str, list[int]]:
    return _manifest()["splits"][split]["columns"]


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("axis", list(PAPER_TABLE_5_VALIDATION))
def test_each_axis_is_mutually_exclusive(split: str, axis: str) -> None:
    cols = _columns(split)
    flags = [cols[f] for f in _audit().SUBGROUPS[axis].values()]
    assert max(sum(tags) for tags in zip(*flags, strict=True)) <= 1


@pytest.mark.parametrize("split", SPLITS)
def test_unlabelled_records_are_exactly_the_pinned_set(split: str) -> None:
    cols = _columns(split)
    found = {
        n for n, p in zip(cols["filename"], cols["person"], strict=True) if p == -1
    }
    assert found == UNLABELLED[split]


@pytest.mark.parametrize("split", SPLITS)
def test_every_other_person_label_is_binary(split: str) -> None:
    labels = _columns(split)["person"]
    assert set(labels) - {-1} == {0, 1}
    assert sum(p == -1 for p in labels) == len(UNLABELLED[split])


def _labelled(split: str, flag: str) -> list[tuple[int, int]]:
    """``(person, flag)`` pairs for every record whose person label is not the sentinel."""
    cols = _columns(split)
    return [(p, f) for p, f in zip(cols["person"], cols[flag], strict=True) if p != -1]


@pytest.mark.parametrize("split", SPLITS)
def test_distance_tags_only_on_person_images(split: str) -> None:
    for flag in _audit().SUBGROUPS["distance"].values():
        assert all(p == 1 for p, f in _labelled(split, flag) if f)


@pytest.mark.parametrize("split", SPLITS)
def test_depiction_tags_only_on_no_person_images(split: str) -> None:
    for flag in _audit().SUBGROUPS["depiction"].values():
        assert all(p == 0 for p, f in _labelled(split, flag) if f)


@pytest.mark.parametrize("split", SPLITS)
def test_lighting_partitions_the_labelled_records(split: str) -> None:
    """§12.4: lighting tags every labelled record once; the paper's test column agrees."""
    counts = _audit().subgroup_counts(_manifest(), split)
    labelled = SPLIT_SIZE[split] - len(UNLABELLED[split])
    assert sum(counts["lighting"].values()) == labelled
