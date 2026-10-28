"""ROADMAP §13.1 row 3 / task 0.11: lighting slices of validation sum to 18,582.

Expected values are transcribed from ROADMAP §21 (Wake Vision paper Table 5 and Table 2),
never from program output.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

MANIFEST = Path(__file__).resolve().parents[1] / "manifests" / "splits_v1.json"
VALIDATION_SIZE = 18_582  # §21 split table
LIGHTING = ("dark", "normal_lighting", "bright")


@cache
def _validation() -> dict[str, Any]:
    with MANIFEST.open(encoding="utf-8") as fh:
        return json.load(fh)["splits"]["validation"]


def test_split_arithmetic() -> None:
    cols = _validation()["columns"]
    assert sum(sum(cols[flag]) for flag in LIGHTING) == VALIDATION_SIZE


def test_validation_size_matches_published_split() -> None:
    assert _validation()["n"] == VALIDATION_SIZE


def test_each_validation_record_has_exactly_one_lighting_tag() -> None:
    cols = _validation()["columns"]
    per_record = [sum(tags) for tags in zip(*(cols[f] for f in LIGHTING), strict=True)]
    assert set(per_record) == {1}
