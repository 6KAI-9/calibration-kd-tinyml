"""The post-hoc Gate 1 diagnostics. Every expected value here is hand-computed."""

from __future__ import annotations

import importlib.util
import sys
from functools import cache
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gate1_diagnostics.py"


@cache
def _diag() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gate1_diagnostics_script", SCRIPT)
    assert spec is not None and spec.loader is not None, f"cannot load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _tags() -> dict[str, np.ndarray]:
    return {
        "near": np.array([1, 0, 0, 0, 0]),
        "medium_distance": np.array([0, 1, 0, 0, 0]),
        "far": np.array([0, 0, 1, 0, 0]),
    }


LABELS = np.array([1, 1, 1, 1, 0])


def test_confusion_reports_the_calibration_in_the_large_gap() -> None:
    out = _diag().confusion(np.array([0.9, 0.2, 0.8, 0.4]), np.array([1, 1, 0, 0]))
    assert (out["tp"], out["fn"], out["fp"], out["tn"]) == (1, 1, 1, 1)
    assert out["n"] == 4
    assert out["accuracy"] == pytest.approx(0.5)
    assert out["recall"] == pytest.approx(0.5)
    assert out["specificity"] == pytest.approx(0.5)
    assert out["base_rate"] == pytest.approx(0.5)
    assert out["mean_p"] == pytest.approx(0.575)
    assert out["calibration_in_the_large"] == pytest.approx(0.075)


def test_a_probability_of_exactly_one_half_counts_as_person() -> None:
    out = _diag().confusion(np.array([0.5]), np.array([1]))
    assert out["tp"] == 1


def test_distance_groups_split_positives_and_leave_negatives_out() -> None:
    groups = _diag().distance_groups(_tags(), LABELS)
    assert groups["near"].tolist() == [True, False, False, False, False]
    assert groups["medium_distance"].tolist() == [False, True, False, False, False]
    assert groups["far"].tolist() == [False, False, True, False, False]
    assert groups["untagged"].tolist() == [False, False, False, True, False]


def test_distance_groups_refuse_a_record_with_two_distance_tags() -> None:
    tags = _tags()
    tags["far"] = np.array([1, 0, 1, 0, 0])
    with pytest.raises(ValueError, match="more than one distance tag"):
        _diag().distance_groups(tags, LABELS)


def test_distance_groups_refuse_a_distance_tag_on_a_negative() -> None:
    tags = _tags()
    tags["near"] = np.array([1, 0, 0, 0, 1])
    with pytest.raises(ValueError, match="distance tag on a negative"):
        _diag().distance_groups(tags, LABELS)


def test_in_definition_frame_is_negatives_plus_near_and_medium_positives() -> None:
    mask = _diag().in_definition_mask(_tags(), LABELS)
    assert mask.tolist() == [True, True, False, False, True]


def test_miss_table_splits_every_false_negative_between_the_groups() -> None:
    probs = np.array([0.9, 0.1, 0.1, 0.1, 0.9])
    groups = _diag().distance_groups(_tags(), LABELS)
    table = _diag().miss_table(probs, LABELS, groups)
    assert table["near"] == {"n": 1, "misses": 0, "recall": 1.0, "share_of_misses": 0.0}
    assert table["far"]["misses"] == 1
    assert table["far"]["share_of_misses"] == pytest.approx(1 / 3)
    total = sum(row["misses"] for row in table.values())
    assert total == 3


def test_box_buckets_put_each_edge_in_the_bucket_above_it() -> None:
    areas = np.array([np.nan, 0.0049, 0.005, 0.05, 0.10, 0.60, 0.61])
    assert _diag().box_buckets(areas).tolist() == [
        "no_box", "<0.5%", "0.5-5%", "5-10%", "10-60%", "10-60%", ">60%",
    ]  # fmt: skip


def test_area_rule_drops_images_whose_persons_are_all_at_or_under_threshold() -> None:
    # The Silicon Labs builder: strictly over the ratio is person, no person annotation is
    # non-person, and a person annotation that never clears the ratio skips the image.
    largest = np.array([0.03, 0.01, np.nan, 0.025])
    keep, labels = _diag().area_rule(largest, threshold=0.025)
    assert keep.tolist() == [True, False, True, False]
    assert labels[keep].tolist() == [1, 0]


def test_standard_error_of_a_proportion() -> None:
    assert _diag().proportion_se(0.5, 100) == pytest.approx(0.05)
