"""``scripts/build_demo_assets.py``: what the demo serves, derived from results and predictions.

Expected values are hand-computed; the script's I/O (TFLite conversion, image extraction) runs on
real artifacts and is checked by the parity assertion inside it.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build_demo_assets.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_demo_assets", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bda = _load()


def test_reliability_bins_hand_computed() -> None:
    """Top-label confidence max(p, 1-p); bins of width 0.5/2 over [0.5, 1] for 2 bins."""
    p = np.array([0.9, 0.8, 0.3, 0.55, 0.6])  # confidences 0.9, 0.8, 0.7, 0.55, 0.6
    y = np.array([1, 0, 0, 1, 0])  # correct: yes, no, yes, yes, no
    bins = bda.reliability(p, y, n_bins=2)
    assert [b["n"] for b in bins] == [3, 2]  # [0.5, 0.75): .7 .55 .6 ; [0.75, 1]: .9 .8
    assert bins[0]["confidence"] == pytest.approx((0.7 + 0.55 + 0.6) / 3)
    assert bins[0]["accuracy"] == pytest.approx(2 / 3)
    assert bins[1]["confidence"] == pytest.approx(0.85)
    assert bins[1]["accuracy"] == pytest.approx(0.5)


def test_empty_reliability_bins_are_dropped() -> None:
    bins = bda.reliability(np.array([0.99, 0.98]), np.array([1, 1]), n_bins=5)
    assert len(bins) == 1 and bins[0]["n"] == 2


def test_the_sample_covers_every_label_and_outcome_and_is_deterministic() -> None:
    labels = np.array([0] * 50 + [1] * 50)
    right = np.where(labels == 1, 0.9, 0.1)
    wrong_some = right.copy()
    wrong_some[[0, 1, 2, 60, 61]] = 1 - wrong_some[[0, 1, 2, 60, 61]]
    preds = {"a": right, "b": wrong_some}
    picked = bda.sample_indices(labels, preds, per_group=4, seed=0)
    assert picked == bda.sample_indices(labels, preds, per_group=4, seed=0)
    assert picked == sorted(set(picked))
    errors = [i for i in picked if i in {0, 1, 2, 60, 61}]
    assert {0, 1, 2} & set(errors) and {60, 61} & set(errors)
    assert len(picked) == 4 + 4 + 3 + 2  # small groups give what they have


def test_a_table_row_reads_results_and_scores_auc_from_predictions() -> None:
    results = {
        split: {"metrics": {"accuracy": acc, "nll": 0.4, "size_kb": None,
                            "ece": {"top_label_adaptive15": 0.03,
                                    "positive_class_adaptive15": 0.07}},
                "provenance": {"git_commit": "a" * 40}, "eval": {"n": 4}}
        for split, acc in (("vww_test", 0.75), ("wv_validation", 0.5))
    }  # fmt: skip
    # scores 0.1 0.4 0.35 0.8 vs labels 0 0 1 1: 3 of 4 positive-negative pairs ordered
    preds = {
        s: (np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) for s in results
    }
    row = bda.table_row(bda.MODELS[0], results, preds, size_kb=12.5, params=1000)
    assert row["vww_test"]["auc"] == pytest.approx(0.75)
    assert (
        row["vww_test"]["accuracy"] == 0.75 and row["wv_validation"]["accuracy"] == 0.5
    )
    assert row["vww_test"]["ece_top_label"] == 0.03
    assert row["vww_test"]["ece_positive_class"] == 0.07
    assert row["size_kb"] == 12.5 and row["params"] == 1000
    assert row["git_commit"] == "a" * 40 and row["seeds"] == 1
    json.dumps(row)


def _result(tmp: Path, stem: str, split: str, acc: float, ece: float) -> None:
    metrics = {
        "accuracy": acc,
        "nll": 0.5 - acc / 10,
        "ece": {"top_label_adaptive15": ece, "positive_class_adaptive15": 2 * ece},
    }
    (tmp / f"{stem}_{split}.json").write_text(json.dumps({"metrics": metrics}))  # fmt: skip


def test_seed_spread_reads_every_seed_of_a_stem(tmp_path: Path) -> None:
    for seed, acc, ece in ((1, 0.80, 0.09), (2, 0.78, 0.05), (3, 0.81, 0.07)):
        _result(tmp_path, f"c1_s{seed}_int8_cleanrep", "wv_validation", acc, ece)
    _result(tmp_path, "c1_s1_fp32", "wv_validation", 0.5, 0.5)  # other precision
    _result(tmp_path, "c11_s2_int8_cleanrep", "wv_validation", 0.1, 0.9)  # other cell
    spread = bda.seed_spread("c1_s1_int8_cleanrep", "wv_validation", tmp_path)
    assert spread["seeds"] == [1, 2, 3]
    assert spread["accuracy"] == [0.78, 0.81]
    assert spread["ece_top_label"] == [0.05, 0.09]
    assert spread["ece_positive_class"] == [0.1, 0.18]
    assert spread["nll"] == pytest.approx([0.5 - 0.081, 0.5 - 0.078])


def test_seed_spread_of_a_single_seed_is_that_seed(tmp_path: Path) -> None:
    _result(tmp_path, "teacher_a_s1_fp32", "vww_test", 0.9, 0.02)
    spread = bda.seed_spread("teacher_a_s1_fp32", "vww_test", tmp_path)
    assert spread["seeds"] == [1] and spread["accuracy"] == [0.9, 0.9]


def test_the_table_note_says_how_many_seeds_it_covers() -> None:
    assert bda.table_note([1, 1]) == "single seed per model, no seed spread"
    assert bda.table_note([2, 2, 1]) == (
        "seed-1 values, with the min to max range over the seeds available (up to 2)"
    )


def test_the_teacher_is_labelled_the_reference_not_the_device_model() -> None:
    teacher = next(m for m in bda.MODELS if m["key"] == "teacher_a")
    assert "not the on-device model" in teacher["role"]
    assert all(m["key"] != "teacher_a" for m in bda.MODELS if m["on_device"])


def test_only_models_with_every_input_are_available(tmp_path: Path) -> None:
    spec = next(m for m in bda.MODELS if m["key"] == "baseline_int8")
    assert not bda.available(spec, tmp_path)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / "artifacts" / spec["artifact"]).write_bytes(b"x")
    for split in bda.SPLITS:
        (tmp_path / "results" / f"{spec['stem']}_{split}.json").write_text("{}")
        (
            tmp_path / "artifacts" / f"{spec['stem']}_{split}_predictions.npz"
        ).write_bytes(b"x")
    assert bda.available(spec, tmp_path)
