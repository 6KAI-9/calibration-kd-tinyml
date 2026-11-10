"""The results schema (§8.1 + §12 table columns), defined once in src/results.py."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from src.results import load_result, parse_result, result_to_dict
from tests.results_factory import make_result


def test_round_trip() -> None:
    raw = make_result(
        cell="c4", seed=3, precision="full_int8", rep="cleanrep", nll_clipped=7
    )
    result = parse_result(raw)
    assert result.provenance.cell == "c4"
    assert result.metrics.nll_clipped == 7
    assert result_to_dict(result) == raw


def test_the_p1_softmax_baseline_is_a_valid_result() -> None:
    """Gate 1's artifacts sit outside the grid: cell ``baseline``, precision ``int8``."""
    for precision, rep in (("fp32", None), ("int8", "cleanrep")):
        result = parse_result(
            make_result(cell="baseline", precision=precision, rep=rep, split="vww_test")
        )
        assert result.provenance.cell == "baseline"
        assert result.metrics.evidence is None


def test_load_from_file(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    path.write_text(json.dumps(make_result()), encoding="utf-8")
    assert load_result(path).eval.split == "wv_test"


def test_tie_count_is_part_of_every_result() -> None:
    raw = make_result()
    del raw["metrics"]["n_ties"]
    with pytest.raises(ValueError, match="n_ties"):
        parse_result(raw)


def test_tie_count_bounded_by_n() -> None:
    with pytest.raises(ValueError, match="n_ties"):
        parse_result(make_result(n=10, n_ties=11))


@pytest.mark.parametrize("precision", ["fp32", "boundary_int8"])
def test_evidential_cells_require_evidence_diagnostics(precision: str) -> None:
    rep = None if precision == "fp32" else "cleanrep"
    raw = make_result(cell="c4", precision=precision, rep=rep, n_collapsed=17)
    assert parse_result(raw).metrics.evidence is not None
    raw["metrics"]["evidence"] = None
    with pytest.raises(ValueError, match="evidence"):
        parse_result(raw)


@pytest.mark.parametrize(
    ("cell", "precision", "rep"),
    [
        ("c1", "fp32", None),
        ("c3", "boundary_int8", "cleanrep"),
        ("c4", "full_int8", "cleanrep"),
    ],
)
def test_evidence_must_be_null_where_no_evidence_exists(
    cell: str, precision: str, rep: str | None
) -> None:
    """Softmax cells have no evidence; full_int8 outputs p-hat only (tie rate is its proxy)."""
    raw = make_result(cell=cell, precision=precision, rep=rep)
    raw["metrics"]["evidence"] = make_result(cell="c4")["metrics"]["evidence"]
    with pytest.raises(ValueError, match="evidence"):
        parse_result(raw)


def test_evidence_collapse_count_bounded_and_percentiles_ordered() -> None:
    raw = make_result(cell="c2", n=10, n_collapsed=11)
    with pytest.raises(ValueError, match="n_collapsed"):
        parse_result(raw)
    raw = make_result(cell="c2")
    raw["metrics"]["evidence"]["strength_correct"] = {
        "p10": 5.0,
        "p50": 4.0,
        "p90": 9.0,
    }
    with pytest.raises(ValueError, match="strength_correct"):
        parse_result(raw)
    raw = make_result(cell="c2")
    raw["metrics"]["evidence"]["strength_incorrect"] = None  # empty group is allowed
    assert parse_result(raw).metrics.evidence is not None


def test_clip_count_is_part_of_every_result() -> None:
    raw = make_result()
    del raw["metrics"]["nll_clipped"]
    with pytest.raises(ValueError, match="nll_clipped"):
        parse_result(raw)


def _mutated(path: list[str], value: Any) -> dict[str, Any]:
    raw = copy.deepcopy(make_result())
    target = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return raw


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (["provenance", "git_commit"], "", "git_commit"),
        (["provenance", "git_commit"], "abc123", "git_commit"),
        (["provenance", "manifest_sha256"], "x" * 64, "manifest_sha256"),
        (["provenance", "cell"], "c5", "cell"),
        (["provenance", "precision"], "int4", "precision"),
        (["provenance", "rep"], "cleanrep", "rep"),
        (["provenance", "seed"], "1", "seed"),
        (["eval", "split"], "wake_vision_test", "split"),
        (["eval", "split"], "wv_train_quality", "split"),
        (["eval", "baseline"], "ensembles", "baseline"),
        (["eval", "n"], 0, "n"),
        (["metrics", "accuracy"], 1.5, "accuracy"),
        (["metrics", "nll"], -0.1, "nll"),
        (["metrics", "nll_clipped"], 1001, "nll_clipped"),
        (["metrics", "ece"], {"top_label_ew15": 0.1}, "ece"),
        (["metrics", "brier"], float("nan"), "brier"),
    ],
)
def test_invalid_results_are_rejected(path: list[str], value: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_result(_mutated(path, value))


def test_int8_requires_a_rep_dataset() -> None:
    with pytest.raises(ValueError, match="rep"):
        parse_result(make_result(precision="boundary_int8", rep=None))


@pytest.mark.parametrize(
    "split",
    [
        "wv_validation",
        "wv_test",
        "wv_test_distance_far",
        "wv_test_age_older",
        "vww_test",
    ],
)
def test_known_eval_splits_accepted(split: str) -> None:
    assert parse_result(make_result(split=split)).eval.split == split


@pytest.mark.parametrize("cell", ["teacher_a", "teacher_b"])
def test_teacher_results_are_outside_the_grid_but_valid(cell: str) -> None:
    result = parse_result(
        make_result(cell=cell, precision="fp32", rep=None, split="vww_test")
    )
    assert result.provenance.cell == cell
