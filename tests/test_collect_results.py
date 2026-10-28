"""scripts/collect_results.py (task 5.3, resequenced): tables from results JSON only (§12.7)."""

from __future__ import annotations

import importlib.util
import json
import sys
from functools import cache
from pathlib import Path
from types import ModuleType

import pytest

from src.results import parse_result
from tests.results_factory import make_result

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "collect_results.py"


@cache
def _cr() -> ModuleType:
    spec = importlib.util.spec_from_file_location("collect_results_script", SCRIPT)
    assert spec is not None and spec.loader is not None, f"cannot load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _results(*raws: dict) -> list:
    return [parse_result(r) for r in raws]


def test_table1_mean_and_std_over_seeds() -> None:
    # accuracy 0.8, 0.9 -> mean 0.85, sample std sqrt(0.005) = 0.0707
    table = _cr().table1(
        _results(make_result(seed=1, accuracy=0.8), make_result(seed=2, accuracy=0.9))
    )
    row = table.rows[0]
    assert row[:3] == ["c1", "fp32", "—"]
    assert row[table.header.index("Accuracy")] == "0.8500 ± 0.0707"
    assert "N = 1000" in table.title


def test_table1_reports_clip_counts() -> None:
    table = _cr().table1(
        _results(make_result(seed=1, nll_clipped=4), make_result(seed=2, nll_clipped=6))
    )
    assert table.rows[0][table.header.index("NLL clipped")] == "5.0 ± 1.4"


def test_table1_reports_exact_tie_counts() -> None:
    table = _cr().table1(
        _results(make_result(seed=1, n_ties=10), make_result(seed=2, n_ties=20))
    )
    assert table.rows[0][table.header.index("Ties p=0.5")] == "15.0 ± 7.1"


def test_table1_reports_collapse_only_where_evidence_exists() -> None:
    table = _cr().table1(
        _results(
            make_result(cell="c2", seed=1, n_collapsed=100),
            make_result(cell="c2", seed=2, n_collapsed=300),
            make_result(cell="c1", seed=1),
        )
    )
    column = table.header.index("Collapsed S≈2")
    by_cell = {row[0]: row[column] for row in table.rows}
    assert by_cell["c2"] == "200.0 ± 141.4"
    assert by_cell["c1"] == "—"


def test_table2_pairs_full_minus_boundary_by_seed() -> None:
    raws = [
        make_result(seed=1, precision="full_int8", rep="cleanrep", ece=0.10),
        make_result(seed=2, precision="full_int8", rep="cleanrep", ece=0.14),
        make_result(seed=2, precision="boundary_int8", rep="cleanrep", ece=0.10),
        make_result(seed=1, precision="boundary_int8", rep="cleanrep", ece=0.08),
    ]
    table = _cr().table2(_results(*raws))
    cell = table.rows[0][table.header.index("Δ ECE top-label ew15")]
    # deltas 0.02, 0.04 -> mean 0.03, std 0.0141: exceeds spread
    assert cell == "0.0300 ± 0.0141"


def test_delta_within_seed_spread_is_labelled_inconclusive() -> None:
    raws = [
        make_result(seed=1, precision="full_int8", rep="cleanrep", ece=0.11),
        make_result(seed=2, precision="full_int8", rep="cleanrep", ece=0.09),
        make_result(seed=1, precision="boundary_int8", rep="cleanrep", ece=0.10),
        make_result(seed=2, precision="boundary_int8", rep="cleanrep", ece=0.10),
    ]
    cell = _cr().table2(_results(*raws)).rows[0][1]
    assert cell.endswith("(inconclusive)")


def test_single_seed_delta_is_inconclusive() -> None:
    raws = [
        make_result(seed=1, precision="full_int8", rep="cleanrep", ece=0.3),
        make_result(seed=1, precision="boundary_int8", rep="cleanrep", ece=0.1),
    ]
    cell = _cr().table2(_results(*raws)).rows[0][1]
    assert "inconclusive" in cell and "1 seed" in cell


def test_unpaired_seed_raises_rather_than_dropping() -> None:
    raws = [
        make_result(seed=1, precision="full_int8", rep="cleanrep"),
        make_result(seed=2, precision="full_int8", rep="cleanrep"),
        make_result(seed=1, precision="boundary_int8", rep="cleanrep"),
    ]
    with pytest.raises(ValueError, match="seed"):
        _cr().table2(_results(*raws))


def test_table3_keeps_shift_axes_separate() -> None:
    raws = []
    for split in ("wv_test_distance_far", "wv_test_lighting_dark"):
        for seed in (1, 2):
            for rep, ece in (("cleanrep", 0.10), ("shiftrep", 0.08)):
                raws.append(
                    make_result(
                        seed=seed,
                        precision="boundary_int8",
                        rep=rep,
                        split=split,
                        ece=ece,
                    )
                )
    table = _cr().table3(_results(*raws))
    assert [row[1] for row in table.rows] == [
        "wv_test_distance_far",
        "wv_test_lighting_dark",
    ]


def test_duplicate_artifact_rejected(tmp_path: Path) -> None:
    for name in ("a.json", "b.json"):
        (tmp_path / name).write_text(json.dumps(make_result()), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        _cr().load_results(tmp_path)


def test_renderers_and_cli_write_every_table(tmp_path: Path) -> None:
    results_dir, out_dir = tmp_path / "results", tmp_path / "tables"
    results_dir.mkdir()
    for i, raw in enumerate(
        [
            make_result(seed=s, precision=p, rep=r, ece=e)
            for s in (1, 2)
            for p, r, e in (
                ("fp32", None, 0.05),
                ("full_int8", "cleanrep", 0.12 + s / 100),
                ("boundary_int8", "cleanrep", 0.06),
                ("boundary_int8", "shiftrep", 0.07),
            )
        ]
    ):
        (results_dir / f"r{i}.json").write_text(json.dumps(raw), encoding="utf-8")
    assert _cr().main(["--results", str(results_dir), "--out", str(out_dir)]) == 0
    for stem in ("table1", "table2", "table3"):
        md = (out_dir / f"{stem}.md").read_text(encoding="utf-8")
        tex = (out_dir / f"{stem}.tex").read_text(encoding="utf-8")
        assert md.startswith("**") and "|" in md
        assert "\\begin{tabular}" in tex and "\\pm" in tex
