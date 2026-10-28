"""§12.7 / §1.1: no hand-typed metric in paper/; generated tables match a fresh regeneration.

Scope is deliberately paper/ only (user decision): ROADMAP.md and DECISIONS.md carry
legitimate numbers, and a check that fires on them constantly gets disabled.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from functools import cache
from pathlib import Path
from types import ModuleType

import pytest

from tests.results_factory import make_result

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "check_unsourced_numbers.py"


@cache
def _chk() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_unsourced_script", SCRIPT)
    assert spec is not None and spec.loader is not None, f"cannot load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _collect() -> ModuleType:
    path = REPO / "scripts" / "collect_results.py"
    spec = importlib.util.spec_from_file_location("collect_results_for_check", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def project(tmp_path: Path) -> tuple[Path, Path]:
    """A paper/ dir with freshly generated tables and a results/ dir behind them."""
    results, paper = tmp_path / "results", tmp_path / "paper"
    results.mkdir()
    for seed in (1, 2):
        raw = make_result(seed=seed, accuracy=0.8 + seed / 100)
        (results / f"r{seed}.json").write_text(json.dumps(raw), encoding="utf-8")
    _collect().main(["--results", str(results), "--out", str(paper / "tables")])
    return paper, results


@pytest.mark.parametrize(
    "line",
    [
        "Our student reaches 86.4% accuracy.",
        "ECE drops from 0.123 to 0.087.",
        "a 12\\% improvement",
        "NLL of 1.5 nats",
    ],
)
def test_hand_typed_metrics_in_prose_are_flagged(
    project: tuple[Path, Path], line: str
) -> None:
    paper, results = project
    (paper / "draft.md").write_text(f"# Results\n\n{line}\n", encoding="utf-8")
    problems = _chk().check(paper, results)
    assert len(problems) == 1 and "draft.md:3" in problems[0]


@pytest.mark.parametrize(
    "line",
    [
        "Section 3 trains 4 cells over 5 seeds on 104,020 images.",
        "Published in 2024; see arXiv:2405.00892.",
        "MobileNetV1 at 96x96 with ResNet-50 as teacher.",
        "Numbers enter documents programmatically (ROADMAP §12.7, §13.2).",
        "The zero-evidence state gives p = 0.5 exactly. <!-- const -->",
        "We clip at $\\varepsilon = 10^{-12}$ % const",
    ],
)
def test_integers_identifiers_and_marked_constants_pass(
    project: tuple[Path, Path], line: str
) -> None:
    paper, results = project
    (paper / "draft.md").write_text(line + "\n", encoding="utf-8")
    assert _chk().check(paper, results) == []


def test_generated_tables_pass_untouched(project: tuple[Path, Path]) -> None:
    assert _chk().check(*project) == []


def test_hand_edited_generated_table_is_caught(project: tuple[Path, Path]) -> None:
    paper, results = project
    table = paper / "tables" / "table1.md"
    table.write_text(
        table.read_text(encoding="utf-8").replace("0.8150", "0.9150"), "utf-8"
    )
    problems = _chk().check(paper, results)
    assert any("table1.md" in p and "regenerat" in p for p in problems)


def test_stray_file_in_tables_dir_is_caught(project: tuple[Path, Path]) -> None:
    paper, results = project
    (paper / "tables" / "table9.md").write_text("| x |\n| 0.5 |\n", encoding="utf-8")
    assert any("table9.md" in p for p in _chk().check(paper, results))


def test_missing_paper_dir_is_clean(tmp_path: Path) -> None:
    assert _chk().check(tmp_path / "paper", tmp_path / "results") == []


def test_cli_exit_codes(project: tuple[Path, Path]) -> None:
    paper, results = project
    args = ["--paper", str(paper), "--results", str(results)]
    assert _chk().main(args) == 0
    (paper / "draft.md").write_text("accuracy 0.91\n", encoding="utf-8")
    assert _chk().main(args) == 1
