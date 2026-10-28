"""§12.7 / §1.1 gate: no hand-typed metric in paper/.

Two rules, scoped to ``paper/`` only (ROADMAP.md and DECISIONS.md legitimately carry
numbers; a check that fires on them constantly would get disabled):

1. ``paper/tables/`` is generated. Every file there must be byte-identical to a fresh run
   of ``scripts/collect_results.py`` over ``results/``; a hand edit or a stray file fails.
2. Everywhere else in ``paper/`` (``.md`` / ``.tex``), a decimal (``0.87``), percentage
   (``86%``, ``12\\%``) or scientific literal (``1e-12``) is an unsourced metric unless its
   line carries an explicit constant marker — ``<!-- const -->`` (Markdown) or ``% const``
   (LaTeX) — for definitional constants such as the ``p = 0.5`` tie or the NLL ``eps``.
   Integers (counts, years, section numbers, architecture names) pass.

Exit code 0 when clean, 1 with one line per problem otherwise.

Usage:
    python scripts/check_unsourced_numbers.py [--paper paper] [--results results]
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import tempfile
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = (".md", ".tex")
CONST_MARKERS = ("<!-- const -->", "% const")
METRIC_LITERAL = re.compile(
    r"(?<![\w.:/§-])("  # not part of an identifier, arXiv id, path, or §section ref
    r"\d+\.\d+"  # decimal
    r"|\d+(?:\.\d+)?\s*\\?%"  # percentage, LaTeX-escaped or not
    r"|\d+(?:\.\d+)?[eE][-+]?\d+"  # scientific
    r")(?![\w])"
)


def _collector() -> ModuleType:
    path = REPO / "scripts" / "collect_results.py"
    spec = importlib.util.spec_from_file_location("collect_results_for_check", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _check_tables(tables: Path, results: Path) -> list[str]:
    """Generated tables must equal a fresh regeneration, file for file, byte for byte."""
    if not tables.is_dir():
        return []
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp)
        _collector().main(["--results", str(results), "--out", str(fresh)])
        expected = {p.name: p.read_bytes() for p in fresh.iterdir()}
    problems = []
    for path in sorted(tables.iterdir()):
        if path.name not in expected:
            problems.append(f"{path}: not produced by collect_results.py (stray file)")
        elif path.read_bytes() != expected[path.name]:
            problems.append(f"{path}: differs from regeneration — hand-edited or stale")
    return problems


def _check_prose(paper: Path, tables: Path) -> list[str]:
    problems = []
    for path in sorted(paper.rglob("*")):
        if path.suffix not in TEXT_SUFFIXES or tables in path.parents:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if any(marker in line for marker in CONST_MARKERS):
                continue
            hits = [m.group(1) for m in METRIC_LITERAL.finditer(line)]
            if hits:
                problems.append(
                    f"{path.name}:{number}: unsourced numeric literal(s) {hits} — "
                    "use a generated table/macro, or mark a definitional constant"
                )
    return problems


def check(paper: Path, results: Path) -> list[str]:
    """All §12.7 problems under ``paper`` (empty list means clean)."""
    if not paper.is_dir():
        return []
    tables = paper / "tables"
    return _check_tables(tables, results) + _check_prose(paper, tables)


def main(argv: list[str] | None = None) -> int:
    """CLI: print problems, exit 1 if any."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paper", type=Path, default=REPO / "paper")
    parser.add_argument("--results", type=Path, default=REPO / "results")
    args = parser.parse_args(argv)
    problems = check(args.paper, args.results)
    for problem in problems:
        print(problem)
    print(f"{len(problems)} unsourced-number problem(s) in {args.paper}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
