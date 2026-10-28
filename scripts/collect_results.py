"""Emit Tables 1-3 from results/*.json — the only way numbers enter docs/ and paper/ (§12.7).

* Table 1 — per cell x precision x rep on clean ``wv_test``: mean ± std over seeds, with
  NLL clip counts beside NLL (clipping is asymmetric across artifacts; DECISIONS.md).
* Table 2 — ``full_int8 − boundary_int8`` (cleanrep), paired by seed: the cost of
  quantizing the evidential head (§11.2).
* Table 3 — ``boundary_int8``: ``shiftrep − cleanrep`` per eval split, paired by seed.
  Shift axes are separate rows and are never pooled (§12.4).

Every table title carries N. A delta whose |mean| does not exceed its seed std, or that
rests on one seed, is labelled inconclusive (§12.5). A seed present for one side of a pair
and missing from the other raises — it is never silently dropped.

Usage:
    python scripts/collect_results.py [--results results] [--out paper/tables]
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.results import RunResult, load_result

REPO = Path(__file__).resolve().parents[1]
CLEAN_SPLIT = "wv_test"
Getter = Callable[[RunResult], float]

METRICS: dict[str, Getter] = {
    "ECE top-label ew15": lambda r: r.metrics.ece["top_label_ew15"],
    "ECE top-label adaptive15": lambda r: r.metrics.ece["top_label_adaptive15"],
    "ECE positive-class ew15": lambda r: r.metrics.ece["positive_class_ew15"],
    "NLL": lambda r: r.metrics.nll,
    "Brier": lambda r: r.metrics.brier,
}


@dataclass(frozen=True)
class Table:
    """A rendered-ready table: every cell already a string."""

    stem: str
    title: str
    header: list[str]
    rows: list[list[str]]


def load_results(directory: Path) -> list[RunResult]:
    """Load and validate every results file; two files for one artifact is an error."""
    results: list[RunResult] = []
    seen: dict[tuple[object, ...], Path] = {}
    for path in sorted(directory.glob("*.json")):
        result = load_result(path)
        p, e = result.provenance, result.eval
        key = (p.cell, p.seed, p.precision, p.rep, e.split, e.baseline)
        if key in seen:
            raise ValueError(
                f"duplicate results for {key}: {seen[key].name} and {path.name}"
            )
        seen[key] = path
        results.append(result)
    return results


def _summary(values: Sequence[float], digits: int = 4) -> str:
    mean = float(np.mean(values))
    if len(values) < 2:
        return f"{mean:.{digits}f} (1 seed)"
    return f"{mean:.{digits}f} ± {float(np.std(values, ddof=1)):.{digits}f}"


def _delta(values: Sequence[float]) -> str:
    mean = float(np.mean(values))
    if len(values) < 2:
        return f"{mean:.4f} (inconclusive: 1 seed)"
    std = float(np.std(values, ddof=1))
    text = f"{mean:.4f} ± {std:.4f}"
    return text if abs(mean) > std else f"{text} (inconclusive)"


def _n_label(results: Sequence[RunResult]) -> str:
    return "N = " + ", ".join(str(n) for n in sorted({r.eval.n for r in results}))


def _collapsed(rs: Sequence[RunResult]) -> str:
    """Collapse count where the artifact exposes evidence; '—' for softmax and full_int8."""
    counts = [float(r.metrics.evidence.n_collapsed) for r in rs if r.metrics.evidence]
    return _summary(counts, digits=1) if counts else "—"


def table1(results: Sequence[RunResult]) -> Table:
    """Clean-test metrics per cell x precision x rep, mean ± std over seeds."""
    clean = [
        r for r in results if r.eval.split == CLEAN_SPLIT and r.eval.baseline == "none"
    ]
    groups: dict[tuple[str, str, str], list[RunResult]] = defaultdict(list)
    for r in clean:
        p = r.provenance
        groups[(p.cell, p.precision, p.rep or "—")].append(r)
    header = [
        "Cell",
        "Precision",
        "Rep",
        "Accuracy",
        *METRICS,
        "NLL clipped",
        "Ties p=0.5",
        "Collapsed S≈2",
        "AURC",
        "Seeds",
    ]
    rows = []
    for key in sorted(groups):
        rs = groups[key]
        rows.append(
            [
                *key,
                _summary([r.metrics.accuracy for r in rs]),
                *(_summary([get(r) for r in rs]) for get in METRICS.values()),
                _summary([float(r.metrics.nll_clipped) for r in rs], digits=1),
                _summary([float(r.metrics.n_ties) for r in rs], digits=1),
                _collapsed(rs),
                _summary([r.metrics.aurc for r in rs]),
                str(len(rs)),
            ]
        )
    title = f"Table 1 — clean {CLEAN_SPLIT} metrics, mean ± std over seeds ({_n_label(clean)})"
    return Table("table1", title, header, rows)


def _paired(
    a: Sequence[RunResult], b: Sequence[RunResult], what: str
) -> list[tuple[RunResult, RunResult]]:
    by_seed_a = {r.provenance.seed: r for r in a}
    by_seed_b = {r.provenance.seed: r for r in b}
    if set(by_seed_a) != set(by_seed_b):
        raise ValueError(
            f"{what}: seeds do not pair: {sorted(by_seed_a)} vs {sorted(by_seed_b)}"
        )
    return [(by_seed_a[s], by_seed_b[s]) for s in sorted(by_seed_a)]


def _delta_row(pairs: list[tuple[RunResult, RunResult]]) -> list[str]:
    return [_delta([get(x) - get(y) for x, y in pairs]) for get in METRICS.values()]


def table2(results: Sequence[RunResult]) -> Table:
    """full_int8 − boundary_int8 (cleanrep, clean test), paired by seed, per cell."""
    pool = [
        r
        for r in results
        if r.eval.split == CLEAN_SPLIT
        and r.eval.baseline == "none"
        and r.provenance.rep == "cleanrep"
    ]
    rows = []
    for cell in sorted({r.provenance.cell for r in pool}):
        full = [
            r
            for r in pool
            if r.provenance.cell == cell and r.provenance.precision == "full_int8"
        ]
        boundary = [
            r
            for r in pool
            if r.provenance.cell == cell and r.provenance.precision == "boundary_int8"
        ]
        pairs = _paired(full, boundary, f"{cell} full_int8 vs boundary_int8")
        rows.append([cell, *_delta_row(pairs), str(len(pairs))])
    header = ["Cell", *(f"Δ {name}" for name in METRICS), "Seeds"]
    title = f"Table 2 — full_int8 − boundary_int8, cleanrep, paired by seed ({_n_label(pool)})"
    return Table("table2", title, header, rows)


def table3(results: Sequence[RunResult]) -> Table:
    """boundary_int8 shiftrep − cleanrep per cell and eval split, paired by seed."""
    pool = [
        r
        for r in results
        if r.provenance.precision == "boundary_int8" and r.eval.baseline == "none"
    ]
    rows = []
    for cell, split in sorted({(r.provenance.cell, r.eval.split) for r in pool}):
        here = [r for r in pool if r.provenance.cell == cell and r.eval.split == split]
        shift = [r for r in here if r.provenance.rep == "shiftrep"]
        clean = [r for r in here if r.provenance.rep == "cleanrep"]
        pairs = _paired(shift, clean, f"{cell} {split} shiftrep vs cleanrep")
        rows.append(
            [cell, split, str(here[0].eval.n), *_delta_row(pairs), str(len(pairs))]
        )
    header = ["Cell", "Eval split", "N", *(f"Δ {name}" for name in METRICS), "Seeds"]
    title = "Table 3 — boundary_int8, shiftrep − cleanrep, per eval split (axes never pooled)"
    return Table("table3", title, header, rows)


def render_markdown(table: Table) -> str:
    """GitHub-flavoured Markdown, title in bold."""
    lines = [f"**{table.title}**", "", "| " + " | ".join(table.header) + " |"]
    lines.append("|" + "---|" * len(table.header))
    lines += ["| " + " | ".join(row) + " |" for row in table.rows]
    return "\n".join(lines) + "\n"


def _tex(text: str) -> str:
    return (
        text.replace("±", "$\\pm$")
        .replace("Δ", "$\\Delta$")
        .replace("−", "$-$")
        .replace("—", "--")
        .replace("_", "\\_")
    )


def render_latex(table: Table) -> str:
    """A bare ``tabular`` with the title as a comment, for \\input into the paper."""
    lines = [
        f"% {_tex(table.title)}",
        "\\begin{tabular}{" + "l" * len(table.header) + "}",
        " & ".join(_tex(h) for h in table.header) + " \\\\",
        "\\hline",
        *(" & ".join(_tex(c) for c in row) + " \\\\" for row in table.rows),
        "\\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI: read results, write tableN.md and tableN.tex for N = 1..3."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=REPO / "results")
    parser.add_argument("--out", type=Path, default=REPO / "paper" / "tables")
    args = parser.parse_args(argv)
    results = load_results(args.results)
    args.out.mkdir(parents=True, exist_ok=True)
    for table in (table1(results), table2(results), table3(results)):
        (args.out / f"{table.stem}.md").write_text(
            render_markdown(table), encoding="utf-8"
        )
        (args.out / f"{table.stem}.tex").write_text(
            render_latex(table), encoding="utf-8"
        )
        print(f"wrote {table.stem}: {len(table.rows)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
