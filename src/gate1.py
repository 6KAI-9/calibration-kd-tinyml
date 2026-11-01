"""Gate 1 decision (ROADMAP §15): a pipeline sanity gate, read from results files only.

The floor is the only accuracy threshold, and it is not a reproduction claim: the reference
figures are on a different test set (DECISIONS.md 2026-10-29, Gate 1 anchor). Size is decimal
KB, the stricter reading of "325 KB", so a pass holds under either convention.

Wake Vision validation accuracy is recorded, never gated: its value cannot fail the gate, only
its absence can. It sits beside the floor because together they separate a domain gap
(validation healthy, VWW low) from a pipeline bug (both low). ``wv_test`` is sealed until P5
(DECISIONS.md 2026-11-01).

Usage (inside WSL, from the repo root, after ``source scripts/env.sh``):
    python -m src.gate1 [--seed 1] [--results results]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from src.results import RunResult, load_result

REPO = Path(__file__).resolve().parents[1]
VWW_SPLIT = "vww_test"
VALIDATION_SPLIT = "wv_validation"
ACCURACY_FLOOR = 0.80
MAX_INT8_DROP = 0.015
MAX_SIZE_KB = 325.0


@dataclass(frozen=True)
class Check:
    """One row of the Gate 1 table."""

    name: str
    passed: bool
    detail: str


def _require_comparable(fp32: RunResult, int8: RunResult) -> None:
    """Refuse to decide on a pair that is not one model measured twice on VWW test."""
    if fp32.provenance.precision != "fp32" or int8.provenance.precision != "int8":
        raise ValueError(
            "expected an fp32 result then an int8 result, got "
            f"{fp32.provenance.precision} and {int8.provenance.precision}"
        )
    for result in (fp32, int8):
        if result.eval.split != VWW_SPLIT:
            raise ValueError(f"Gate 1 needs {VWW_SPLIT}, got {result.eval.split}")
    if fp32.provenance.cell != int8.provenance.cell:
        raise ValueError(
            f"cell differs: {fp32.provenance.cell} vs {int8.provenance.cell}"
        )
    if fp32.provenance.seed != int8.provenance.seed:
        raise ValueError(
            f"seed differs: {fp32.provenance.seed} vs {int8.provenance.seed}"
        )
    if fp32.eval.n != int8.eval.n:
        raise ValueError(f"n differs: {fp32.eval.n} vs {int8.eval.n}")


def check_gate1(fp32: RunResult, int8: RunResult) -> list[Check]:
    """The floor, INT8-drop and size checks for one baseline model."""
    _require_comparable(fp32, int8)
    accuracy = fp32.metrics.accuracy
    drop = accuracy - int8.metrics.accuracy
    size = int8.metrics.size_kb
    return [
        Check(
            "floor",
            accuracy >= ACCURACY_FLOOR,
            f"fp32 accuracy {accuracy:.4f}, floor {ACCURACY_FLOOR}",
        ),
        Check(
            "int8_drop",
            drop < MAX_INT8_DROP,
            f"fp32 - int8 = {drop:.4f}, limit < {MAX_INT8_DROP}",
        ),
        Check(
            "size",
            size is not None and size <= MAX_SIZE_KB,
            f"int8 size {size} KB, limit {MAX_SIZE_KB}",
        ),
    ]


def _validation_line(results: Path, stem: str, fp32: RunResult) -> str | None:
    """The recorded Wake Vision validation accuracies, or ``None`` if not yet recorded."""
    names = (f"{stem}_fp32", f"{stem}_int8_cleanrep")
    paths = [results / f"{name}_{VALIDATION_SPLIT}.json" for name in names]
    if not all(path.is_file() for path in paths):
        return None
    recorded = [load_result(path) for path in paths]
    for result in recorded:
        if result.provenance.seed != fp32.provenance.seed:
            raise ValueError(
                f"seed differs: {result.provenance.seed} vs {fp32.provenance.seed}"
            )
        if result.eval.split != VALIDATION_SPLIT:
            raise ValueError(f"expected {VALIDATION_SPLIT}, got {result.eval.split}")
    accuracy = [result.metrics.accuracy for result in recorded]
    return (
        f"RECORDED {VALIDATION_SPLIT} N = {recorded[0].eval.n}: fp32 accuracy "
        f"{accuracy[0]:.4f}, int8 accuracy {accuracy[1]:.4f} (not gated)"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI: exit 0 only if every Gate 1 check passes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--results", type=Path, default=REPO / "results")
    args = parser.parse_args(argv)
    stem = f"baseline_s{args.seed}"
    fp32 = load_result(args.results / f"{stem}_fp32_{VWW_SPLIT}.json")
    int8 = load_result(args.results / f"{stem}_int8_cleanrep_{VWW_SPLIT}.json")
    checks = check_gate1(fp32, int8)
    validation = _validation_line(args.results, stem, fp32)
    checks.append(
        Check(
            "wv_validation_recorded",
            validation is not None,
            f"results for {VALIDATION_SPLIT}",
        )
    )
    print(f"Gate 1 on {VWW_SPLIT}, N = {fp32.eval.n}")
    for check in checks:
        print(f"{'PASS' if check.passed else 'FAIL'} {check.name}: {check.detail}")
    if validation is not None:
        print(validation)
    return 0 if all(check.passed for check in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
