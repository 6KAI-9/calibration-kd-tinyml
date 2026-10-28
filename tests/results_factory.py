"""Synthetic results JSON for testing the results schema and the table collector."""

from __future__ import annotations

from typing import Any

ECE_KEYS = [
    f"{form}_{scheme}"
    for form in ("top_label", "positive_class")
    for scheme in ("ew10", "ew15", "ew20", "adaptive15")
]


def make_result(
    *,
    cell: str = "c1",
    seed: int = 1,
    precision: str = "fp32",
    rep: str | None = None,
    split: str = "wv_test",
    n: int = 1000,
    baseline: str = "none",
    accuracy: float = 0.8,
    ece: float = 0.1,
    nll: float = 0.5,
    nll_clipped: int = 0,
    n_ties: int = 0,
    n_collapsed: int = 0,
    brier: float = 0.15,
    aurc: float = 0.1,
) -> dict[str, Any]:
    """A valid results record; every ECE variant gets the same value ``ece``."""
    return {
        "provenance": {
            "cell": cell,
            "seed": seed,
            "precision": precision,
            "rep": rep,
            "manifest_sha256": "a" * 64,
            "git_commit": "b" * 40,
            "tf_version": "2.21.0",
            "timestamp": "2026-10-28T12:00:00Z",
        },
        "eval": {"split": split, "n": n, "baseline": baseline},
        "metrics": {
            "accuracy": accuracy,
            "f1": accuracy,
            "ece": dict.fromkeys(ECE_KEYS, ece),
            "nll": nll,
            "nll_clipped": nll_clipped,
            "n_ties": n_ties,
            "evidence": (
                {
                    "n_collapsed": n_collapsed,
                    "strength_correct": {"p10": 2.0, "p50": 4.0, "p90": 9.0},
                    "strength_incorrect": {"p10": 2.0, "p50": 2.5, "p90": 4.0},
                }
                if cell in ("c2", "c4") and precision in ("fp32", "boundary_int8")
                else None
            ),
            "brier": brier,
            "aurc": aurc,
            "excess_aurc": aurc / 2,
            "size_kb": None if precision == "fp32" else 290.0,
            "arena_kb": None if precision == "fp32" else 100.0,
        },
    }
