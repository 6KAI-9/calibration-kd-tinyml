"""The results-file schema, defined once (ROADMAP §8.1 provenance + §12.1 metrics).

One JSON per (artifact x eval split x baseline). Everything that enters a table in
``docs/`` or ``paper/`` comes from these files through ``scripts/collect_results.py``
(§12.7). A record without a git commit SHA is not a result and is rejected.

``nll_clipped`` and ``n_ties`` are mandatory: NLL clipping is asymmetric across artifacts,
and exact ``p == 0.5`` ties (sent to "no person" by argmax) measure how often the evidential
head sits at zero evidence (DECISIONS.md). Both travel with every result.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

CELLS = (
    "baseline",
    "teacher_a",
    "teacher_b",
    "c1",
    "c2",
    "c3",
    "c4",
)  # first two sit outside the grid
PRECISIONS = ("fp32", "int8", "full_int8", "boundary_int8")  # int8: softmax baseline
REPS = ("cleanrep", "shiftrep")
BASELINES = ("none", "temperature_scaling", "mc_dropout")
ECE_KEYS = tuple(
    f"{form}_{scheme}"
    for form in ("top_label", "positive_class")
    for scheme in ("ew10", "ew15", "ew20", "adaptive15")
)
UNIT_METRICS = ("accuracy", "f1", "brier", "aurc", "excess_aurc")
EVIDENTIAL_CELLS = ("c2", "c4")  # §10: evidential student head
EVIDENCE_PRECISIONS = ("fp32", "boundary_int8")  # full_int8 outputs p-hat, not evidence
_SPLIT_RE = re.compile(r"^(wv_validation|wv_test|wv_test_[a-z]+_[a-z_]+|vww_test)$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Provenance:
    """§8.1: which artifact produced the numbers, from which code and data."""

    cell: str
    seed: int
    precision: str
    rep: str | None
    manifest_sha256: str
    git_commit: str
    tf_version: str
    timestamp: str


@dataclass(frozen=True)
class Evaluation:
    """Which split was scored, how many samples, and which post-hoc baseline (if any)."""

    split: str
    n: int
    baseline: str


@dataclass(frozen=True)
class StrengthPercentiles:
    """P10 / P50 / P90 of Dirichlet strength S over correct or incorrect predictions."""

    p10: float
    p50: float
    p90: float


@dataclass(frozen=True)
class EvidenceSummary:
    """Gate 3 collapse instrumentation (``src.metrics.evidence``); evidential FP32 and
    boundary_int8 only. A group with no samples is ``None``."""

    n_collapsed: int
    strength_correct: StrengthPercentiles | None
    strength_incorrect: StrengthPercentiles | None


@dataclass(frozen=True)
class Metrics:
    """§12.1 metrics. ``ece`` holds every variant from ``src.metrics.ece.ece_report``."""

    accuracy: float
    f1: float
    ece: dict[str, float]
    nll: float
    nll_clipped: int
    n_ties: int
    evidence: EvidenceSummary | None
    brier: float
    aurc: float
    excess_aurc: float
    size_kb: float | None
    arena_kb: float | None


@dataclass(frozen=True)
class RunResult:
    """One results file."""

    provenance: Provenance
    eval: Evaluation
    metrics: Metrics


def _fail(field: str, why: str) -> ValueError:
    return ValueError(f"{field}: {why}")


def _require(section: dict[str, Any], key: str, where: str) -> Any:
    if key not in section:
        raise _fail(f"{where}.{key}", "missing")
    return section[key]


def _finite(value: Any, field: str, lo: float, hi: float) -> float:
    if (
        not isinstance(value, int | float)
        or isinstance(value, bool)
        or not math.isfinite(value)
    ):
        raise _fail(field, f"must be a finite number, got {value!r}")
    if not lo <= value <= hi:
        raise _fail(field, f"must lie in [{lo}, {hi}], got {value}")
    return float(value)


def _parse_provenance(raw: dict[str, Any]) -> Provenance:
    p = {k: _require(raw, k, "provenance") for k in Provenance.__dataclass_fields__}
    if p["cell"] not in CELLS:
        raise _fail("cell", f"must be one of {CELLS}")
    if not isinstance(p["seed"], int) or isinstance(p["seed"], bool):
        raise _fail("seed", "must be an integer")
    if p["precision"] not in PRECISIONS:
        raise _fail("precision", f"must be one of {PRECISIONS}")
    if p["precision"] == "fp32" and p["rep"] is not None:
        raise _fail("rep", "fp32 results have no representative dataset")
    if p["precision"] != "fp32" and p["rep"] not in REPS:
        raise _fail("rep", f"int8 results need rep in {REPS}")
    if not isinstance(p["git_commit"], str) or not _HEX40.match(p["git_commit"]):
        raise _fail(
            "git_commit", "a result without a 40-hex commit SHA is not a result"
        )
    if not isinstance(p["manifest_sha256"], str) or not _HEX64.match(
        p["manifest_sha256"]
    ):
        raise _fail("manifest_sha256", "must be 64 lowercase hex characters")
    return Provenance(**p)


def _parse_eval(raw: dict[str, Any]) -> Evaluation:
    e = {k: _require(raw, k, "eval") for k in Evaluation.__dataclass_fields__}
    if not isinstance(e["split"], str) or not _SPLIT_RE.match(e["split"]):
        raise _fail("split", f"unknown eval split {e['split']!r}")
    if not isinstance(e["n"], int) or e["n"] < 1:
        raise _fail("n", "must be a positive integer")
    if e["baseline"] not in BASELINES:
        raise _fail("baseline", f"must be one of {BASELINES}")
    return Evaluation(**e)


def _count(value: Any, field: str, n: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= n:
        raise _fail(field, f"must be an integer in [0, n={n}]")
    return value


def _parse_percentiles(raw: Any, field: str) -> StrengthPercentiles | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != {"p10", "p50", "p90"}:
        raise _fail(field, "must hold exactly p10, p50, p90")
    p = {
        k: _finite(raw[k], f"{field}.{k}", 2.0, math.inf) for k in ("p10", "p50", "p90")
    }
    if not p["p10"] <= p["p50"] <= p["p90"]:
        raise _fail(field, "percentiles must be ordered p10 <= p50 <= p90")
    return StrengthPercentiles(**p)


def _parse_evidence(raw: Any, provenance: Provenance, n: int) -> EvidenceSummary | None:
    has_evidence = (
        provenance.cell in EVIDENTIAL_CELLS
        and provenance.precision in EVIDENCE_PRECISIONS
    )
    if not has_evidence:
        if raw is not None:
            raise _fail(
                "evidence", "must be null: softmax cells and full_int8 have no evidence"
            )
        return None
    if not isinstance(raw, dict):
        raise _fail("evidence", "required for evidential FP32 / boundary_int8 results")
    keys = ("n_collapsed", "strength_correct", "strength_incorrect")
    e = {k: _require(raw, k, "evidence") for k in keys}
    return EvidenceSummary(
        n_collapsed=_count(e["n_collapsed"], "n_collapsed", n),
        strength_correct=_parse_percentiles(e["strength_correct"], "strength_correct"),
        strength_incorrect=_parse_percentiles(
            e["strength_incorrect"], "strength_incorrect"
        ),
    )


def _parse_metrics(raw: dict[str, Any], n: int, provenance: Provenance) -> Metrics:
    m = {k: _require(raw, k, "metrics") for k in Metrics.__dataclass_fields__}
    for key in UNIT_METRICS:
        m[key] = _finite(m[key], key, 0.0, 1.0)
    m["nll"] = _finite(m["nll"], "nll", 0.0, math.inf)
    if not isinstance(m["ece"], dict) or set(m["ece"]) != set(ECE_KEYS):
        raise _fail("ece", f"must hold exactly {ECE_KEYS}")
    m["ece"] = {k: _finite(v, f"ece.{k}", 0.0, 1.0) for k, v in m["ece"].items()}
    for key in ("nll_clipped", "n_ties"):
        m[key] = _count(m[key], key, n)
    m["evidence"] = _parse_evidence(m["evidence"], provenance, n)
    for key in ("size_kb", "arena_kb"):
        if m[key] is not None:
            m[key] = _finite(m[key], key, 0.0, math.inf)
    return Metrics(**m)


def parse_result(raw: dict[str, Any]) -> RunResult:
    """Validate a decoded results JSON and return it as a ``RunResult``."""
    evaluation = _parse_eval(_require(raw, "eval", "result"))
    provenance = _parse_provenance(_require(raw, "provenance", "result"))
    return RunResult(
        provenance=provenance,
        eval=evaluation,
        metrics=_parse_metrics(
            _require(raw, "metrics", "result"), evaluation.n, provenance
        ),
    )


def load_result(path: Path) -> RunResult:
    """Read and validate one results file."""
    return parse_result(json.loads(path.read_text(encoding="utf-8")))


def result_to_dict(result: RunResult) -> dict[str, Any]:
    """The JSON-ready form of ``result`` (inverse of ``parse_result``)."""
    return asdict(result)
