"""Every number the report and paper print, loaded from results/ and cross-checked (§12.7).

``build_context()`` returns a nested dict that ``scripts/build_report.py`` resolves
``{{dotted.path|format}}`` placeholders against. Sources, all read-only:

* ``results/*.json`` — the evaluated artifacts (``r``);
* ``results/diagnostics/*.json`` — the analysis, Gate 1, noise floor, cache mismatch and demo
  model table (``a``, ``g1``, ``nf``, ``cm``, ``dm``);
* ``artifacts/*.history.json`` and ``artifacts/demo/latency.json`` — training logs and latency.

The analysis is recomputed from saved predictions, so it is checked against ``results/*.json``
for every artifact and split; any disagreement raises before anything is rendered.
"""

from __future__ import annotations

import json
import statistics
import subprocess
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
DIAG = RES / "diagnostics"
ART = REPO / "artifacts"
SPLIT = {"val": "wv_validation", "vww": "vww_test"}
TOL = 5e-4
METRICS = ("acc", "f1", "nll", "brier", "aurc", "eaurc", "ece_tl", "ece_pc")

# (artifact, display label, seed, precision)
MODELS = [
    ("teacher_a_s1_fp32", "Teacher A — ResNet-50, CE", 1, "FP32"),
    ("teacher_a_s2_fp32", "Teacher A — ResNet-50, CE", 2, "FP32"),
    ("teacher_b_s1_fp32", "Teacher B — ResNet-50, focal", 1, "FP32"),
    ("teacher_b_s2_fp32", "Teacher B — ResNet-50, focal", 2, "FP32"),
    ("baseline_s1_fp32", "Student, no KD (baseline)", 1, "FP32"),
    ("baseline_s1_int8_cleanrep", "Student, no KD (baseline)", 1, "INT8"),
    ("c1_s1_fp32", "C1 — KD from Teacher A", 1, "FP32"),
    ("c1_s1_int8_cleanrep", "C1 — KD from Teacher A", 1, "INT8"),
    ("c1_s2_fp32", "C1 — KD from Teacher A", 2, "FP32"),
    ("c1_s2_int8_cleanrep", "C1 — KD from Teacher A", 2, "INT8"),
    ("c3_s1_fp32", "C3 — KD from Teacher B", 1, "FP32"),
    ("c3_s1_int8_cleanrep", "C3 — KD from Teacher B", 1, "INT8"),
    ("c3_s2_fp32", "C3 — KD from Teacher B", 2, "FP32"),
    ("c3_s2_int8_cleanrep", "C3 — KD from Teacher B", 2, "INT8"),
]
STUDENTS = ["baseline_s1", "c1_s1", "c1_s2", "c3_s1", "c3_s2"]


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _flatten(m: dict[str, Any], n: int) -> dict[str, Any]:
    out = {
        "n": n,
        "acc": m["accuracy"],
        "f1": m["f1"],
        "nll": m["nll"],
        "nll_clipped": m["nll_clipped"],
        "brier": m["brier"],
        "aurc": m["aurc"],
        "eaurc": m["excess_aurc"],
        "size_kb": m["size_kb"],
        "arena_kb": m["arena_kb"],
        "ece_tl": m["ece"]["top_label_adaptive15"],
        "ece_pc": m["ece"]["positive_class_adaptive15"],
    }
    for form, short in (("top_label", "tl"), ("positive_class", "pc")):
        for b in (10, 15, 20):
            out[f"ece_{short}_ew{b}"] = m["ece"][f"{form}_ew{b}"]
    return out


def load_results() -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, str]]:
    r: dict[str, dict[str, dict[str, Any]]] = {}
    commits: dict[str, str] = {}
    for art, *_ in MODELS:
        r[art] = {}
        for short, split in SPLIT.items():
            d = _json(RES / f"{art}_{split}.json")
            r[art][short] = _flatten(d["metrics"], d["eval"]["n"])
            commits[art] = d["provenance"]["git_commit"][:7]
    return r, commits


def cross_check(r: dict[str, Any], a: dict[str, Any]) -> tuple[int, float]:
    """Analysis (recomputed from saved float32 predictions) against results/*.json.

    Accuracy and N must match exactly. ECE, NLL and Brier may differ by float rounding
    between the evaluator's in-memory outputs and the float32 ``.npz``; the tolerance is
    ``TOL`` and the largest discrepancy is returned so the report prints it.
    """
    checked, worst = 0, 0.0
    for art, *_ in MODELS:
        for short, split in SPLIT.items():
            mine, theirs = a["overall"][art][split], r[art][short]
            if (
                mine["n"] != theirs["n"]
                or abs(mine["accuracy"] - theirs["acc"]) > 1e-12
            ):
                raise ValueError(f"{art} {split}: n or accuracy mismatch")
            for k_a, k_r in (
                ("ece_tl", "ece_tl"),
                ("ece_pc", "ece_pc"),
                ("nll", "nll"),
                ("brier", "brier"),
            ):
                gap = abs(mine[k_a] - theirs[k_r])
                if gap > TOL:
                    raise ValueError(
                        f"{art} {split} {k_a}: analysis {mine[k_a]} != "
                        f"results {theirs[k_r]}"
                    )
                worst = max(worst, gap)
                checked += 1
    return checked, worst


def _diff(r: dict[str, Any], x: str, y: str) -> dict[str, dict[str, float]]:
    return {s: {k: r[x][s][k] - r[y][s][k] for k in METRICS} for s in SPLIT}


def derived(r: dict[str, Any]) -> dict[str, Any]:
    d: dict[str, Any] = {"q": {}, "kd": {}, "t": {}, "tf": {}, "tb": {}, "m": {}}
    for st in STUDENTS:
        d["q"][st] = _diff(r, f"{st}_int8_cleanrep", f"{st}_fp32")
    for c in ("c1", "c3"):
        d["kd"][c] = _diff(r, f"{c}_s1_int8_cleanrep", "baseline_s1_int8_cleanrep")
    for s in (1, 2):
        d["t"][f"s{s}"] = _diff(r, f"c3_s{s}_int8_cleanrep", f"c1_s{s}_int8_cleanrep")
        d["tf"][f"s{s}"] = _diff(r, f"c3_s{s}_fp32", f"c1_s{s}_fp32")
        d["tb"][f"s{s}"] = _diff(r, f"teacher_b_s{s}_fp32", f"teacher_a_s{s}_fp32")
    groups = {
        "ta": "teacher_a_s{s}_fp32",
        "tb": "teacher_b_s{s}_fp32",
        "c1fp": "c1_s{s}_fp32",
        "c1q": "c1_s{s}_int8_cleanrep",
        "c3fp": "c3_s{s}_fp32",
        "c3q": "c3_s{s}_int8_cleanrep",
    }
    for g, pattern in groups.items():
        d["m"][g] = {}
        for s_ in SPLIT:
            d["m"][g][s_] = {}
            for k in METRICS:
                vals = [r[pattern.format(s=s)][s_][k] for s in (1, 2)]
                d["m"][g][s_][k] = {
                    "mean": statistics.fmean(vals),
                    "lo": min(vals),
                    "hi": max(vals),
                    "half": (max(vals) - min(vals)) / 2,
                }
    return d


def histories() -> dict[str, Any]:
    h: dict[str, Any] = {}
    for obj in ("a", "b"):
        for s in (1, 2):
            d = _json(ART / f"teacher_{obj}_s{s}_fp32.history.json")
            sel = d["selected_epoch"]
            ep = d["epochs"][sel]
            secs = [e["seconds"] for e in d["epochs"]]
            h[f"t{obj}{s}"] = {
                "selected": sel + 1,
                "epochs": len(d["epochs"]),
                "frame_acc": ep["val_accuracy"],
                "frame_ece": ep.get("val_ece"),
                "train_min": sum(secs) / 60,
                "epoch_s": statistics.fmean(secs),
                "best_ece": min((e.get("val_ece") or 9) for e in d["epochs"]),
            }
    a1 = _json(ART / "teacher_a_s1_fp32.history.json")["provenance"]["config"]
    c1 = _json(ART / "c1_s1_fp32.history.json")["provenance"]
    h["teacher_cfg"], h["student_cfg"], h["kd"] = a1, c1["config"], c1["kd"]
    h["student_epochs"] = sum(st["epochs"] for st in c1["config"]["stages"])
    b1 = _json(ART / "teacher_b_s1_fp32.history.json")
    floor = (
        _json(ART / "teacher_a_s1_fp32.history.json")["epochs"][
            _json(ART / "teacher_a_s1_fp32.history.json")["selected_epoch"]
        ]["val_accuracy"]
        - 0.01
    )
    eligible = [e for e in b1["epochs"] if e["val_accuracy"] >= floor]
    best = min(b1["epochs"], key=lambda e: e["val_ece"])
    h["b1_floor"], h["b1_best_epoch"] = floor, best["epoch"] + 1
    h["b1_best_ece"], h["b1_best_acc"] = best["val_ece"], best["val_accuracy"]
    h["b1_best_shortfall"] = floor - best["val_accuracy"]
    h["b1_eligible"] = len(eligible)
    return h


def git_head() -> dict[str, str]:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()

    return {
        "sha": run("rev-parse", "--short", "HEAD"),
        "commits": run("rev-list", "--count", "HEAD"),
        "first": run("log", "--reverse", "--format=%cs").splitlines()[0],
        "last": run("log", "-1", "--format=%cs"),
        "tests": str(
            sum(
                p.read_text(encoding="utf-8").count("\ndef test_")
                for p in (REPO / "tests").glob("test_*.py")
            )
        ),
        "test_modules": str(len(list((REPO / "tests").glob("test_*.py")))),
        "adrs": str(
            sum(
                1
                for line in (REPO / "docs" / "DECISIONS.md")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.startswith("## 20")
            )
        ),
    }


def build_context() -> dict[str, Any]:
    r, commits = load_results()
    a = _json(DIAG / "report_analysis.json")
    checked, worst = cross_check(r, a)
    vww = _json(REPO / "manifests" / "vww_minival_v1.json")
    dm = {m["key"]: m for m in _json(DIAG / "demo_model_table.json")["models"]}
    ctx: dict[str, Any] = {
        "r": r,
        "a": a,
        "d": derived(r),
        "h": histories(),
        "git": git_head(),
        "commits": commits,
        "checked": checked,
        "worst": worst,
        "dm": dm,
        "g1": _json(DIAG / "baseline_s1_fp32_gate1_diagnostics.json"),
        "nf": _json(DIAG / "gate2_ece_noise_floor.json"),
        "cm": {
            t: _json(DIAG / f"cache_mismatch_{t}.json")
            for t in (
                "teacher_a_s1_fp32",
                "teacher_a_s2_fp32",
                "teacher_b_s1_fp32",
                "teacher_b_s2_fp32",
            )
        },
        "lat": _json(ART / "demo" / "latency.json"),
        "thr": _json(ART / "throughput.json"),
        "count": {
            "vww_n": vww["n"],
            "minival": vww["n_minival"],
            "vww_excluded": len(vww["excluded_frame_overlap"]),
            "train": a["provenance"]
            and _json(DIAG / "baseline_s1_fp32_gate1_diagnostics.json")[
                "training_frame"
            ]["n"],
        },
    }
    ctx["count"]["val"] = a["slice_n"]["full"]
    return ctx
