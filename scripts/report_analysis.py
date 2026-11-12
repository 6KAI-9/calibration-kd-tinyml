"""Post-hoc analysis for the project report and paper — a diagnostic, not a gate input.

Reads the evaluators' saved per-image predictions (``artifacts/*_predictions.npz``) and the
locked manifest, computes only with the tested ``src.metrics`` functions, and writes
``results/diagnostics/report_analysis.json``. That file lives outside the ``results/*.json``
glob behind the paper's tables, so it can never leak into Tables 1-3.

What it adds beyond ``results/*.json``:

* mean top-label confidence and the confidence-minus-accuracy gap per artifact;
* Wake Vision **validation** slices (in-definition frame, distance tags, lighting). The sealed
  ``wv_test`` is never read;
* FP32 -> INT8 decision agreement per student;
* paired bootstrap intervals for same-seed differences (C3 - C1, KD - baseline);
* temperature scaling (ROADMAP §12.3) fitted on the in-definition frame, scored on VWW test.

Usage (numpy only, no TensorFlow):
    python scripts/report_analysis.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.metrics.baselines import fit_temperature, temperature_scaled_prob
from src.metrics.ece import ece_adaptive, ece_equal_width, ece_report, top_label
from src.metrics.proper_scores import brier, nll

ARTIFACTS = REPO / "artifacts"
MANIFEST = REPO / "manifests" / "splits_v1.json"
TEACHER_REPORT = REPO / "results" / "diagnostics" / "teacher_a_s1_fp32_report.json"
OUT = REPO / "results" / "diagnostics" / "report_analysis.json"
SPLITS = ("wv_validation", "vww_test")
TEACHERS = [f"teacher_{o}_s{s}_fp32" for o in ("a", "b") for s in (1, 2)]
STUDENTS = ["baseline_s1"] + [f"{c}_s{s}" for c in ("c1", "c3") for s in (1, 2)]
ARTS = TEACHERS + [f"{s}_{p}" for s in STUDENTS for p in ("fp32", "int8_cleanrep")]
PAIRS = {  # name: (a, b) -> statistic is a - b, same images, same seed
    "c3_vs_c1_s1_int8": ("c3_s1_int8_cleanrep", "c1_s1_int8_cleanrep"),
    "c3_vs_c1_s2_int8": ("c3_s2_int8_cleanrep", "c1_s2_int8_cleanrep"),
    "c3_vs_c1_s1_fp32": ("c3_s1_fp32", "c1_s1_fp32"),
    "c3_vs_c1_s2_fp32": ("c3_s2_fp32", "c1_s2_fp32"),
    "c1_vs_base_s1_int8": ("c1_s1_int8_cleanrep", "baseline_s1_int8_cleanrep"),
    "c3_vs_base_s1_int8": ("c3_s1_int8_cleanrep", "baseline_s1_int8_cleanrep"),
}
RESAMPLES = 1000
BOOT_SEED = 0
EPS = 1e-12  # the NLL clip of src.metrics.proper_scores
LOGIT_CLIP = 1e-7  # INT8 outputs reach exactly 0 or 1; logits need a finite value


def load(art: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """P(person) as float64 and labels for one artifact on one split."""
    z = np.load(ARTIFACTS / f"{art}_{split}_predictions.npz")
    return z["p_person"].astype(np.float64), z["labels"].astype(np.int64)


def scores(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Headline metrics for one slice."""
    conf, correct = top_label(p, y)
    ece = ece_report(p, y)
    loss = nll(p, y)
    return {
        "n": len(y),
        "accuracy": float(correct.mean()),
        "mean_p": float(p.mean()),
        "base_rate": float(y.mean()),
        "mean_conf": float(conf.mean()),
        "gap": float(conf.mean() - correct.mean()),
        "ece_tl": ece["top_label_adaptive15"],
        "ece_pc": ece["positive_class_adaptive15"],
        "nll": loss.value,
        "brier": brier(p, y),
        "p_min": float(p.min()),
        "p_max": float(p.max()),
        "frac_extreme": float(np.mean((p < 0.02) | (p > 0.98))),
    }


def distance_groups(
    tags: dict[str, np.ndarray], y: np.ndarray
) -> dict[str, np.ndarray]:
    """Same rule as ``src.data.frames.distance_groups`` (inlined: that module imports polars).

    ``validation_slices`` checks the resulting frame size against the recorded ``frame_n``.
    """
    stacked = np.stack([tags[k] == 1 for k in ("near", "medium_distance", "far")])
    if (stacked.sum(axis=0) > 1).any() or (stacked.any(axis=0) & (y != 1)).any():
        raise ValueError("distance tags violate the frame's assumptions")
    groups = dict(zip(("near", "medium_distance", "far"), stacked, strict=True))
    groups["untagged"] = (y == 1) & ~stacked.any(axis=0)
    return groups


def validation_slices(manifest: dict[str, Any]) -> dict[str, np.ndarray]:
    """Boolean masks over validation, in manifest order. Axes are never pooled (§12.4)."""
    cols = manifest["splits"]["validation"]["columns"]
    y = np.asarray(cols["person"])
    tags = {k: np.asarray(cols[k]) for k in ("near", "medium_distance", "far")}
    g = distance_groups(tags, y)
    frame = (y == 0) | g["near"] | g["medium_distance"]
    recorded = json.loads(TEACHER_REPORT.read_text(encoding="utf-8"))["provenance"][
        "frame_n"
    ]
    if int(frame.sum()) != recorded:
        raise ValueError(f"frame N {int(frame.sum())} != recorded {recorded}")
    return {
        "full": np.ones_like(y, dtype=bool),
        "frame": frame,
        "outside_frame": ~frame,
        "negatives": y == 0,
        "near": g["near"],
        "medium": g["medium_distance"],
        "far": g["far"],
        "untagged": g["untagged"],
        "dark": np.asarray(cols["dark"]) == 1,
        "normal_lighting": np.asarray(cols["normal_lighting"]) == 1,
        "bright": np.asarray(cols["bright"]) == 1,
    }


def per_sample_nll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    q = np.clip(np.where(y == 1, p, 1.0 - p), EPS, 1.0 - EPS)
    return -np.log(q)


def boot_stats(
    p: np.ndarray, y: np.ndarray, idx: np.ndarray, loss: np.ndarray
) -> dict[str, float]:
    pp, yy = p[idx], y[idx]
    conf, correct = top_label(pp, yy)
    return {
        "ece_tl": ece_adaptive(conf, correct, 15),
        "ece_pc_ew15": ece_equal_width(pp, yy, 15),
        "nll": float(loss[idx].mean()),
        "accuracy": float(correct.mean()),
    }


def paired_bootstrap(
    a: str, b: str, split: str, mask: np.ndarray | None = None
) -> dict[str, dict[str, float]]:
    """Percentile 95% interval of (a - b), resampling images jointly for both models."""
    pa, ya = load(a, split)
    pb, yb = load(b, split)
    if mask is not None:
        pa, ya, pb, yb = pa[mask], ya[mask], pb[mask], yb[mask]
    if not np.array_equal(ya, yb):
        raise ValueError(f"{a} and {b} disagree on {split} labels")
    la, lb = per_sample_nll(pa, ya), per_sample_nll(pb, yb)
    full = np.arange(len(ya))
    point_a, point_b = boot_stats(pa, ya, full, la), boot_stats(pb, yb, full, lb)
    rng = np.random.default_rng(BOOT_SEED)
    draws: dict[str, list[float]] = {k: [] for k in point_a}
    for _ in range(RESAMPLES):
        idx = rng.integers(0, len(ya), len(ya))
        sa, sb = boot_stats(pa, ya, idx, la), boot_stats(pb, yb, idx, lb)
        for k, values in draws.items():
            values.append(sa[k] - sb[k])
    out = {}
    for k, values in draws.items():
        lo, hi = np.percentile(values, [2.5, 97.5])
        out[k] = {
            "delta": point_a[k] - point_b[k],
            "lo": float(lo),
            "hi": float(hi),
            "excludes_zero": bool(lo > 0 or hi < 0),
        }
    return out


def to_logits(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, LOGIT_CLIP, 1.0 - LOGIT_CLIP)
    return np.stack([np.zeros_like(q), np.log(q) - np.log1p(-q)], axis=1)


def temperature(art: str, frame: np.ndarray) -> dict[str, Any]:
    """Fit T on the in-definition validation frame; score VWW test before and after."""
    pv, yv = load(art, "wv_validation")
    fit = fit_temperature(to_logits(pv[frame]), yv[frame])
    pt, yt = load(art, "vww_test")
    after = temperature_scaled_prob(to_logits(pt), fit.temperature)
    keep = ("accuracy", "ece_tl", "ece_pc", "nll", "brier", "gap")
    return {
        "temperature": fit.temperature,
        "converged": fit.converged,
        "fit_n": int(frame.sum()),
        "vww_before": {k: scores(pt, yt)[k] for k in keep},
        "vww_after": {k: scores(after, yt)[k] for k in keep},
    }


def int8_agreement(student: str, split: str) -> dict[str, float]:
    pf, yf = load(f"{student}_fp32", split)
    pq, yq = load(f"{student}_int8_cleanrep", split)
    if not np.array_equal(yf, yq):
        raise ValueError(f"{student} label mismatch on {split}")
    saturated = (pq == 0.0) | (pq == 1.0)
    wrong = (pq > 0.5).astype(np.int64) != yq
    return {
        "flip_rate": float(np.mean((pf > 0.5) != (pq > 0.5))),
        "mean_abs_dp": float(np.mean(np.abs(pf - pq))),
        "max_abs_dp": float(np.max(np.abs(pf - pq))),
        "saturated": int(np.sum(saturated)),
        "saturated_wrong": int(np.sum(saturated & wrong)),
        "saturated_wrong_nll": float(
            -np.log(EPS) * np.sum(saturated & wrong) / len(yq)
        ),
    }


def git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def main() -> int:
    manifest_bytes = MANIFEST.read_bytes()
    manifest = json.loads(manifest_bytes)
    masks = validation_slices(manifest)
    labels_manifest = np.asarray(manifest["splits"]["validation"]["columns"]["person"])
    out: dict[str, Any] = {
        "label": "POST-HOC DIAGNOSTIC for the report and paper; not a gate input",
        "provenance": {
            "git_commit": git_commit(),
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "script": "scripts/report_analysis.py",
            "bootstrap": {
                "resamples": RESAMPLES,
                "seed": BOOT_SEED,
                "interval": "percentile 95%",
            },
            "temperature_fit": "in-definition validation frame; logits from p clipped to "
            f"[{LOGIT_CLIP}, 1-{LOGIT_CLIP}]",
            "sealed_splits_read": [],
        },
        "slice_n": {k: int(v.sum()) for k, v in masks.items()},
        "overall": {},
        "slices": {},
        "int8_agreement": {},
        "paired_bootstrap": {},
        "temperature": {},
    }
    for art in ARTS:
        out["overall"][art] = {s: scores(*load(art, s)) for s in SPLITS}
        p, y = load(art, "wv_validation")
        if not np.array_equal(y, labels_manifest):
            raise ValueError(f"{art}: validation predictions are not in manifest order")
        out["slices"][art] = {k: scores(p[m], y[m]) for k, m in masks.items()}
        out["temperature"][art] = temperature(art, masks["frame"])
        print(f"scored {art}", flush=True)
    for student in STUDENTS:
        out["int8_agreement"][student] = {s: int8_agreement(student, s) for s in SPLITS}
    for name, (a, b) in PAIRS.items():
        out["paired_bootstrap"][name] = {s: paired_bootstrap(a, b, s) for s in SPLITS}
        out["paired_bootstrap"][name]["wv_validation_frame"] = paired_bootstrap(
            a, b, "wv_validation", masks["frame"]
        )
        out["paired_bootstrap"][name]["wv_validation_outside_frame"] = paired_bootstrap(
            a, b, "wv_validation", masks["outside_frame"]
        )
        print(f"bootstrapped {name}", flush=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
