"""Render the research paper and the project report to HTML and PDF (§12.7: no typed metric).

Templates in ``paper/templates/`` hold prose and ``{{dotted.path|format}}`` placeholders only.
Every value comes from ``report_context.build_context()``. Every directional statement the
prose makes is asserted in ``check_claims`` first, so a rerun that flips a sign fails the
build instead of printing a stale sentence.

Usage:
    python scripts/report_analysis.py   # once, after results change
    python scripts/report_figures.py
    python scripts/build_report.py      # -> artifacts/report/{paper,project_report}.{html,pdf}
"""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_context import REPO, build_context
from report_tables import all_tables, fmt

TEMPLATES = REPO / "paper" / "templates"
OUT = REPO / "artifacts" / "report"
PLACEHOLDER = re.compile(r"\{\{\s*([\w.\-]+)(?:\|(\w+))?\s*\}\}")
BROWSERS = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]
EXTRA_FIGURES = {
    "sample_grid.png": REPO / "artifacts" / "presentation" / "sample_grid.png",
    "demo_overview.png": REPO / "artifacts" / "demo" / "screens" / "overview.png",
    "demo_try_it.png": REPO / "artifacts" / "demo" / "screens" / "try_it.png",
    "demo_models.png": REPO
    / "artifacts"
    / "demo"
    / "screens"
    / "models_seed_ranges.png",
}


def resolve(ctx: dict[str, Any], path: str) -> Any:
    node: Any = ctx
    for part in path.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            raise KeyError(f"placeholder {path!r}: no key {part!r}")
    return node


def render(text: str, ctx: dict[str, Any]) -> str:
    def sub(m: re.Match[str]) -> str:
        value = resolve(ctx, m.group(1))
        return fmt(value, m.group(2) or "f4")

    return PLACEHOLDER.sub(sub, text)


def check_claims(c: dict[str, Any]) -> list[str]:
    """Every directional sentence in the templates, as an assertion. Returns the claim list."""
    r, a, d = c["r"], c["a"], c["d"]
    pb = a["paired_bootstrap"]
    ts = a["temperature"]
    seeds = (1, 2)

    def ext(art: str) -> float:
        return float(a["overall"][art]["wv_validation"]["frac_extreme"])

    def gap(art: str, where: str) -> float:
        if where == "frame":
            return float(a["slices"][art]["frame"]["gap"])
        return float(a["overall"][art][where]["gap"])

    claims = {
        "C3 top-label ECE below C1 on both seeds, both sets, INT8 and FP32": all(
            d[k][f"s{s}"][sp]["ece_tl"] < 0
            for k in ("t", "tf")
            for s in seeds
            for sp in ("val", "vww")
        ),
        "C3 NLL below C1 on both seeds, both sets, INT8": all(
            d["t"][f"s{s}"][sp]["nll"] < 0 for s in seeds for sp in ("val", "vww")
        ),
        "C3-C1 INT8 ECE_TL interval excludes zero on full val and VWW, both seeds": all(
            pb[f"c3_vs_c1_s{s}_int8"][sp]["ece_tl"]["hi"] < 0
            for s in seeds
            for sp in ("wv_validation", "vww_test")
        ),
        "C3-C1 ECE_TL interval contains zero inside the frame, both seeds, INT8 and FP32": all(
            pb[f"c3_vs_c1_s{s}_{p}"]["wv_validation_frame"]["ece_tl"]["lo"]
            < 0
            < pb[f"c3_vs_c1_s{s}_{p}"]["wv_validation_frame"]["ece_tl"]["hi"]
            for s in seeds
            for p in ("int8", "fp32")
        ),
        "C3-C1 ECE_TL interval excludes zero outside the frame, both seeds": all(
            pb[f"c3_vs_c1_s{s}_int8"]["wv_validation_outside_frame"]["ece_tl"]["hi"] < 0
            for s in seeds
        ),
        "C3-C1 accuracy interval contains zero on VWW test, both seeds, INT8": all(
            pb[f"c3_vs_c1_s{s}_int8"]["vww_test"]["accuracy"]["lo"]
            < 0
            < pb[f"c3_vs_c1_s{s}_int8"]["vww_test"]["accuracy"]["hi"]
            for s in seeds
        ),
        "After temperature scaling, C1 VWW ECE_TL at or below C3, both seeds, INT8": all(
            ts[f"c1_s{s}_int8_cleanrep"]["vww_after"]["ece_tl"]
            <= ts[f"c3_s{s}_int8_cleanrep"]["vww_after"]["ece_tl"]
            for s in seeds
        ),
        "Fitted temperature above 1 for C1 and below 1 for C3, both seeds, INT8": all(
            ts[f"c1_s{s}_int8_cleanrep"]["temperature"] > 1
            and ts[f"c3_s{s}_int8_cleanrep"]["temperature"] < 1
            for s in seeds
        ),
        "Fitted temperature below 1 for Teacher B, both seeds": all(
            ts[f"teacher_b_s{s}_fp32"]["temperature"] < 1 for s in seeds
        ),
        "Teacher B underconfident (conf < acc) on full val and VWW, both seeds": all(
            a["overall"][f"teacher_b_s{s}_fp32"][sp]["gap"] < 0
            for s in seeds
            for sp in ("wv_validation", "vww_test")
        ),
        "Gap ordering C1 > baseline > C3 on full val, frame and VWW, both seeds, INT8": all(
            gap(f"c1_s{s}_int8_cleanrep", w)
            > gap("baseline_s1_int8_cleanrep", w)
            > gap(f"c3_s{s}_int8_cleanrep", w)
            for s in seeds
            for w in ("wv_validation", "frame", "vww_test")
        ),
        "C1 overconfident on full val and VWW, both seeds, INT8": all(
            a["overall"][f"c1_s{s}_int8_cleanrep"][sp]["gap"] > 0
            for s in seeds
            for sp in ("wv_validation", "vww_test")
        ),
        "Teacher B top-label ECE above Teacher A on val, both seeds": all(
            d["tb"][f"s{s}"]["val"]["ece_tl"] > 0 for s in seeds
        ),
        "Teacher B accuracy below Teacher A on val, both seeds": all(
            d["tb"][f"s{s}"]["val"]["acc"] < 0 for s in seeds
        ),
        "INT8 changes accuracy by under one point for every student, both sets": all(
            abs(d["q"][st][sp]["acc"]) < 0.01 for st in d["q"] for sp in ("val", "vww")
        ),
        "INT8 changes top-label ECE by under one point, every student, both sets": all(
            abs(d["q"][st][sp]["ece_tl"]) < 0.01
            for st in d["q"]
            for sp in ("val", "vww")
        ),
        "C3 INT8 saturates no output on val (zero NLL clips); C1 INT8 does, both seeds": all(
            r[f"c3_s{s}_int8_cleanrep"]["val"]["nll_clipped"]
            == 0
            < r[f"c1_s{s}_int8_cleanrep"]["val"]["nll_clipped"]
            for s in seeds
        ),
        "INT8 softmax outputs never reach 1; saturation is at exactly zero (all students)": all(
            a["overall"][f"{st}_int8_cleanrep"][sp]["p_max"] < 1
            for st in d["q"]
            for sp in ("wv_validation", "vww_test")
        ),
        "C1 s2 saturated-wrong outputs add more NLL than its whole INT8 NLL increase (val)": a[
            "int8_agreement"
        ]["c1_s2"]["wv_validation"]["saturated_wrong_nll"]
        > d["q"]["c1_s2"]["val"]["nll"]
        > 0,
        "Neither C3 INT8 student saturates any output, on either set": all(
            a["int8_agreement"][f"c3_s{s}"][sp]["saturated"] == 0
            for s in seeds
            for sp in ("wv_validation", "vww_test")
        ),
        "Share of near-certain outputs: Teacher A > Teacher B and C1 > C3, both seeds (val)": all(
            ext(f"teacher_a_s{s}_fp32") > ext(f"teacher_b_s{s}_fp32")
            and ext(f"c1_s{s}_int8_cleanrep") > ext(f"c3_s{s}_int8_cleanrep")
            for s in seeds
        ),
        "Near-certain share: C1 above the baseline, C3 below it (INT8, both seeds, val)": all(
            ext(f"c1_s{s}_int8_cleanrep")
            > ext("baseline_s1_int8_cleanrep")
            > ext(f"c3_s{s}_int8_cleanrep")
            for s in seeds
        ),
        "After temperature scaling, Teacher B's VWW ECE_TL within half a point of A's": all(
            abs(
                ts[f"teacher_b_s{s}_fp32"]["vww_after"]["ece_tl"]
                - ts[f"teacher_a_s{s}_fp32"]["vww_after"]["ece_tl"]
            )
            < 0.005
            for s in seeds
        ),
        "Every artifact under-calls persons on validation (mean p below the base rate)": all(
            o["wv_validation"]["mean_p"] < o["wv_validation"]["base_rate"]
            for o in a["overall"].values()
        ),
        "Cache mismatch: seed 2 flips fewer views than seed 1, for both teachers": all(
            c["cm"][f"teacher_{t}_s2_fp32"]["flip_rate"]
            < c["cm"][f"teacher_{t}_s1_fp32"]["flip_rate"]
            for t in ("a", "b")
        ),
        "Cache mismatch: Teacher B's KL at tau below Teacher A's, both seeds": all(
            c["cm"][f"teacher_b_s{s}_fp32"]["mean_kl_tau"]
            < c["cm"][f"teacher_a_s{s}_fp32"]["mean_kl_tau"]
            for s in seeds
        ),
        "Each INT8 student uses more than half of the 325 KB reference size": all(
            r[f"{st}_int8_cleanrep"]["val"]["size_kb"] > 325 / 2 for st in d["q"]
        ),
        "C1 seed 2 has the largest INT8 NLL increase of any student on val": max(
            d["q"], key=lambda st: d["q"][st]["val"]["nll"]
        )
        == "c1_s2",
        "KD (C1 and C3, seed 1) more accurate than the baseline, INT8, both sets": all(
            d["kd"][k][sp]["acc"] > 0 for k in ("c1", "c3") for sp in ("val", "vww")
        ),
        "C1 vs baseline: top-label ECE up, positive-class ECE down, on val (seed 1)": d[
            "kd"
        ]["c1"]["val"]["ece_tl"]
        > 0
        and d["kd"]["c1"]["val"]["ece_pc"] < 0,
        "Every student INT8 file within the 325 KB budget": all(
            r[f"{st}_int8_cleanrep"]["val"]["size_kb"] <= 325 for st in d["q"]
        ),
        "Gate 1 floor missed by less than one standard error": 0
        < c["g1"]["gate1_floor"]["floor"] - c["g1"]["gate1_floor"]["accuracy"]
        < c["g1"]["gate1_floor"]["se"],
        "Every model's recall falls from near to far to untagged": all(
            a["slices"][m]["near"]["accuracy"]
            > a["slices"][m]["far"]["accuracy"]
            > a["slices"][m]["untagged"]["accuracy"]
            for m in a["slices"]
        ),
        "C3 s1 INT8: higher recall and lower confidence than C1 s1 on every distance slice": all(
            a["slices"]["c3_s1_int8_cleanrep"][sl]["accuracy"]
            > a["slices"]["c1_s1_int8_cleanrep"][sl]["accuracy"]
            and a["slices"]["c3_s1_int8_cleanrep"][sl]["mean_conf"]
            < a["slices"]["c1_s1_int8_cleanrep"][sl]["mean_conf"]
            for sl in ("near", "medium", "far", "untagged")
        ),
        "C3 top-label ECE below C1 under all four binnings, both seeds, both sets, INT8": all(
            r[f"c3_s{s}_int8_cleanrep"][sp][k] < r[f"c1_s{s}_int8_cleanrep"][sp][k]
            for s in seeds
            for sp in ("val", "vww")
            for k in ("ece_tl_ew10", "ece_tl_ew15", "ece_tl_ew20", "ece_tl")
        ),
        "e-AURC (val, INT8): C1 lower at seed 1, C3 lower at seed 2": r[
            "c1_s1_int8_cleanrep"
        ]["val"]["eaurc"]
        < r["c3_s1_int8_cleanrep"]["val"]["eaurc"]
        and r["c3_s2_int8_cleanrep"]["val"]["eaurc"]
        < r["c1_s2_int8_cleanrep"]["val"]["eaurc"],
        "Both distilled students have lower e-AURC than the baseline (val, INT8, both seeds)": all(
            r[f"{c}_s{s}_int8_cleanrep"]["val"]["eaurc"]
            < r["baseline_s1_int8_cleanrep"]["val"]["eaurc"]
            for c in ("c1", "c3")
            for s in seeds
        ),
        "C1 and C3 seed 1 INT8 VWW accuracy at or above the Gate 1 floor": all(
            r[f"{cc}_s1_int8_cleanrep"]["vww"]["acc"] >= c["g1"]["gate1_floor"]["floor"]
            for cc in ("c1", "c3")
        ),
        "Dark vs normal light within two points for every model; bright the easiest slice": all(
            abs(
                a["slices"][m]["dark"]["accuracy"]
                - a["slices"][m]["normal_lighting"]["accuracy"]
            )
            < 0.02
            and a["slices"][m]["bright"]["accuracy"]
            >= max(
                a["slices"][m]["dark"]["accuracy"],
                a["slices"][m]["normal_lighting"]["accuracy"],
            )
            for m in a["slices"]
        ),
        "INT8 flip rates span c3_s2 on val (lowest) to c1_s1 on VWW (highest)": min(
            (v[sp]["flip_rate"], st, sp)
            for st, v in a["int8_agreement"].items()
            for sp in v
        )[1:]
        == ("c3_s2", "wv_validation")
        and max(
            (v[sp]["flip_rate"], st, sp)
            for st, v in a["int8_agreement"].items()
            for sp in v
        )[1:]
        == ("c1_s1", "vww_test"),
        "Teacher B s1 lowest-ECE epoch missed the floor by under a tenth of a point": 0
        < c["h"]["b1_best_shortfall"]
        < 0.001,
    }
    failed = [k for k, ok in claims.items() if not ok]
    if failed:
        raise AssertionError("claims no longer hold:\n  " + "\n  ".join(failed))
    return list(claims)


def adr_index() -> str:
    """ADR headings from docs/DECISIONS.md, verbatim, as a list."""
    lines = (REPO / "docs" / "DECISIONS.md").read_text(encoding="utf-8").splitlines()
    items = [ln[3:] for ln in lines if ln.startswith("## 20")]
    return (
        "<ol class='adr'>"
        + "".join(f"<li>{html.escape(i)}</li>" for i in items)
        + "</ol>"
    )


def browser() -> Path:
    for b in BROWSERS:
        if b.exists():
            return b
    raise FileNotFoundError("no Edge or Chrome for PDF printing")


def to_pdf(html_path: Path) -> Path:
    pdf = html_path.with_suffix(".pdf")
    subprocess.run(
        [
            str(browser()),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            "--run-all-compositor-stages-before-draw",
            "--virtual-time-budget=8000",
            f"--print-to-pdf={pdf}",
            html_path.as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=180,
    )
    return pdf


def main() -> int:
    ctx = build_context()
    claims = check_claims(ctx)
    ctx["cfg"] = yaml.safe_load(
        (REPO / "configs" / "experiment_schema.yaml").read_text(encoding="utf-8")
    )
    ctx["tf"] = json.loads(
        (REPO / "results" / "c1_s1_int8_cleanrep_vww_test.json").read_text(
            encoding="utf-8"
        )
    )["provenance"]["tf_version"]
    ctx["ratio"] = (
        ctx["dm"]["teacher_a"]["params"] / ctx["dm"]["baseline_int8"]["params"]
    )
    ctx["tbl"] = all_tables(ctx)
    ctx["claims"] = (
        "<ol class='claims'>"
        + "".join(f"<li>{html.escape(k)}</li>" for k in claims)
        + "</ol>"
    )
    ctx["adr"] = adr_index()
    ctx["n_claims"] = str(len(claims))
    figures = OUT / "figures"
    for name, src in EXTRA_FIGURES.items():
        if src.exists():
            shutil.copyfile(src, figures / name)
    css = (TEMPLATES / "base.css").read_text(encoding="utf-8")
    for doc in ("paper", "project_report", "full_paper"):
        parts = sorted(TEMPLATES.glob(f"{doc}*.html"))
        text = "\n".join(p.read_text(encoding="utf-8") for p in parts)
        page = render(text.replace("/*CSS*/", css), ctx)
        leftover = PLACEHOLDER.findall(page)
        if leftover:
            raise ValueError(f"unresolved placeholders in {doc}: {leftover[:5]}")
        out = OUT / f"{doc}.html"
        out.write_text(page, encoding="utf-8")
        pdf = to_pdf(out)
        print(f"wrote {out.relative_to(REPO)} and {pdf.relative_to(REPO)}")
    print(
        f"{len(claims)} claims checked; {ctx['checked']} analysis values cross-checked"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
