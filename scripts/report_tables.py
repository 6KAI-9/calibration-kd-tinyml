"""HTML tables for the report and paper, rendered from ``report_context.build_context()``.

Every cell is a formatted value from the context; nothing here is typed by hand.
"""

from __future__ import annotations

import html
from typing import Any

from report_context import MODELS, STUDENTS


def fmt(x: Any, spec: str = "f4") -> str:
    """Format one value. Specs: f0-f4, sgn (signed f4), sgn3, pct1, pct2, int, raw."""
    if isinstance(x, str) or spec == "raw":
        return str(x)
    if x is None:
        return "—"
    if spec == "int":
        return f"{round(x):,}"
    if spec.startswith("pct"):
        return f"{100 * x:.{int(spec[3:])}f}%"
    if spec.startswith("spct"):
        return f"{100 * x:+.{int(spec[4:])}f} pt".replace("-", "−")
    if spec.startswith("sgn"):
        digits = int(spec[3:]) if len(spec) > 3 else 4
        return f"{x:+.{digits}f}".replace("-", "−")
    if spec.startswith("f"):
        return f"{x:.{int(spec[1:])}f}"
    raise ValueError(f"unknown format {spec}")


def table(
    header: list[str], rows: list[list[str]], cls: str = "", groups: str = ""
) -> str:
    head = "".join(f"<th>{h}</th>" for h in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows
    )
    return f'<table class="{cls}">{groups}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def _short(art: str) -> str:
    for a, label, seed, prec in MODELS:
        if a == art:
            return f"{html.escape(label)}"
    return art


def main_table(c: dict[str, Any]) -> str:
    rows = []
    for art, label, seed, prec in MODELS:
        v, w = c["r"][art]["val"], c["r"][art]["vww"]
        rows.append(
            [
                html.escape(label),
                str(seed),
                prec,
                fmt(v["acc"]),
                fmt(v["nll"]),
                fmt(v["brier"]),
                fmt(v["ece_tl"]),
                fmt(v["ece_pc"]),
                fmt(v["eaurc"]),
                fmt(w["acc"]),
                fmt(w["ece_tl"]),
                fmt(w["nll"]),
            ]
        )
    groups = (
        '<thead class="grp"><tr><th colspan="3"></th><th colspan="6">Wake Vision '
        f'validation (N = {fmt(c["count"]["val"], "int")})</th><th colspan="3">VWW test '
        f"(N = {fmt(c['count']['vww_n'], 'int')})</th></tr></thead>"
    )
    return table(
        [
            "Model",
            "Seed",
            "Prec.",
            "Acc",
            "NLL",
            "Brier",
            "ECE<sub>TL</sub>",
            "ECE<sub>PC</sub>",
            "e-AURC",
            "Acc",
            "ECE<sub>TL</sub>",
            "NLL",
        ],
        rows,
        "num wide",
        groups,
    )


def cell_table(c: dict[str, Any]) -> str:
    m = c["d"]["m"]
    names = [
        ("ta", "Teacher A (CE)"),
        ("tb", "Teacher B (focal)"),
        ("c1fp", "C1 FP32"),
        ("c1q", "C1 INT8"),
        ("c3fp", "C3 FP32"),
        ("c3q", "C3 INT8"),
    ]
    cols = [
        ("val", "acc"),
        ("val", "ece_tl"),
        ("val", "ece_pc"),
        ("val", "nll"),
        ("vww", "acc"),
        ("vww", "ece_tl"),
        ("vww", "nll"),
    ]
    rows = []
    for g, label in names:
        cells = []
        for s, k in cols:
            x = m[g][s][k]
            cells.append(
                f'{fmt(x["mean"])}<span class="rng">{fmt(x["lo"], "f3")}–'
                f"{fmt(x['hi'], 'f3')}</span>"
            )
        rows.append([label] + cells)
    return table(
        [
            "Model (2 seeds)",
            "Val Acc",
            "Val ECE<sub>TL</sub>",
            "Val ECE<sub>PC</sub>",
            "Val NLL",
            "VWW Acc",
            "VWW ECE<sub>TL</sub>",
            "VWW NLL",
        ],
        rows,
        "num",
    )


def int8_table(c: dict[str, Any]) -> str:
    rows = []
    for st in STUDENTS:
        q = c["d"]["q"][st]
        ag = c["a"]["int8_agreement"][st]
        r8 = c["r"][f"{st}_int8_cleanrep"]["val"]
        rows.append(
            [
                st.replace("_s", " s").replace("c", "C", 1)
                if st.startswith("c")
                else "Baseline s1",
                fmt(r8["size_kb"], "f1"),
                fmt(r8["arena_kb"], "f1"),
                fmt(q["val"]["acc"], "sgn"),
                fmt(q["val"]["nll"], "sgn"),
                fmt(q["val"]["ece_tl"], "sgn"),
                fmt(q["val"]["ece_pc"], "sgn"),
                fmt(ag["wv_validation"]["flip_rate"], "pct2"),
                (
                    f'<span class="nw">{c["r"][f"{st}_fp32"]["val"]["nll_clipped"]} → '
                    f"{r8['nll_clipped']}</span>"
                ),
                fmt(q["vww"]["acc"], "sgn"),
                fmt(q["vww"]["ece_tl"], "sgn"),
                fmt(ag["vww_test"]["flip_rate"], "pct2"),
            ]
        )
    return table(
        [
            "Student",
            "Size KB",
            "Arena KB",
            "ΔAcc",
            "ΔNLL",
            "ΔECE<sub>TL</sub>",
            "ΔECE<sub>PC</sub>",
            "Flips",
            "NLL clips",
            "ΔAcc",
            "ΔECE<sub>TL</sub>",
            "Flips",
        ],
        rows,
        "num",
        '<thead class="grp"><tr><th colspan="3"></th><th colspan="6">WV '
        'validation (INT8 − FP32)</th><th colspan="3">VWW test</th></tr></thead>',
    )


def teacher_table(c: dict[str, Any]) -> str:
    rows = []
    for obj, name in (("a", "Teacher A (CE)"), ("b", "Teacher B (focal)")):
        for s in (1, 2):
            h, art = c["h"][f"t{obj}{s}"], f"teacher_{obj}_s{s}_fp32"
            frame = c["a"]["slices"][art]["frame"]
            rows.append(
                [
                    name,
                    str(s),
                    f"{h['selected']} / {h['epochs']}",
                    fmt(h["frame_acc"]),
                    fmt(frame["ece_tl"]),
                    fmt(frame["gap"], "sgn"),
                    fmt(h["train_min"], "f0"),
                    fmt(c["r"][art]["val"]["acc"]),
                    fmt(c["r"][art]["vww"]["acc"]),
                    fmt(c["r"][art]["vww"]["ece_tl"]),
                ]
            )
    return table(
        [
            "Teacher",
            "Seed",
            "Selected epoch",
            "Frame acc",
            "Frame ECE<sub>TL</sub>",
            "Frame conf − acc",
            "Train min",
            "Val acc",
            "VWW acc",
            "VWW ECE<sub>TL</sub>",
        ],
        rows,
        "num",
    )


def cache_table(c: dict[str, Any]) -> str:
    rows = [
        [
            t.replace("_fp32", "")
            .replace("teacher_", "Teacher ")
            .replace("_s", " s")
            .replace("Teacher a", "Teacher A")
            .replace("Teacher b", "Teacher B"),
            fmt(x["n"], "int"),
            fmt(x["mean_abs_dp"]),
            fmt(x["max_abs_dp"], "f3"),
            fmt(x["mean_kl_tau"], "f5"),
            fmt(x["flip_rate"], "pct2"),
        ]
        for t, x in c["cm"].items()
    ]
    return table(
        ["Teacher", "N", "Mean |Δp|", "Max |Δp|", "Mean KL at τ", "Decision flips"],
        rows,
        "num",
    )


def latency_table(c: dict[str, Any]) -> str:
    ms, dm = c["lat"]["ms"], c["dm"]
    rows = []
    for key, label in (
        ("teacher_a", "Teacher (ResNet-50)"),
        ("baseline_fp32", "Student FP32"),
        ("baseline_int8", "Student INT8"),
        ("c1_int8", "C1 INT8"),
        ("c3_int8", "C3 INT8"),
    ):
        rows.append(
            [
                label,
                fmt(dm[key]["params"], "int"),
                fmt(dm[key]["size_kb"], "f1"),
                fmt(ms[key], "f3"),
            ]
        )
    return table(
        ["Model", "Parameters", "File size KB", "Median ms / image"], rows, "num"
    )


def stages_table(stages: list[dict[str, Any]]) -> str:
    rows = [
        [
            str(i + 1),
            str(s["epochs"]),
            f"{s['learning_rate']:g}",
            {True: "trainable", False: "frozen"}.get(s.get("backbone_trainable"), "—"),
        ]
        for i, s in enumerate(stages)
    ]
    return table(["Stage", "Epochs", "Learning rate", "Backbone"], rows, "num small")


def provenance_table(c: dict[str, Any]) -> str:
    rows = [
        [html.escape(label), str(seed), prec, f"<code>{c['commits'][art]}</code>"]
        for art, label, seed, prec in MODELS
    ]
    return table(["Artifact", "Seed", "Prec.", "Git commit"], rows, "num small")


def all_tables(c: dict[str, Any]) -> dict[str, str]:
    from report_tables_stats import (
        PAIR_LABEL,
        bins_table,
        boot_table,
        slice_table,
        ts_table,
    )

    int8_pairs = ["c3_vs_c1_s1_int8", "c3_vs_c1_s2_int8"]
    return {
        "main": main_table(c),
        "cells": cell_table(c),
        "int8": int8_table(c),
        "boot_int8": boot_table(c, int8_pairs),
        "boot_all": boot_table(c, list(PAIR_LABEL)),
        "bins": bins_table(c),
        "ts": ts_table(c),
        "slice_acc": slice_table(c, "accuracy"),
        "slice_gap": slice_table(c, "gap", "sgn3"),
        "slice_ece": slice_table(c, "ece_tl"),
        "teachers": teacher_table(c),
        "cache": cache_table(c),
        "latency": latency_table(c),
        "teacher_stages": stages_table(c["h"]["teacher_cfg"]["stages"]),
        "student_stages": stages_table(c["h"]["student_cfg"]["stages"]),
        "provenance": provenance_table(c),
    }
