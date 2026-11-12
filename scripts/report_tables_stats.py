"""Statistical tables (bootstrap, binning, temperature scaling, slices) for the documents.

Split out of ``report_tables.py`` to keep each module under 400 lines; every cell is a
formatted value from the context, nothing typed by hand.
"""

from __future__ import annotations

from typing import Any

from report_tables import MODELS, fmt, html, table

PAIR_LABEL = {
    "c3_vs_c1_s1_int8": "C3 − C1, INT8, seed 1",
    "c3_vs_c1_s2_int8": "C3 − C1, INT8, seed 2",
    "c3_vs_c1_s1_fp32": "C3 − C1, FP32, seed 1",
    "c3_vs_c1_s2_fp32": "C3 − C1, FP32, seed 2",
    "c1_vs_base_s1_int8": "C1 − baseline, INT8, seed 1",
    "c3_vs_base_s1_int8": "C3 − baseline, INT8, seed 1",
}
SET_LABEL = {
    "vww_test": "VWW test",
    "wv_validation": "WV val, full",
    "wv_validation_frame": "WV val, in-definition frame",
    "wv_validation_outside_frame": "WV val, outside frame",
}


def _ci(x: dict[str, Any]) -> str:
    star = "<b>" if x["excludes_zero"] else ""
    end = "</b>" if x["excludes_zero"] else ""
    return (
        f'{star}{fmt(x["delta"], "sgn")}{end}<span class="rng">[{fmt(x["lo"], "sgn3")}, '
        f"{fmt(x['hi'], 'sgn3')}]</span>"
    )


def boot_table(c: dict[str, Any], pairs: list[str]) -> str:
    rows = []
    for p in pairs:
        for s in (
            "vww_test",
            "wv_validation",
            "wv_validation_frame",
            "wv_validation_outside_frame",
        ):
            b = c["a"]["paired_bootstrap"][p][s]
            rows.append(
                [
                    PAIR_LABEL[p],
                    SET_LABEL[s],
                    _ci(b["ece_tl"]),
                    _ci(b["ece_pc_ew15"]),
                    _ci(b["nll"]),
                    _ci(b["accuracy"]),
                ]
            )
    return table(
        [
            "Comparison",
            "Evaluation set",
            "ΔECE<sub>TL</sub>",
            "ΔECE<sub>PC</sub> (ew15)",
            "ΔNLL",
            "ΔAcc",
        ],
        rows,
        "num",
    )


def bins_table(c: dict[str, Any]) -> str:
    rows = []
    for split, sl in (("val", "WV val"), ("vww", "VWW")):
        for art in (
            "c1_s1_int8_cleanrep",
            "c3_s1_int8_cleanrep",
            "c1_s2_int8_cleanrep",
            "c3_s2_int8_cleanrep",
        ):
            v = c["r"][art][split]
            name = ("C1" if art.startswith("c1") else "C3") + " s" + art[4]
            rows.append(
                [sl, name]
                + [
                    fmt(v[k])
                    for k in (
                        "ece_tl_ew10",
                        "ece_tl_ew15",
                        "ece_tl_ew20",
                        "ece_tl",
                        "ece_pc_ew10",
                        "ece_pc_ew15",
                        "ece_pc_ew20",
                        "ece_pc",
                    )
                ]
            )
    return table(
        [
            "Set",
            "INT8 model",
            "EW10",
            "EW15",
            "EW20",
            "AD15",
            "EW10",
            "EW15",
            "EW20",
            "AD15",
        ],
        rows,
        "num",
        '<thead class="grp"><tr><th colspan="2"></th><th '
        'colspan="4">Top-label ECE</th><th colspan="4">Positive-class ECE</th></tr>'
        "</thead>",
    )


def ts_table(c: dict[str, Any]) -> str:
    rows = []
    for art, label, seed, prec in MODELS:
        t = c["a"]["temperature"][art]
        b, a = t["vww_before"], t["vww_after"]
        rows.append(
            [
                html.escape(label),
                str(seed),
                prec,
                fmt(t["temperature"], "f3"),
                f"{fmt(b['ece_tl'])} → {fmt(a['ece_tl'])}",
                f"{fmt(b['ece_pc'])} → {fmt(a['ece_pc'])}",
                f"{fmt(b['nll'])} → {fmt(a['nll'])}",
                f"{fmt(b['gap'], 'sgn')} → {fmt(a['gap'], 'sgn')}",
            ]
        )
    return table(
        [
            "Model",
            "Seed",
            "Prec.",
            "T",
            "VWW ECE<sub>TL</sub>",
            "VWW ECE<sub>PC</sub>",
            "VWW NLL",
            "VWW conf − acc",
        ],
        rows,
        "num wide",
    )


SLICES = [
    ("frame", "In-definition frame"),
    ("outside_frame", "Outside frame"),
    ("negatives", "Negatives"),
    ("near", "Near (pos.)"),
    ("medium", "Medium (pos.)"),
    ("far", "Far (pos.)"),
    ("untagged", "Untagged (pos.)"),
    ("dark", "Dark"),
    ("normal_lighting", "Normal light"),
    ("bright", "Bright"),
]
SLICE_MODELS = [
    "teacher_a_s1_fp32",
    "teacher_b_s1_fp32",
    "baseline_s1_int8_cleanrep",
    "c1_s1_int8_cleanrep",
    "c1_s2_int8_cleanrep",
    "c3_s1_int8_cleanrep",
    "c3_s2_int8_cleanrep",
]
SLICE_HEAD = ["TA s1", "TB s1", "Base", "C1 s1", "C1 s2", "C3 s1", "C3 s2"]


def slice_table(c: dict[str, Any], key: str, spec: str = "f3") -> str:
    rows = []
    for s, label in SLICES:
        rows.append(
            [label, fmt(c["a"]["slice_n"][s], "int")]
            + [fmt(c["a"]["slices"][m][s][key], spec) for m in SLICE_MODELS]
        )
    return table(["Validation slice", "N"] + SLICE_HEAD, rows, "num")
