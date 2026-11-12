"""Figures for the project report and paper, drawn from saved predictions and histories.

Inputs: ``artifacts/*_predictions.npz``, ``artifacts/*.history.json`` and
``results/diagnostics/report_analysis.json`` (run ``scripts/report_analysis.py`` first).
Output: ``artifacts/report/figures/*.png``. Light-mode print figures; categorical slots 1-3 of
the reference palette (blue, orange, aqua) plus neutral grey, assigned by entity, never rank:
Teacher A / C1 blue, Teacher B / C3 orange, the non-distilled baseline aqua.

Usage:
    python scripts/report_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.metrics.ece import top_label
from src.metrics.risk_coverage import risk_coverage_curve

ART = REPO / "artifacts"
OUT = ART / "report" / "figures"
ANALYSIS = REPO / "results" / "diagnostics" / "report_analysis.json"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Cambria", "Georgia", "DejaVu Serif"],
        "font.size": 8,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.4,
        "savefig.dpi": 220,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
    }
)


def load(art: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(ART / f"{art}_{split}_predictions.npz")
    return z["p_person"].astype(np.float64), z["labels"].astype(np.int64)


def adaptive_bins(conf: np.ndarray, outcome: np.ndarray, n: int = 15):
    order = np.argsort(conf, kind="stable")
    chunks = np.array_split(order, n)
    return (
        np.array([conf[c].mean() for c in chunks]),
        np.array([outcome[c].mean() for c in chunks]),
    )


def width_bins(p: np.ndarray, y: np.ndarray, n: int = 10):
    idx = np.minimum((p * n).astype(int), n - 1)
    keep = [b for b in range(n) if (idx == b).sum() >= 30]
    return (
        np.array([p[idx == b].mean() for b in keep]),
        np.array([y[idx == b].mean() for b in keep]),
    )


STUDENTS = [
    ("baseline_s1_int8_cleanrep", "Baseline (no KD)", AQUA, "--"),
    ("c1_s{s}_int8_cleanrep", "C1: KD from Teacher A (CE)", BLUE, "-"),
    ("c3_s{s}_int8_cleanrep", "C3: KD from Teacher B (focal)", ORANGE, "-"),
]


def fig_reliability() -> None:
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.35))
    for j, (seed, form) in enumerate(((1, "top"), (2, "top"), (1, "pos"), (2, "pos"))):
        ax = axes[j]
        ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls=":")
        for art, label, color, ls in STUDENTS:
            p, y = load(art.format(s=seed), "wv_validation")
            if form == "top":
                conf, correct = top_label(p, y)
                x, acc = adaptive_bins(conf, correct)
            else:
                x, acc = width_bins(p, y)
            tag = label if "baseline" not in art else label + ", seed 1"
            ax.plot(x, acc, color=color, ls=ls, marker="o", ms=2.6, lw=1.2, label=tag)
        if form == "top":
            ax.set(xlim=(0.5, 1.0), ylim=(0.2, 1.0), xlabel="Top-label confidence")
            ax.set_title(f"Top-label, seed {seed}", loc="left")
        else:
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="p(person)")
            ax.set_title(f"Positive class, seed {seed}", loc="left")
        ax.set_aspect("auto")
    axes[0].set_ylabel("Accuracy")
    axes[2].set_ylabel("Fraction person")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        fontsize=7,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "reliability.png")
    plt.close(fig)


GAP_ROWS = [
    ("Teacher A (CE)", "teacher_a_s{s}_fp32", BLUE, (1, 2)),
    ("Teacher B (focal)", "teacher_b_s{s}_fp32", ORANGE, (1, 2)),
    ("Baseline FP32", "baseline_s1_fp32", AQUA, (1,)),
    ("Baseline INT8", "baseline_s1_int8_cleanrep", AQUA, (1,)),
    ("C1 FP32", "c1_s{s}_fp32", BLUE, (1, 2)),
    ("C1 INT8", "c1_s{s}_int8_cleanrep", BLUE, (1, 2)),
    ("C3 FP32", "c3_s{s}_fp32", ORANGE, (1, 2)),
    ("C3 INT8", "c3_s{s}_int8_cleanrep", ORANGE, (1, 2)),
]


def fig_gap(analysis: dict) -> None:
    panels = (
        ("wv_validation", "overall", "Wake Vision validation, full"),
        ("frame", "slices", "Validation, in-definition frame"),
        ("vww_test", "overall", "VWW test"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
    for ax, (key, where, title) in zip(axes, panels, strict=True):
        ax.axvline(0, color=INK2, lw=0.8)
        for i, (label, art, color, seeds) in enumerate(GAP_ROWS):
            for s, marker in zip(seeds, ("o", "s"), strict=False):
                g = analysis[where][art.format(s=s)][key]["gap"]
                ax.plot(
                    g,
                    i,
                    marker=marker,
                    color=color,
                    ms=5,
                    ls="none",
                    mec="white",
                    mew=0.6,
                )
        ax.set_title(title, loc="left")
        ax.set_xlabel("Confidence − accuracy")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(GAP_ROWS)), [r[0] for r in GAP_ROWS])
    axes[0].invert_yaxis()
    handles = [
        plt.Line2D([], [], marker=m, color=INK2, ls="none", ms=5, label=f"seed {s}")
        for s, m in ((1, "o"), (2, "s"))
    ]
    axes[0].legend(handles=handles, loc="lower right", fontsize=6.5, handletextpad=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "confidence_gap.png")
    plt.close(fig)


def fig_risk_coverage() -> None:
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.9), sharex=True)
    for ax, seed in zip(axes, (1, 2), strict=True):
        for art, label, color, ls in STUDENTS:
            p, y = load(art.format(s=seed), "wv_validation")
            conf, correct = top_label(p, y)
            rc = risk_coverage_curve(conf, correct)
            ax.plot(
                rc.coverage,
                rc.risk,
                color=color,
                ls=ls,
                lw=1.2,
                label=label if "baseline" not in art else label + ", seed 1",
            )
        ax.set(xlim=(0, 1), ylim=(0, None), ylabel="Selective risk")
        ax.set_title(f"Seed {seed}: INT8, WV validation", loc="left")
    axes[1].set_xlabel("Coverage")
    axes[0].legend(loc="upper left", fontsize=6.2)
    fig.tight_layout()
    fig.savefig(OUT / "risk_coverage.png")
    plt.close(fig)


def fig_teacher_selection() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.4), sharex=True)
    for row, seed in enumerate((1, 2)):
        a = json.loads((ART / f"teacher_a_s{seed}_fp32.history.json").read_text())
        b = json.loads((ART / f"teacher_b_s{seed}_fp32.history.json").read_text())
        ea = [e["epoch"] + 1 for e in a["epochs"]]
        eb = [e["epoch"] + 1 for e in b["epochs"]]
        acc_a = [e["val_accuracy"] for e in a["epochs"]]
        acc_b = [e["val_accuracy"] for e in b["epochs"]]
        floor = acc_a[a["selected_epoch"]] - 0.01
        ax = axes[row, 0]
        ax.plot(ea, acc_a, color=BLUE, marker="o", ms=3, label="Teacher A (CE)")
        ax.plot(eb, acc_b, color=ORANGE, marker="o", ms=3, label="Teacher B (focal)")
        ax.axhline(floor, color=GREY, ls="--", lw=0.9)
        ax.annotate(
            "B's floor (A selected − 1 pt)",
            (10.3, floor),
            xytext=(0, 3),
            textcoords="offset points",
            color=INK2,
            fontsize=6.5,
            ha="right",
        )
        ax.plot(
            ea[a["selected_epoch"]],
            acc_a[a["selected_epoch"]],
            marker="o",
            ms=8,
            mfc="none",
            mec=BLUE,
            mew=1.2,
        )
        ax.plot(
            eb[b["selected_epoch"]],
            acc_b[b["selected_epoch"]],
            marker="o",
            ms=8,
            mfc="none",
            mec=ORANGE,
            mew=1.2,
        )
        ax.set(ylabel="Frame accuracy")
        ax.set_title(f"Seed {seed}: accuracy per epoch (ringed = selected)", loc="left")
        ax2 = axes[row, 1]
        ece_b = [e["val_ece"] for e in b["epochs"]]
        ok = [x >= floor for x in acc_b]
        ax2.plot(eb, ece_b, color=ORANGE, lw=1.2)
        ax2.scatter(
            [e for e, k in zip(eb, ok, strict=True) if k],
            [v for v, k in zip(ece_b, ok, strict=True) if k],
            color=ORANGE,
            s=14,
            zorder=3,
            label="eligible (above floor)",
        )
        ax2.scatter(
            [e for e, k in zip(eb, ok, strict=True) if not k],
            [v for v, k in zip(ece_b, ok, strict=True) if not k],
            facecolor="white",
            edgecolor=ORANGE,
            s=14,
            zorder=3,
            label="below floor",
        )
        ax2.plot(
            eb[b["selected_epoch"]],
            ece_b[b["selected_epoch"]],
            marker="o",
            ms=8,
            mfc="none",
            mec=INK,
            mew=1.0,
        )
        ax2.set(ylabel="Frame top-label ECE (adaptive-15)")
        ax2.set_title(f"Seed {seed}: Teacher B selection", loc="left")
        if row == 0:
            ax.legend(loc="lower right", fontsize=6.5)
            ax2.legend(loc="upper right", fontsize=6.5)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    fig.tight_layout()
    fig.savefig(OUT / "teacher_selection.png")
    plt.close(fig)


def fig_slices(analysis: dict) -> None:
    slices = [
        ("near", "Near"),
        ("medium", "Medium"),
        ("far", "Far"),
        ("untagged", "Untagged"),
    ]
    models = [
        ("teacher_a_s1_fp32", "Teacher A s1", GREY),
        ("baseline_s1_int8_cleanrep", "Baseline INT8", AQUA),
        ("c1_s1_int8_cleanrep", "C1 INT8 s1", BLUE),
        ("c3_s1_int8_cleanrep", "C3 INT8 s1", ORANGE),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 4.2))
    width = 0.19
    x = np.arange(len(slices))
    for k, (art, label, color) in enumerate(models):
        rec = [analysis["slices"][art][s]["accuracy"] for s, _ in slices]
        conf = [analysis["slices"][art][s]["mean_conf"] for s, _ in slices]
        off = (k - 1.5) * (width + 0.01)
        axes[0].bar(
            x + off, rec, width, color=color, label=label, edgecolor="white", lw=0.6
        )
        axes[1].bar(x + off, conf, width, color=color, edgecolor="white", lw=0.6)
    n = analysis["slice_n"]
    labels = [f"{name}\nN={n[s]:,}" for s, name in slices]
    for ax, title in zip(
        axes, ("Recall on positive slices", "Mean top-label confidence"), strict=True
    ):
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 1)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper right", fontsize=6.2)
    fig.tight_layout()
    fig.savefig(OUT / "distance_slices.png")
    plt.close(fig)


def fig_training() -> None:
    runs = [
        ("baseline_s1_fp32", "Baseline", AQUA, "--"),
        ("c1_s1_fp32", "C1 s1", BLUE, "-"),
        ("c3_s1_fp32", "C3 s1", ORANGE, "-"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharex=True)
    for name, label, color, ls in runs:
        h = json.loads((ART / f"{name}.history.json").read_text())["epochs"]
        ep = [e["epoch"] + 1 for e in h]
        axes[0].plot(ep, [e["val_loss"] for e in h], color=color, ls=ls, label=label)
        axes[1].plot(
            ep, [e["val_accuracy"] for e in h], color=color, ls=ls, label=label
        )
    for ax in axes:
        for boundary in (20.5, 30.5):
            ax.axvline(boundary, color=GREY, lw=0.7, ls=":")
        ax.set_xlabel("Epoch (dotted: learning-rate stage boundaries)")
    axes[0].set_title("Validation NLL", loc="left")
    axes[1].set_title("Validation accuracy", loc="left")
    axes[0].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    analysis = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    fig_reliability()
    fig_gap(analysis)
    fig_risk_coverage()
    fig_teacher_selection()
    fig_slices(analysis)
    fig_training()
    print(f"wrote {len(list(OUT.glob('*.png')))} figures to {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
