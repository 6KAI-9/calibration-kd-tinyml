"""Extra figures for the full-length paper: sharpness, INT8 saturation, forest plot, TS.

Same inputs, palette and conventions as ``report_figures.py`` (run that first).

Usage:
    python scripts/report_figures_extra.py
"""

from __future__ import annotations

import json
import sys

import numpy as np
from report_figures import (
    ANALYSIS,
    AQUA,
    BLUE,
    GREY,
    INK2,
    ORANGE,
    OUT,
    load,
    plt,
)
from report_tables_stats import SET_LABEL


def fig_sharpness() -> None:
    """Distribution of p(person) on WV validation: the 'sharpness profile' itself."""
    panels = [
        ("teacher_a_s1_fp32", "Teacher A (CE), seed 1", BLUE),
        ("teacher_b_s1_fp32", "Teacher B (focal), seed 1", ORANGE),
        ("baseline_s1_int8_cleanrep", "Baseline INT8 (no KD)", AQUA),
        ("c1_s1_int8_cleanrep", "C1 INT8, seed 1", BLUE),
        ("c3_s1_int8_cleanrep", "C3 INT8, seed 1", ORANGE),
        ("c3_s2_int8_cleanrep", "C3 INT8, seed 2", ORANGE),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.9), sharex=True, sharey=True)
    bins = np.linspace(0, 1, 41)
    for ax, (art, title, color) in zip(axes.flat, panels, strict=True):
        p, _ = load(art, "wv_validation")
        ax.hist(p, bins=bins, color=color, edgecolor="white", linewidth=0.4)
        conf = np.maximum(p, 1 - p).mean()
        ax.set_title(title, loc="left")
        ax.text(
            0.5,
            0.92,
            f"mean top-label conf {conf:.3f}",
            transform=ax.transAxes,
            ha="center",
            fontsize=6.5,
            color=INK2,
        )
        ax.set_yscale("log")
        ax.grid(axis="x", visible=False)
    for ax in axes[1]:
        ax.set_xlabel("p(person)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Images (log scale)")
    fig.tight_layout()
    fig.savefig(OUT / "sharpness.png")
    plt.close(fig)


def fig_saturation() -> None:
    """FP32 vs INT8 p(person) for the seed-2 students: the INT8 grid and its end points."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (st, title, color) in zip(
        axes,
        (("c1_s2", "C1 seed 2", BLUE), ("c3_s2", "C3 seed 2", ORANGE)),
        strict=True,
    ):
        pf, y = load(f"{st}_fp32", "wv_validation")
        pq, _ = load(f"{st}_int8_cleanrep", "wv_validation")
        idx = rng.choice(len(pf), 5000, replace=False)
        wrong = ((pq > 0.5).astype(int) != y)[idx]
        ax.scatter(
            pf[idx][~wrong],
            pq[idx][~wrong],
            s=2,
            color=color,
            alpha=0.35,
            lw=0,
            label="correct (INT8)",
        )
        ax.scatter(
            pf[idx][wrong],
            pq[idx][wrong],
            s=5,
            color=INK2,
            alpha=0.7,
            lw=0,
            label="wrong (INT8)",
        )
        ends = int(np.sum((pq == 0) | (pq == 1)))
        ax.plot([0, 1], [0, 1], color=GREY, lw=0.7, ls=":")
        ax.set_title(
            f"{title}: {ends:,} of {len(pq):,} INT8 outputs at exactly 0 or 1",
            loc="left",
        )
        ax.set_xlabel("FP32 p(person)")
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    axes[0].set_ylabel("INT8 p(person)")
    axes[0].legend(loc="upper left", fontsize=6.5, markerscale=3)
    fig.tight_layout()
    fig.savefig(OUT / "saturation.png")
    plt.close(fig)


def fig_forest(analysis: dict) -> None:
    """C3 - C1 (INT8) with paired-bootstrap 95% intervals, per seed and evaluation set."""
    sets = [
        "vww_test",
        "wv_validation",
        "wv_validation_frame",
        "wv_validation_outside_frame",
    ]
    metrics = [
        ("ece_tl", "Δ top-label ECE"),
        ("ece_pc_ew15", "Δ positive-class ECE (EW15)"),
        ("accuracy", "Δ accuracy"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.0), sharey=True)
    labels = []
    for i, (s, seed) in enumerate((s, seed) for s in sets for seed in (1, 2)):
        labels.append(f"{SET_LABEL[s]}, seed {seed}")
        for ax, (key, _) in zip(axes, metrics, strict=True):
            b = analysis["paired_bootstrap"][f"c3_vs_c1_s{seed}_int8"][s][key]
            ax.plot([b["lo"], b["hi"]], [i, i], color=ORANGE, lw=1.6)
            ax.plot(b["delta"], i, "o", color=ORANGE, ms=4.5, mec="white", mew=0.6)
    for ax, (_, title) in zip(axes, metrics, strict=True):
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / "forest.png")
    plt.close(fig)


def fig_temperature(analysis: dict) -> None:
    """VWW top-label ECE before and after a temperature fitted on the in-definition frame."""
    rows = [
        ("teacher_a_s1_fp32", "Teacher A s1", BLUE),
        ("teacher_a_s2_fp32", "Teacher A s2", BLUE),
        ("teacher_b_s1_fp32", "Teacher B s1", ORANGE),
        ("teacher_b_s2_fp32", "Teacher B s2", ORANGE),
        ("baseline_s1_int8_cleanrep", "Baseline INT8", AQUA),
        ("c1_s1_int8_cleanrep", "C1 INT8 s1", BLUE),
        ("c1_s2_int8_cleanrep", "C1 INT8 s2", BLUE),
        ("c3_s1_int8_cleanrep", "C3 INT8 s1", ORANGE),
        ("c3_s2_int8_cleanrep", "C3 INT8 s2", ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for i, (art, _, color) in enumerate(rows):
        t = analysis["temperature"][art]
        b, a = t["vww_before"]["ece_tl"], t["vww_after"]["ece_tl"]
        ax.plot([b, a], [i, i], color=GREY, lw=1.0)
        ax.plot(b, i, "o", mfc="white", mec=color, ms=5, mew=1.2)
        ax.plot(a, i, "o", color=color, ms=5, mec="white", mew=0.6)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("VWW test top-label ECE (adaptive-15)")
    ax.set_title("Hollow: as trained · filled: after temperature scaling", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "temperature.png")
    plt.close(fig)


def main() -> int:
    analysis = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    fig_sharpness()
    fig_saturation()
    fig_forest(analysis)
    fig_temperature(analysis)
    print("wrote sharpness, saturation, forest, temperature figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
