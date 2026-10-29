"""Frame check: is the `train_quality` parts 0–1 slice free of an ordering artefact? (0.7b)

Parts 0–1 are a contiguous slice of the Hugging Face mirror, not a drawn sample
(DECISIONS.md CORRECTION). A mirror sorted by label, source or tag would show up as
shard-to-shard drift in label rates, so each binary label is tested for homogeneity across
the frame's shards: the chi-square statistic of the 2 x K (label x shard) table, with its
p-value from a seeded Monte Carlo null (binomial draws at the pooled rate, same shard sizes).
No distributional table is assumed. The -1 "unlabelled" sentinel is excluded throughout.

Also reported: label rates of the frame against `validation`, and how many labelled values
each fine-grained subgroup flag carries per split.

Usage:
    python scripts/frame_check.py            # writes artifacts/frame_check.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "manifests" / "splits_v1.json"
OUT = REPO / "artifacts" / "frame_check.json"
FRAME = "train_quality"
REFERENCE = "validation"
LABELS = ("person", "depiction")
FINE_GRAINED = (
    "predominantly_female", "predominantly_male", "gender_unknown",
    "young", "middle_age", "older", "age_unknown",
    "near", "medium_distance", "far",
    "dark", "normal_lighting", "bright",
    "person_depiction", "non-person_depiction", "non-person_non-depiction",
)  # fmt: skip
UNLABELLED = -1


def label_rate(values: list[int]) -> tuple[int, int]:
    """``(positives, labelled)``: records equal to 1, and records not the -1 sentinel."""
    return sum(v == 1 for v in values), sum(v != UNLABELLED for v in values)


def _chi2(positives: np.ndarray, sizes: np.ndarray, rate: float) -> np.ndarray:
    """Chi-square of the 2 x K table; ``positives`` may carry a leading batch axis."""
    expected = sizes * rate
    return np.sum((positives - expected) ** 2 / (expected * (1.0 - rate)), axis=-1)


def shard_homogeneity(
    shards: list[int], labels: list[int], draws: int, seed: int
) -> dict[str, Any]:
    """Test one binary label for homogeneity across shards (Monte Carlo p-value)."""
    keep = np.array([v != UNLABELLED for v in labels])
    shard_ids = np.asarray(shards)[keep]
    values = np.asarray(labels)[keep]
    ids, index = np.unique(shard_ids, return_inverse=True)
    sizes = np.bincount(index).astype(float)
    positives = np.bincount(index, weights=values).astype(float)
    n = int(values.size)
    rate = float(positives.sum() / n)
    if rate in (0.0, 1.0):
        chi2, p_value = 0.0, 1.0
    else:
        chi2 = float(_chi2(positives, sizes, rate))
        rng = np.random.default_rng(seed)
        null = rng.binomial(sizes.astype(np.int64), rate, size=(draws, ids.size))
        exceed = int(np.sum(_chi2(null.astype(float), sizes, rate) >= chi2 - 1e-9))
        p_value = (1 + exceed) / (draws + 1)
    return {
        "chi2": chi2, "df": int(ids.size - 1), "n": n, "shards": int(ids.size),
        "rate": rate, "p_value": p_value, "draws": draws, "seed": seed,
    }  # fmt: skip


def tag_availability(columns: dict[str, list[int]], flags: list[str]) -> dict[str, int]:
    """Number of labelled (non-sentinel) values per flag."""
    return {flag: label_rate(columns[flag])[1] for flag in flags}


def frame_check(manifest: dict[str, Any], draws: int, seed: int) -> dict[str, Any]:
    """Homogeneity of the frame's label rates, rates vs validation, tag availability."""
    splits = manifest["splits"]
    frame = splits[FRAME]["columns"]
    rates: dict[str, dict[str, dict[str, float]]] = {}
    for split in (FRAME, REFERENCE):
        rates[split] = {}
        for label in LABELS:
            pos, labelled = label_rate(splits[split]["columns"][label])
            rates[split][label] = {
                "positives": pos, "labelled": labelled, "rate": pos / labelled
            }  # fmt: skip
    return {
        "frame": FRAME,
        "reference": REFERENCE,
        "homogeneity": {
            label: shard_homogeneity(frame["shard"], frame[label], draws, seed)
            for label in LABELS
        },
        "rates": rates,
        "tag_availability": {
            split: tag_availability(splits[split]["columns"], list(FINE_GRAINED))
            for split in (FRAME, REFERENCE)
        },
    }


def probe_check(
    manifest: dict[str, Any], probe: dict[str, Any], draws: int, seed: int
) -> dict[str, Any]:
    """Do check-only shards from distant parts match the frame? (user decision 2026-10-29)

    The same homogeneity test as the frame check, over the groups {frame, each probe shard}:
    the whole frame is group 0 and probe shard ``i`` is group ``i + 1``.
    """
    frame = manifest["splits"][FRAME]["columns"]
    extra = probe["splits"][FRAME]["columns"]
    groups = [0] * len(frame["shard"]) + [s + 1 for s in extra["shard"]]
    out: dict[str, Any] = {}
    for label in LABELS:
        result = shard_homogeneity(groups, frame[label] + extra[label], draws, seed)
        result["groups"] = result.pop("shards")
        result["probe_rates"] = {
            str(shard): _rate([v for s, v in zip(extra["shard"], extra[label]) if s == shard])
            for shard in sorted(set(extra["shard"]))
        }  # fmt: skip
        out[label] = result
    return out


def _rate(values: list[int]) -> float:
    pos, labelled = label_rate(values)
    return pos / labelled


def _git_sha() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    """CLI: run the frame check, write it with provenance, print the verdict inputs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--probe", type=Path, default=None, help="check-only probe manifest"
    )
    args = parser.parse_args(argv)
    raw = args.manifest.read_bytes()
    report = frame_check(json.loads(raw), args.draws, args.seed)
    report["provenance"] = {
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "git_commit": _git_sha(),
    }
    if args.probe is not None:
        probe_raw = args.probe.read_bytes()
        report["probe"] = probe_check(
            json.loads(raw), json.loads(probe_raw), args.draws, args.seed
        )
        report["provenance"]["probe_manifest_sha256"] = hashlib.sha256(
            probe_raw
        ).hexdigest()
        for label, h in report["probe"].items():
            print(
                f"probe {label:9s} chi2={h['chi2']:.2f} df={h['df']} p={h['p_value']:.4f}"
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", "utf-8")
    for label, h in report["homogeneity"].items():
        print(f"{label:9s} chi2={h['chi2']:.2f} df={h['df']} p={h['p_value']:.4f}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
