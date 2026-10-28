"""Count Wake Vision fine-grained subgroups from the manifest (ROADMAP §21, task 0.10).

Reads ``manifests/splits_v1.json`` — the same source the loader uses — and counts the
records carrying each subgroup flag, per §21's five axes (Wake Vision paper, Table 5).
Prints a table; the comparison against §21 lives in ``tests/test_subgroup_counts.py``.

Usage:
    python scripts/audit_subgroups.py --split validation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

MANIFEST = Path(__file__).resolve().parents[1] / "manifests" / "splits_v1.json"

# §21 axis -> subgroup -> Wake Vision flag column.
SUBGROUPS: dict[str, dict[str, str]] = {
    "gender": {
        "female": "predominantly_female",
        "male": "predominantly_male",
        "unknown": "gender_unknown",
    },
    "age": {
        "young": "young",
        "middle": "middle_age",
        "older": "older",
        "unknown": "age_unknown",
    },
    "distance": {"near": "near", "medium": "medium_distance", "far": "far"},
    "lighting": {"dark": "dark", "normal": "normal_lighting", "bright": "bright"},
    "depiction": {
        "person": "person_depiction",
        "non_person": "non-person_depiction",
        "none": "non-person_non-depiction",
    },
}


def subgroup_counts(manifest: dict[str, Any], split: str) -> dict[str, dict[str, int]]:
    """Number of ``split`` records whose flag is set, for every §21 subgroup.

    Counts ``flag == 1`` rather than summing: the release marks an unlabelled record with
    -1 in its flags, which a sum would subtract.
    """
    columns = manifest["splits"][split]["columns"]
    return {
        axis: {
            group: sum(v == 1 for v in columns[flag]) for group, flag in groups.items()
        }
        for axis, groups in SUBGROUPS.items()
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: print the subgroup table for one split."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args(argv)
    with args.manifest.open(encoding="utf-8") as fh:
        manifest = json.load(fh)
    print(f"split={args.split}  n={manifest['splits'][args.split]['n']}")
    for axis, groups in subgroup_counts(manifest, args.split).items():
        print(f"  {axis:9s} " + "  ".join(f"{g}={n}" for g, n in groups.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
