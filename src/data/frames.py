"""The in-definition validation frame: negatives plus near- and medium-tagged positives.

Task 2.2b, DECISIONS.md 2026-11-02. Model selection and Gate 2 use it; full validation and the far
slice are reported as shift. It reads only the locked manifest's tags, and it approximates
Wake Vision's 5% training rule rather than implementing it (the ADR records by how much).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from src.data.loader import SPLITS, Records

DISTANCE = ("near", "medium_distance", "far")
VALIDATION_SPLIT = "wv_validation"


def distance_groups(
    tags: dict[str, np.ndarray], labels: np.ndarray
) -> dict[str, np.ndarray]:
    """Positives split by distance tag; ``untagged`` holds positives carrying none."""
    stacked = np.stack([tags[name] == 1 for name in DISTANCE])
    if (stacked.sum(axis=0) > 1).any():
        raise ValueError("a record has more than one distance tag")
    positive = labels == 1
    if (stacked.any(axis=0) & ~positive).any():
        raise ValueError("a distance tag on a negative")
    groups = {name: stacked[i] for i, name in enumerate(DISTANCE)}
    groups["untagged"] = positive & ~stacked.any(axis=0)
    return groups


def in_definition_mask(tags: dict[str, np.ndarray], labels: np.ndarray) -> np.ndarray:
    """Negatives plus near and medium positives."""
    groups = distance_groups(tags, labels)
    return (labels == 0) | groups["near"] | groups["medium_distance"]


def in_definition_records(manifest: dict[str, Any], records: Records) -> Records:
    """``records`` of the validation split, reduced to the frame, in order."""
    if records.split != VALIDATION_SPLIT:
        raise ValueError(f"the frame is for {VALIDATION_SPLIT}, not {records.split}")
    columns = manifest["splits"][SPLITS[VALIDATION_SPLIT]]["columns"]
    tags = {name: np.asarray(columns[name]) for name in DISTANCE}
    mask = in_definition_mask(tags, records.labels)
    return replace(
        records,
        shard=records.shard[mask],
        row=records.row[mask],
        labels=records.labels[mask],
    )
