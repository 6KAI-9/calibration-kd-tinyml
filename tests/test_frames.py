"""Task 2.2b: the in-definition validation frame (DECISIONS.md 2026-11-02)."""

from __future__ import annotations

import numpy as np
import pytest

from src.data import frames
from src.data.loader import Records


def _tags() -> dict[str, np.ndarray]:
    return {
        "near": np.array([1, 0, 0, 0, 0]),
        "medium_distance": np.array([0, 1, 0, 0, 0]),
        "far": np.array([0, 0, 1, 0, 0]),
    }


LABELS = np.array([1, 1, 1, 1, 0])


def test_frame_is_negatives_plus_near_and_medium_positives() -> None:
    assert frames.in_definition_mask(_tags(), LABELS).tolist() == [
        True, True, False, False, True,
    ]  # fmt: skip


def test_two_distance_tags_on_one_record_are_refused() -> None:
    tags = _tags()
    tags["far"] = np.array([1, 0, 1, 0, 0])
    with pytest.raises(ValueError, match="more than one distance tag"):
        frames.in_definition_mask(tags, LABELS)


def test_frame_records_keep_only_frame_rows_in_order() -> None:
    manifest = {
        "splits": {
            "validation": {"columns": {k: v.tolist() for k, v in _tags().items()}}
        }
    }
    records = Records(
        split="wv_validation",
        shard=np.array([0, 0, 1, 1, 1]),
        row=np.array([0, 1, 0, 1, 2]),
        labels=LABELS,
        n_dropped=0,
    )
    framed = frames.in_definition_records(manifest, records)
    assert framed.split == "wv_validation"
    assert framed.shard.tolist() == [0, 0, 1]
    assert framed.row.tolist() == [0, 1, 2]
    assert framed.labels.tolist() == [1, 1, 0]


def test_the_frame_is_for_validation_only() -> None:
    records = Records(
        "wv_train_quality", np.array([0]), np.array([0]), np.array([1]), 0
    )
    with pytest.raises(ValueError, match="validation"):
        frames.in_definition_records({"splits": {}}, records)


def test_locked_manifest_gives_the_recorded_frame_size() -> None:
    """Independent of any model: 9,291 negatives + 5,514 near + 2,193 medium positives."""
    from src.data import loader

    manifest = loader.read_manifest()
    framed = frames.in_definition_records(
        manifest, loader.split_records(manifest, "wv_validation")
    )
    assert framed.labels.size == 9291 + 5514 + 2193
