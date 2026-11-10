"""The overview page's pure helpers: which image leads the page, and the pipeline's footprints."""

from __future__ import annotations

from demo import overview


def _item(
    index: int, label: int, ref: float, dep: float, split: str = "vww_test"
) -> dict:
    return {"split": split, "index": index, "file": f"images/{split}/{index}.jpg",
            "label": label, "p": {"teacher_a": ref, "c1_int8": dep}}  # fmt: skip


def test_hero_item_is_the_person_both_find_with_the_widest_confidence_gap() -> None:
    items = [
        _item(1, 1, 0.99, 0.60),  # gap 0.39, both right
        _item(2, 1, 0.95, 0.20),  # gap 0.75 but the student misses: not a fair lead
        _item(3, 0, 0.10, 0.90),  # no person
        _item(4, 1, 0.97, 0.52),  # gap 0.45, both right -> chosen
        _item(5, 1, 0.99, 0.51, split="wv_validation"),  # other split
    ]
    assert overview.hero_item(items, "teacher_a", "c1_int8")["index"] == 4


def test_hero_item_breaks_ties_by_the_lower_index_and_handles_no_candidate() -> None:
    tie = [_item(9, 1, 0.9, 0.6), _item(7, 1, 0.9, 0.6)]
    assert overview.hero_item(tie, "teacher_a", "c1_int8")["index"] == 7
    assert overview.hero_item([_item(1, 0, 0.1, 0.1)], "teacher_a", "c1_int8") is None
    assert overview.hero_item([_item(1, 1, 0.9, 0.9)], "teacher_a", "missing") is None


def test_footprint_reads_sizes_from_the_table_and_computes_the_shrink() -> None:
    rows = [
        {"key": "teacher_a", "size_kb": 1000.0, "params": 400},
        {"key": "c1_fp32", "size_kb": 40.0, "params": 10},
        {"key": "c1_int8", "size_kb": 12.5, "params": 10},
    ]
    steps = overview.footprint(rows, "teacher_a", "c1_fp32", "c1_int8")
    assert [s["size_kb"] for s in steps] == [1000.0, 40.0, 12.5]
    assert [s["params"] for s in steps] == [400, 10, 10]
    assert overview.shrink(steps) == 80.0


def test_footprint_is_empty_when_a_model_is_missing() -> None:
    rows = [{"key": "teacher_a", "size_kb": 1.0, "params": 1}]
    assert overview.footprint(rows, "teacher_a", "c1_fp32", "c1_int8") == []
