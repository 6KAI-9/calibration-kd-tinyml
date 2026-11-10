"""The overview page's pure helpers: which image leads the page, and the pipeline's footprints."""

from __future__ import annotations

import random

from demo import overview


def _item(
    index: int, label: int, ref: float, dep: float, split: str = "vww_test"
) -> dict:
    return {"split": split, "index": index, "file": f"images/{split}/{index}.jpg",
            "label": label, "p": {"teacher_a": ref, "c1_int8": dep}}  # fmt: skip


FAIR = [
    _item(1, 1, 0.99, 0.60),  # both find the person
    _item(2, 1, 0.95, 0.20),  # the student misses: not a fair lead
    _item(3, 0, 0.10, 0.90),  # no person
    _item(4, 1, 0.97, 0.52),  # both find the person
    _item(5, 1, 0.99, 0.51, split="wv_validation"),  # both find the person
]


def test_hero_item_is_always_a_person_both_models_find() -> None:
    for seed in range(50):
        item = overview.hero_item(FAIR, "teacher_a", "c1_int8", random.Random(seed))
        assert item["index"] in {1, 4, 5}


def test_hero_item_changes_between_page_loads() -> None:
    picks = {
        overview.hero_item(FAIR, "teacher_a", "c1_int8", random.Random(s))["index"]
        for s in range(50)
    }
    assert picks == {1, 4, 5}


def test_hero_item_is_none_without_a_fair_candidate() -> None:
    rng = random.Random(0)
    assert (
        overview.hero_item([_item(1, 0, 0.1, 0.1)], "teacher_a", "c1_int8", rng) is None
    )
    assert (
        overview.hero_item([_item(1, 1, 0.9, 0.9)], "teacher_a", "missing", rng) is None
    )


def test_words_pop_up_one_after_another_and_escape_html() -> None:
    html = overview.words("Is <someone> there", start_ms=100, step_ms=60)
    assert html.count('class="w"') == 3
    assert "&lt;someone&gt;" in html and "<someone>" not in html
    assert html.index("--d:100ms") < html.index("--d:160ms") < html.index("--d:220ms")


def test_heading_words_step_from_white_to_grey_across_each_line() -> None:
    html = overview.words("one two three\nfour five", colors=("#ffffff", "#9b9b9b"))
    assert html.count("color:#ffffff") == 2  # first word of each line
    assert html.count("color:#9b9b9b") == 2  # last word of each line
    assert "color:#cdcdcd" in html  # the middle word of the first line


def test_words_keep_line_breaks() -> None:
    assert "<br>" in overview.words("Is someone there\nAnd how sure")


def test_the_seed_line_follows_the_model_table() -> None:
    assert (
        overview.seed_line([{"seeds": 1}, {"seeds": 1}])
        == "Single training seed per model"
    )
    assert overview.seed_line([{"seeds": 2}, {"seeds": 1}]) == (
        "Up to 2 training seeds per model, ranges on the Models page"
    )


def test_navigation_puts_try_it_last() -> None:
    from demo import nav

    assert nav.ORDER[0] == "overview" and nav.ORDER[-1] == "try"
    assert sorted(nav.ORDER) == ["dataset", "models", "overview", "try"]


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
