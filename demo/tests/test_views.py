"""The Models table: seed-1 values, plus the range over seeds once a second seed exists."""

from __future__ import annotations

from demo import views


def _row(seeds: list[int]) -> dict:
    split = {
        "accuracy": 0.8024, "auc": 0.8791, "nll": 0.5135, "ece_top_label": 0.0895,
        "ece_positive_class": 0.1152,
        "spread": {"seeds": seeds, "accuracy": [0.7916, 0.8024], "nll": [0.5, 0.52],
                   "ece_top_label": [0.0521, 0.0895], "ece_positive_class": [0.1, 0.12]},
    }  # fmt: skip
    return {"key": "c1_int8", "label": "KD student C1, INT8", "precision": "INT8",
            "on_device": True, "arch": "MobileNetV1", "size_kb": 319.1, "params": 221794,
            "seeds": len(seeds), "vww_test": split, "wv_validation": split}  # fmt: skip


def test_two_seeds_show_their_range() -> None:
    flat = views._flat(_row([1, 2]), None)
    assert flat["Seeds"] == 2
    assert flat["WV val acc, range"] == "0.7916 to 0.8024"
    assert flat["ECE top-label, range"] == "0.0521 to 0.0895"


def test_one_seed_shows_no_range() -> None:
    flat = views._flat(_row([1]), None)
    assert flat["WV val acc, range"] == "one seed"
    assert flat["ECE top-label, range"] == "one seed"
