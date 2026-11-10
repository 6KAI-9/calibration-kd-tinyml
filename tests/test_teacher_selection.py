"""Teacher B's online selection (DECISIONS.md 2026-11-02, revised): the lowest validation top-label
adaptive-15 ECE among epochs within 1.0 point of Teacher A seed s's selected accuracy."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import train_teacher


def _e(epoch: int, acc: float, ece: float) -> dict[str, float]:
    return {"epoch": epoch, "val_accuracy": acc, "val_ece": ece}


def test_lowest_ece_among_epochs_inside_the_floor() -> None:
    epochs = [_e(0, 0.90, 0.010), _e(1, 0.93, 0.030), _e(2, 0.925, 0.020)]
    assert (
        train_teacher.best_calibrated_epoch(epochs, floor=0.92) == 2
    )  # epoch 0 is outside


def test_ties_take_the_earliest() -> None:
    epochs = [_e(0, 0.95, 0.02), _e(1, 0.95, 0.02)]
    assert train_teacher.best_calibrated_epoch(epochs, floor=0.9) == 0


def test_no_epoch_inside_the_floor_selects_nothing() -> None:
    assert train_teacher.best_calibrated_epoch([_e(0, 0.80, 0.01)], floor=0.9) is None
    assert train_teacher.best_calibrated_epoch([], floor=0.9) is None


def test_the_floor_is_a_seeds_selected_accuracy_minus_one_point(tmp_path: Path) -> None:
    history = {
        "selected_epoch": 1,
        "epochs": [{"val_accuracy": 0.5}, {"val_accuracy": 0.93}],
    }
    (tmp_path / "teacher_a_s2_fp32.history.json").write_text(json.dumps(history))
    assert train_teacher.accuracy_floor(tmp_path, seed=2) == pytest.approx(0.92)


def test_a_missing_teacher_a_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Teacher A seed 3"):
        train_teacher.accuracy_floor(tmp_path, seed=3)


def test_teacher_a_that_selected_nothing_is_refused(tmp_path: Path) -> None:
    (tmp_path / "teacher_a_s1_fp32.history.json").write_text(
        json.dumps({"selected_epoch": None, "epochs": []})
    )
    with pytest.raises(ValueError, match="selected no epoch"):
        train_teacher.accuracy_floor(tmp_path, seed=1)


def test_focal_is_an_objective_now() -> None:
    assert "focal" in train_teacher.OBJECTIVES
