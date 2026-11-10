"""Teacher training: staged fine-tune, online best-accuracy selection that survives a crash."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from src import checkpoint, train_teacher
from tests.conftest import release_keras_memory
from tests.test_loader import TRAIN_0, _fixture, _manifest

pytestmark = pytest.mark.heavy

VAL_0 = "data/validation-00000-of-00011.parquet"
TINY = train_teacher.TeacherConfig(
    batch_size=2,
    accumulation_steps=2,
    mixed_precision=False,
    stages=(
        train_teacher.TeacherStage(1, 1e-3, backbone_trainable=False),
        train_teacher.TeacherStage(1, 1e-4, backbone_trainable=True),
    ),
)


def test_schema_recipe_reaches_an_effective_batch_of_128() -> None:
    cfg = train_teacher.TeacherConfig.from_schema()
    assert cfg.batch_size * cfg.accumulation_steps >= 128
    assert cfg.stages[0].backbone_trainable is False
    assert all(s.backbone_trainable for s in cfg.stages[1:])


def test_an_effective_batch_under_128_is_refused_outside_tests() -> None:
    with pytest.raises(ValueError, match="effective batch"):
        train_teacher.TeacherConfig(
            batch_size=32,
            accumulation_steps=2,
            mixed_precision=False,
            stages=TINY.stages,
            minimum_effective_batch=128,
        )


def test_plan_marks_a_fresh_optimizer_at_each_stage() -> None:
    assert train_teacher.epoch_plan(TINY) == [
        (0, 1e-3, True, False),
        (1, 1e-4, True, True),
    ]


def test_selection_takes_the_first_of_equal_best_epochs() -> None:
    epochs = [{"epoch": 0, "val_accuracy": 0.5}, {"epoch": 1, "val_accuracy": 0.7},
              {"epoch": 2, "val_accuracy": 0.7}, {"epoch": 3, "val_accuracy": 0.6}]  # fmt: skip
    assert train_teacher.best_epoch(epochs) == 1


def test_selection_on_no_epochs_is_none() -> None:
    assert train_teacher.best_epoch([]) is None


@pytest.fixture(autouse=True)
def _release_after_each_run() -> Iterator[None]:
    """Each test here compiles a full ResNet-50."""
    yield
    release_keras_memory()


@pytest.fixture
def frame(tmp_path: Path) -> tuple[dict[str, Any], Path]:
    fixture = _fixture(
        tmp_path,
        {
            TRAIN_0: ([0, 40, 80, 120], [0, 1, 0, 1]),
            VAL_0: ([10, 90, 170, 250], [0, 1, 0, 1]),
        },
    )
    manifest = _manifest(fixture)
    columns = manifest["splits"]["validation"]["columns"]
    # Positive rows: one near (in the frame), one far (out of it).
    columns["near"], columns["medium_distance"], columns["far"] = (
        [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1],
    )  # fmt: skip
    return manifest, tmp_path


def _run(frame: tuple[dict[str, Any], Path], out: Path) -> dict[str, Any]:
    manifest, data_dir = frame
    return train_teacher.run_teacher(
        TINY, manifest, data_dir, out, seed=1, cell="teacher_a", objective="ce", weights=None,
    )  # fmt: skip


def test_a_run_selects_and_writes_the_best_epoch(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    out = tmp_path / "out"
    history = _run(frame, out)
    assert [e["epoch"] for e in history["epochs"]] == [0, 1]
    assert history["selected_epoch"] == train_teacher.best_epoch(history["epochs"])
    assert (
        history["provenance"]["selection"] == "best val_accuracy, in-definition frame"
    )
    assert history["provenance"]["frame_n"] == 3  # four rows minus the far positive
    assert (out / "teacher_a_s1_fp32.keras").is_file()
    written = json.loads((out / "teacher_a_s1_fp32.history.json").read_text())
    assert written == history
    assert all("seconds" in e for e in history["epochs"])


def test_a_crash_right_after_commit_cannot_lose_the_best(tmp_path: Path) -> None:
    """The last committed epoch is the best one, and its copy never happened."""
    state = tmp_path / "state"
    state.mkdir()
    (state / "epoch_003.keras").write_text("weights of epoch 3")
    best = tmp_path / "best.keras"
    best.write_text("weights of epoch 1")
    saved = checkpoint.Checkpoint(state / "epoch_003.keras", 4, {}, [
        {"epoch": 1, "val_accuracy": 0.5}, {"epoch": 3, "val_accuracy": 0.9},
    ])  # fmt: skip
    train_teacher.restore_best(saved, best)
    assert best.read_text() == "weights of epoch 3"


def test_a_resume_leaves_an_older_best_alone(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    (state / "epoch_003.keras").write_text("weights of epoch 3")
    best = tmp_path / "best.keras"
    best.write_text("weights of epoch 1")
    saved = checkpoint.Checkpoint(state / "epoch_003.keras", 4, {}, [
        {"epoch": 1, "val_accuracy": 0.9}, {"epoch": 3, "val_accuracy": 0.5},
    ])  # fmt: skip
    train_teacher.restore_best(saved, best)
    assert best.read_text() == "weights of epoch 1"


def test_a_run_killed_after_its_first_epoch_resumes_from_it(
    frame: tuple[dict[str, Any], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    original = checkpoint.save

    def save_then_die(model: Any, directory: Path, prov: Any, epochs: Any) -> None:
        original(model, directory, prov, epochs)
        raise KeyboardInterrupt

    monkeypatch.setattr(checkpoint, "save", save_then_die)
    with pytest.raises(KeyboardInterrupt):
        _run(frame, out)
    monkeypatch.setattr(checkpoint, "save", original)
    history = _run(frame, out)
    assert [e["epoch"] for e in history["epochs"]] == [0, 1]
    assert history["provenance"]["resumed_after_epochs"] == [0]
    assert (out / "teacher_a_s1_fp32.keras").is_file()


def test_a_mixed_precision_accumulating_run_survives_a_resume(
    frame: tuple[dict[str, Any], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real recipe's combination: mixed precision, accumulation, and a reload mid-stage."""
    manifest, data_dir = frame
    cfg = train_teacher.TeacherConfig(
        2, 2, True, (train_teacher.TeacherStage(2, 1e-4, backbone_trainable=True),)
    )
    out = tmp_path / "out"
    original = checkpoint.save

    def save_then_die(model: Any, directory: Path, prov: Any, epochs: Any) -> None:
        original(model, directory, prov, epochs)
        raise KeyboardInterrupt

    run = {"seed": 1, "cell": "teacher_a", "objective": "ce", "weights": None}
    monkeypatch.setattr(checkpoint, "save", save_then_die)
    with pytest.raises(KeyboardInterrupt):
        train_teacher.run_teacher(cfg, manifest, data_dir, out, **run)
    monkeypatch.setattr(checkpoint, "save", original)
    history = train_teacher.run_teacher(cfg, manifest, data_dir, out, **run)
    assert [e["epoch"] for e in history["epochs"]] == [0, 1]


def _run_b(
    frame: tuple[dict[str, Any], Path], out: Path, floor: float
) -> dict[str, Any]:
    manifest, data_dir = frame
    return train_teacher.run_teacher(
        TINY, manifest, data_dir, out, seed=1, cell="teacher_b", objective="focal",
        weights=None, floor=floor,
    )  # fmt: skip


def test_a_focal_run_records_frame_ece_and_selects_on_it(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    history = _run_b(frame, tmp_path / "out", floor=0.0)
    assert all(0.0 <= e["val_ece"] <= 1.0 for e in history["epochs"])
    assert history["selected_epoch"] == train_teacher.best_calibrated_epoch(
        history["epochs"], 0.0
    )
    assert history["provenance"]["selection"] == train_teacher.SELECTION_B
    assert history["provenance"]["accuracy_floor"] == 0.0
    assert (tmp_path / "out" / "teacher_b_s1_fp32.keras").is_file()


def test_a_focal_run_with_no_epoch_inside_the_floor_selects_nothing(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    history = _run_b(frame, tmp_path / "out", floor=1.1)
    assert history["selected_epoch"] is None
    assert not (tmp_path / "out" / "teacher_b_s1_fp32.keras").exists()


def test_focal_needs_a_floor_and_ce_refuses_one(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    manifest, data_dir = frame
    with pytest.raises(ValueError, match="floor"):
        train_teacher.run_teacher(
            TINY, manifest, data_dir, tmp_path, seed=1, cell="teacher_b",
            objective="focal", weights=None,
        )  # fmt: skip
    with pytest.raises(ValueError, match="floor"):
        train_teacher.run_teacher(
            TINY, manifest, data_dir, tmp_path, seed=1, cell="teacher_a",
            objective="ce", weights=None, floor=0.5,
        )  # fmt: skip
