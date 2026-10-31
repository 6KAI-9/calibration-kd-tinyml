"""Task 1.5: `src/train.py` — config-driven training, no hardcoded hyperparameters.

The recipe is the MLPerf VWW reference's (`train_vww.py` at `4addd0f`, transcribed here):
Adam, batch 32, three stages of 20 / 10 / 20 epochs at 1e-3 / 5e-4 / 2.5e-4, a fresh
optimizer per stage (the reference recompiles each stage). Training runs on synthetic
shards built by the real manifest builder, so the whole path — loader, augmentation,
student, optimizer — is exercised, including end-to-end determinism of the trained weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src import train
from tests.test_loader import TRAIN_0, TRAIN_1, _fixture, _manifest

VAL_0 = "data/validation-00000-of-00011.parquet"
REFERENCE_STAGES = [(20, 1e-3), (10, 5e-4), (20, 2.5e-4)]


def test_schema_carries_the_reference_recipe() -> None:
    cfg = train.TrainConfig.from_schema()
    assert cfg.optimizer == "adam"
    assert cfg.batch_size == 32
    assert [(s.epochs, s.learning_rate) for s in cfg.stages] == REFERENCE_STAGES


def test_epoch_plan_flattens_the_stages() -> None:
    cfg = train.TrainConfig.from_schema()
    plan = train.epoch_plan(cfg)
    assert len(plan) == 50
    assert [lr for _, lr, _ in plan[:21]] == [1e-3] * 20 + [5e-4]
    assert [fresh for _, _, fresh in plan].count(True) == 3  # optimizer reset per stage
    assert [epoch for epoch, _, _ in plan] == list(range(50))


def test_epoch_seeds_are_deterministic_and_distinct() -> None:
    seeds = {train.epoch_seeds(1, e) for e in range(50)}
    assert len(seeds) == 50
    assert train.epoch_seeds(1, 3) == train.epoch_seeds(1, 3)
    assert train.epoch_seeds(1, 3) != train.epoch_seeds(2, 3)


def test_stage_validation() -> None:
    with pytest.raises(ValueError, match="stage"):
        train.TrainConfig(optimizer="adam", batch_size=4, stages=())
    with pytest.raises(ValueError, match="optimizer"):
        train.TrainConfig(optimizer="sgd", batch_size=4, stages=(train.Stage(1, 1e-3),))


# --- end to end on fixtures ---

TINY = train.TrainConfig(
    optimizer="adam", batch_size=4, stages=(train.Stage(1, 1e-3), train.Stage(1, 5e-4))
)


@pytest.fixture
def frame(tmp_path: Path) -> tuple[dict[str, Any], Path]:
    fixture = _fixture(
        tmp_path,
        {
            TRAIN_0: ([0, 40, 80, 120, 160, 200], [0, 1, 0, 1, 0, 1]),
            TRAIN_1: ([20, 60, 100, 140, 180, 220], [1, 0, 1, 0, 1, 0]),
            VAL_0: ([10, 90, 170, 250], [0, 1, 0, 1]),
        },
    )
    return _manifest(fixture), tmp_path


def _run(
    frame: tuple[dict[str, Any], Path], out: Path, seed: int = 1
) -> dict[str, Any]:
    manifest, data_dir = frame
    return train.run_training(
        TINY, manifest, data_dir, out, seed=seed, cell="baseline", head="softmax",
        splits=("wv_train_quality", "wv_validation"),
    )  # fmt: skip


def test_training_writes_the_checkpoint_and_history(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    history = _run(frame, tmp_path / "out")
    assert (tmp_path / "out" / "baseline_s1_fp32.keras").is_file()
    written = json.loads(
        (tmp_path / "out" / "baseline_s1_fp32.history.json").read_text()
    )
    assert written == history
    assert [e["epoch"] for e in history["epochs"]] == [0, 1]
    assert [e["learning_rate"] for e in history["epochs"]] == [1e-3, 5e-4]
    for epoch in history["epochs"]:
        assert {"loss", "val_loss", "val_accuracy"} <= set(epoch)


def test_history_records_provenance(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    prov = _run(frame, tmp_path / "out")["provenance"]
    assert (
        prov["cell"] == "baseline" and prov["seed"] == 1 and prov["head"] == "softmax"
    )
    assert len(prov["git_commit"]) == 40 and len(prov["manifest_sha256"]) == 64
    assert prov["tf_version"] and prov["config"]["batch_size"] == 4


def test_training_is_byte_deterministic_end_to_end(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    """Same seed ⇒ byte-identical trained weights: loader, augmentation, init and kernels."""
    import keras

    _run(frame, tmp_path / "a")
    _run(frame, tmp_path / "b")
    a = keras.saving.load_model(tmp_path / "a" / "baseline_s1_fp32.keras").get_weights()
    b = keras.saving.load_model(tmp_path / "b" / "baseline_s1_fp32.keras").get_weights()
    assert all(x.tobytes() == y.tobytes() for x, y in zip(a, b, strict=True))


def test_seed_changes_the_trained_weights(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    import keras

    _run(frame, tmp_path / "a", seed=1)
    _run(frame, tmp_path / "b", seed=2)
    a = keras.saving.load_model(tmp_path / "a" / "baseline_s1_fp32.keras").get_weights()
    b = keras.saving.load_model(tmp_path / "b" / "baseline_s2_fp32.keras").get_weights()
    assert any(not np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_training_refuses_a_sealed_validation_split(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    """`src/train.py` is on the stack, so the sealing guard fires (§6.4)."""
    manifest, data_dir = frame
    with pytest.raises(RuntimeError, match="sealed"):
        train.run_training(
            TINY, manifest, data_dir, tmp_path, seed=1, cell="baseline", head="softmax",
            splits=("wv_train_quality", "wv_test"),
        )  # fmt: skip


def test_evidential_training_waits_for_the_edl_loss(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    manifest, data_dir = frame
    with pytest.raises(ValueError, match="EDL"):
        train.run_training(
            TINY, manifest, data_dir, tmp_path, seed=1, cell="baseline", head="evidential",
            splits=("wv_train_quality", "wv_validation"),
        )  # fmt: skip
