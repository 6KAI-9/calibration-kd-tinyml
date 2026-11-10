"""Task 1.5: `src/train.py` — config-driven training, no hardcoded hyperparameters.

The recipe is the MLPerf VWW reference's (`train_vww.py` at `4addd0f`, transcribed here):
Adam, batch 32, three stages of 20 / 10 / 20 epochs at 1e-3 / 5e-4 / 2.5e-4, a fresh
optimizer per stage (the reference recompiles each stage). Training runs on synthetic
shards built by the real manifest builder, so the whole path — loader, augmentation,
student, optimizer — is exercised, including end-to-end determinism of the trained weights.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src import train
from tests.test_loader import TRAIN_0, TRAIN_1, _fixture, _manifest

REPO = Path(__file__).resolve().parents[1]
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
    assert prov["determinism"]["TF_CUDNN_DETERMINISTIC"] == "1"
    assert "--xla_gpu_deterministic_ops=true" in prov["determinism"]["XLA_FLAGS"]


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


# --- checkpoint and resume: a crash must not change the trained model ---

RESUMABLE = train.TrainConfig(
    optimizer="adam", batch_size=4, stages=(train.Stage(2, 1e-3), train.Stage(2, 5e-4))
)
STEM = "baseline_s1_fp32"


class _Crash(Exception):
    """Stands in for the process dying before epoch ``k`` starts."""


def _run_resumable(frame: tuple[dict[str, Any], Path], out: Path) -> dict[str, Any]:
    manifest, data_dir = frame
    return train.run_training(
        RESUMABLE, manifest, data_dir, out, seed=1, cell="baseline", head="softmax",
        splits=("wv_train_quality", "wv_validation"),
    )  # fmt: skip


def _state(path: Path) -> list[np.ndarray]:
    """Weights and optimizer variables of a saved model, in a fixed order."""
    import keras

    model = keras.saving.load_model(path)
    optimizer = [np.asarray(v) for v in model.optimizer.variables]
    return [*model.get_weights(), *optimizer]


def _identical(a: list[np.ndarray], b: list[np.ndarray]) -> bool:
    return all(x.tobytes() == y.tobytes() for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize(
    "k",
    [
        pytest.param(1, id="mid_stage_optimizer_restored"),
        pytest.param(2, id="stage_boundary_optimizer_fresh"),
        pytest.param(3, id="last_epoch"),
    ],
)
def test_resuming_at_epoch_k_matches_an_unbroken_run(
    frame: tuple[dict[str, Any], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    k: int,
) -> None:
    unbroken = _run_resumable(frame, tmp_path / "unbroken")

    seeds = train.epoch_seeds

    def crash_at_k(seed: int, epoch: int) -> tuple[int, int]:
        if epoch == k:
            raise _Crash
        return seeds(seed, epoch)

    with monkeypatch.context() as patched:
        patched.setattr(train, "epoch_seeds", crash_at_k)
        with pytest.raises(_Crash):
            _run_resumable(frame, tmp_path / "broken")
    assert not (tmp_path / "broken" / f"{STEM}.keras").exists()

    resumed = _run_resumable(frame, tmp_path / "broken")
    assert resumed["epochs"] == unbroken["epochs"]
    assert resumed["provenance"]["resumed_after_epochs"] == [k - 1]
    assert _identical(
        _state(tmp_path / "broken" / f"{STEM}.keras"),
        _state(tmp_path / "unbroken" / f"{STEM}.keras"),
    )


CHILD = """
import json, os, sys
from pathlib import Path
from src import train

manifest = json.loads(Path(sys.argv[1]).read_text("utf-8"))
kill_at = int(sys.argv[4])
seeds = train.epoch_seeds
def die_at(seed, epoch):
    if epoch == kill_at:
        os._exit(42)
    return seeds(seed, epoch)
train.epoch_seeds = die_at
config = train.TrainConfig("adam", 4, (train.Stage(2, 1e-3), train.Stage(2, 5e-4)))
train.run_training(
    config, manifest, Path(sys.argv[2]), Path(sys.argv[3]), seed=1, cell="baseline",
    head="softmax", splits=("wv_train_quality", "wv_validation"),
)
"""


def _child(
    frame: tuple[dict[str, Any], Path], out: Path, kill_at: int
) -> subprocess.CompletedProcess[str]:
    """Train in a fresh CPU-only process, dying hard before epoch ``kill_at``."""
    manifest_file = out.parent / "manifest.json"
    manifest_file.write_text(json.dumps(frame[0]), "utf-8")
    env = {**os.environ, "PYTHONPATH": str(REPO), "CUDA_VISIBLE_DEVICES": ""}
    return subprocess.run(
        [sys.executable, "-c", CHILD, str(manifest_file), str(frame[1]), str(out), str(kill_at)],
        check=False, capture_output=True, text=True, cwd=REPO, env=env, timeout=600,
    )  # fmt: skip


def test_a_hard_kill_then_a_fresh_process_matches_an_unbroken_run(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    """What a real crash does: no cleanup, and nothing shared in memory across the resume."""
    never = 99
    assert _child(frame, tmp_path / "broken", kill_at=1).returncode == 42
    done = _child(frame, tmp_path / "broken", kill_at=never)
    assert done.returncode == 0, done.stderr
    unbroken = _child(frame, tmp_path / "unbroken", kill_at=never)
    assert unbroken.returncode == 0, unbroken.stderr
    assert _identical(
        _state(tmp_path / "broken" / f"{STEM}.keras"),
        _state(tmp_path / "unbroken" / f"{STEM}.keras"),
    )


def test_a_checkpoint_from_another_config_is_refused(
    frame: tuple[dict[str, Any], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeds = train.epoch_seeds

    def crash_at_one(seed: int, epoch: int) -> tuple[int, int]:
        if epoch == 1:
            raise _Crash
        return seeds(seed, epoch)

    with monkeypatch.context() as patched:
        patched.setattr(train, "epoch_seeds", crash_at_one)
        with pytest.raises(_Crash):
            _run_resumable(frame, tmp_path / "out")
    with pytest.raises(ValueError, match="config"):
        _run(frame, tmp_path / "out")


def test_evidential_training_waits_for_the_edl_loss(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    manifest, data_dir = frame
    with pytest.raises(ValueError, match="EDL"):
        train.run_training(
            TINY, manifest, data_dir, tmp_path, seed=1, cell="baseline", head="evidential",
            splits=("wv_train_quality", "wv_validation"),
        )  # fmt: skip


def test_the_teacher_opt_out_cannot_reach_student_training(
    frame: tuple[dict[str, Any], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CKD_TEACHER_NO_DETERMINISM", "1")
    with pytest.raises(RuntimeError, match="student training requires"):
        _run(frame, tmp_path / "out")


# --- KD student (tasks 2.6/2.7) ---


def _kd_setup(frame: tuple[dict[str, Any], Path], root: Path) -> train.KDSetup:
    """A real cache from a toy teacher with a ``logits`` layer, for the fixture's 12 records."""
    import keras
    import tensorflow as tf

    from src import logit_cache
    from src.data import loader

    manifest, _ = frame
    records = loader.split_records(manifest, "wv_train_quality")
    keras.utils.set_random_seed(3)
    x = keras.Input((4, 4, 3))
    z = keras.layers.Dense(2, name="logits")(keras.layers.Flatten()(x))
    teacher_model = keras.Model(x, keras.layers.Softmax()(z))
    teacher = root / "teacher_a_s1_fp32.keras"
    teacher_model.save(teacher)
    images = np.random.default_rng(0).normal(size=(12, 4, 4, 3)).astype(np.float32)
    ds = tf.data.Dataset.from_tensor_slices((images, records.labels)).batch(5)
    cache = logit_cache.build(teacher_model, ds, records, teacher, root / "logits")
    return train.KDSetup(teacher=teacher, cache=cache, temperature=4.0, lambda_kd=0.5)


def _run_kd(
    frame: tuple[dict[str, Any], Path], out: Path, kd: train.KDSetup
) -> dict[str, Any]:
    manifest, data_dir = frame
    return train.run_training(
        TINY, manifest, data_dir, out, seed=1, cell="c1", head="softmax",
        splits=("wv_train_quality", "wv_validation"), kd=kd,
    )  # fmt: skip


def test_kd_training_records_teacher_and_cache_in_provenance(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    from src import logit_cache

    kd = _kd_setup(frame, tmp_path)
    history = _run_kd(frame, tmp_path / "out", kd)
    prov = history["provenance"]["kd"]
    assert prov["teacher_sha256"] == logit_cache.sha256(kd.teacher)
    assert prov["cache_sha256"] == logit_cache.sha256(kd.cache)
    assert (prov["temperature"], prov["lambda_kd"]) == (4.0, 0.5)
    assert prov["target"] == "softmax"
    assert (tmp_path / "out" / "c1_s1_fp32.keras").is_file()
    for epoch in history["epochs"]:
        assert np.isfinite([epoch["loss"], epoch["val_loss"], epoch["accuracy"]]).all()


def test_kd_training_is_byte_deterministic(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    import keras

    kd = _kd_setup(frame, tmp_path)
    _run_kd(frame, tmp_path / "a", kd)
    _run_kd(frame, tmp_path / "b", kd)
    a = keras.saving.load_model(tmp_path / "a" / "c1_s1_fp32.keras").get_weights()
    b = keras.saving.load_model(tmp_path / "b" / "c1_s1_fp32.keras").get_weights()
    assert all(x.tobytes() == y.tobytes() for x, y in zip(a, b, strict=True))


def test_kd_training_refuses_a_tampered_cache(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    from src import logit_cache

    kd = _kd_setup(frame, tmp_path)
    with kd.cache.open("ab") as fh:
        fh.write(b"x")
    with pytest.raises(logit_cache.CacheMismatch):
        _run_kd(frame, tmp_path / "out", kd)


def test_kd_differs_from_plain_training(
    frame: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    """The teacher term reaches the gradients: same seed, different trained weights."""
    import keras

    _run(frame, tmp_path / "plain")
    _run_kd(frame, tmp_path / "kd", _kd_setup(frame, tmp_path))
    a = keras.saving.load_model(
        tmp_path / "plain" / "baseline_s1_fp32.keras"
    ).get_weights()
    b = keras.saving.load_model(tmp_path / "kd" / "c1_s1_fp32.keras").get_weights()
    assert any(x.tobytes() != y.tobytes() for x, y in zip(a, b, strict=True))


def test_the_cli_reads_tau_and_lambda_from_the_schema_and_finds_the_cache() -> None:
    import yaml

    schema = yaml.safe_load(train.SCHEMA.read_text("utf-8"))
    teacher = Path("artifacts/teacher_a_s1_fp32.keras")
    kd = train.kd_from_cli(teacher, schema)
    assert kd is not None
    assert kd.cache == train.REPO / "artifacts" / "logits" / "teacher_a_s1_fp32.npz"
    assert (kd.temperature, kd.lambda_kd) == (
        float(schema["kd"]["temperature"]),
        float(schema["kd"]["lambda_kd"]),
    )
    assert train.kd_from_cli(None, schema) is None


def test_the_cli_refuses_a_teacher_when_kd_is_disabled() -> None:
    with pytest.raises(ValueError, match="kd.enabled"):
        train.kd_from_cli(Path("t.keras"), {"kd": {"enabled": False}})
