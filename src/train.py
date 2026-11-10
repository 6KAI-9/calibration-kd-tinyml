"""Config-driven student training (task 1.5). Every hyperparameter comes from the config.

The recipe lives in ``configs/experiment_schema.yaml`` under ``train`` — for the P1 baseline,
the MLPerf VWW reference's own (``train_vww.py`` at ``4addd0f``): Adam, stages of
20 / 10 / 20 epochs at 1e-3 / 5e-4 / 2.5e-4, with a **fresh optimizer per stage**, as the
reference recompiles the model for each stage (DECISIONS.md 2026-10-29 amendments).

Determinism: initial weights are a function of the seed (``src/models/student.py``); each
epoch's read order and augmentation come from seeds derived from (run seed, epoch)
(``epoch_seeds``); GPU kernels run under the flags in ``src/determinism.py``. Same seed ⇒
byte-identical trained weights (tested, and ``scripts/verify_training_determinism.py`` on real
shards).

Every finished epoch is checkpointed under ``{out}/checkpoints/{stem}/`` (``src/checkpoint.py``),
and running the same command again continues from the latest one. Because the seeds depend only
on (run seed, epoch) and the optimizer state is restored, a resumed run ends byte-identical to
an unbroken one (tested, including after a hard kill).

Usage (inside WSL, from the repo root, after ``source scripts/env.sh``):
    python -m src.train --cell baseline --head softmax [--seed 1] [--out artifacts]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import keras
import numpy as np
import tensorflow as tf
import yaml

from src import checkpoint, determinism, logit_cache
from src.data import loader
from src.data.augment import AugmentConfig
from src.losses.kd import KDLoss, kd_accuracy
from src.models.student import RESOLUTION, build_student

REPO = Path(__file__).resolve().parents[1]
SCHEMA = REPO / "configs" / "experiment_schema.yaml"
OPTIMIZERS = ("adam",)


@dataclass(frozen=True)
class Stage:
    """A run of ``epochs`` at one learning rate, with a fresh optimizer at its start."""

    epochs: int
    learning_rate: float


@dataclass(frozen=True)
class TrainConfig:
    """The ``train`` section of the experiment schema."""

    optimizer: str
    batch_size: int
    stages: tuple[Stage, ...]

    def __post_init__(self) -> None:
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(
                f"optimizer must be one of {OPTIMIZERS}, got {self.optimizer!r}"
            )
        if not self.stages or any(
            s.epochs < 1 or s.learning_rate <= 0 for s in self.stages
        ):
            raise ValueError(
                f"need at least one stage with epochs >= 1, lr > 0: {self.stages}"
            )
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")

    @classmethod
    def from_schema(cls, path: Path = SCHEMA) -> TrainConfig:
        with path.open(encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)["train"]
        stages = tuple(
            Stage(int(s["epochs"]), float(s["learning_rate"])) for s in cfg["stages"]
        )
        return cls(str(cfg["optimizer"]), int(cfg["batch_size"]), stages)


@dataclass(frozen=True)
class KDSetup:
    """Softmax KD from one teacher's hashed logit cache (tasks 2.6, 2.7; ROADMAP §9.4)."""

    teacher: Path
    cache: Path
    temperature: float
    lambda_kd: float


def epoch_plan(cfg: TrainConfig) -> list[tuple[int, float, bool]]:
    """``(epoch, learning rate, fresh optimizer?)`` for every epoch of the run."""
    plan: list[tuple[int, float, bool]] = []
    for stage in cfg.stages:
        for i in range(stage.epochs):
            plan.append((len(plan), stage.learning_rate, i == 0))
    return plan


def epoch_seeds(seed: int, epoch: int) -> tuple[int, int]:
    """``(shuffle_seed, augment_seed)`` for one epoch, derived from (run seed, epoch)."""
    shuffle, augment = np.random.SeedSequence([seed, epoch]).generate_state(2).tolist()
    return int(shuffle), int(augment)


def manifest_sha256(manifest: dict[str, Any]) -> str:
    """SHA-256 of the manifest's canonical serialisation — the bytes
    ``scripts/build_manifest.py`` writes, so it equals the file's hash."""
    text = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256((text + "\n").encode("ascii")).hexdigest()


def _git_sha() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def run_training(
    cfg: TrainConfig,
    manifest: dict[str, Any],
    data_dir: Path,
    out_dir: Path,
    *,
    seed: int,
    cell: str,
    head: str,
    splits: tuple[str, str],
    kd: KDSetup | None = None,
) -> dict[str, Any]:
    """Train one student, or continue it from its latest checkpoint; write
    ``{cell}_s{seed}_fp32.keras`` and its ``.history.json``.

    With ``kd``, training targets carry the teacher's cached logits and the loss is softmax KD;
    validation still scores plain CE, so ``val_loss`` is the validation NLL."""
    train_split, val_split = splits
    determinism.require_active()
    train_records = loader.split_records(manifest, train_split)
    val_records = loader.split_records(manifest, val_split)
    if head != "softmax":
        raise ValueError(
            f"head {head!r}: evidential training needs the EDL loss (task 3.1)"
        )
    keras.utils.set_random_seed(seed)
    stem = f"{cell}_s{seed}_fp32"
    config = asdict(cfg)
    config["stages"] = list(config["stages"])  # JSON-native: return equals the file
    provenance: dict[str, Any] = {
        "cell": cell, "seed": seed, "head": head, "precision": "fp32",
        "splits": list(splits), "manifest_sha256": manifest_sha256(manifest),
        "git_commit": _git_sha(), "tf_version": tf.__version__, "config": config,
        "determinism": determinism.describe(),
    }  # fmt: skip
    teacher_logits = None
    if kd is not None:
        teacher_logits = logit_cache.load(kd.cache, kd.teacher, train_records)
        provenance["kd"] = {
            "target": "softmax", "teacher": kd.teacher.name,
            "teacher_sha256": logit_cache.sha256(kd.teacher), "cache": kd.cache.name,
            "cache_sha256": logit_cache.sha256(kd.cache),
            "temperature": kd.temperature, "lambda_kd": kd.lambda_kd,
        }  # fmt: skip
    state_dir = out_dir / "checkpoints" / stem
    saved = checkpoint.latest(state_dir)
    epochs: list[dict[str, Any]] = []
    if saved is None:
        model = build_student(head, seed=seed)
    else:
        checkpoint.require_same_run(saved.provenance, provenance)
        model = keras.saving.load_model(saved.path)
        epochs = saved.epochs
        provenance = saved.provenance
        if saved.next_epoch < len(epoch_plan(cfg)):
            completed = saved.next_epoch - 1
            provenance["resumed_after_epochs"] = [
                *provenance.get("resumed_after_epochs", []), completed,
            ]  # fmt: skip
            print(f"resuming after epoch {completed} from {saved.path}", flush=True)
    augment = AugmentConfig.from_schema()
    val_ds = loader.make_dataset(
        manifest, val_records, data_dir, RESOLUTION, cfg.batch_size
    )
    for epoch, learning_rate, fresh in epoch_plan(cfg)[len(epochs) :]:
        if fresh:
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                **_objective(kd),
            )
        shuffle_seed, augment_seed = epoch_seeds(seed, epoch)
        train_ds = loader.make_dataset(
            manifest, train_records, data_dir, RESOLUTION, cfg.batch_size,
            shuffle_seed=shuffle_seed, augment_config=augment, augment_seed=augment_seed,
            teacher_logits=teacher_logits,
        )  # fmt: skip
        fit = model.fit(train_ds, epochs=1, verbose=0).history
        val = model.evaluate(val_ds, verbose=0, return_dict=True)
        epochs.append(
            {"epoch": epoch, "learning_rate": learning_rate, "loss": float(fit["loss"][-1]),
             "accuracy": float(fit["accuracy"][-1]), "val_loss": float(val["loss"]),
             "val_accuracy": float(val["accuracy"])}
        )  # fmt: skip
        print(json.dumps(epochs[-1]), flush=True)
        checkpoint.save(model, state_dir, provenance, epochs)
    history = {"provenance": provenance, "epochs": epochs}
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / f"{stem}.keras")
    (out_dir / f"{stem}.history.json").write_text(
        json.dumps(history, indent=2), "utf-8"
    )
    return history


def kd_from_cli(teacher: Path | None, schema: dict[str, Any]) -> KDSetup | None:
    """``--teacher`` to a KD setup: τ and λ from the schema's ``kd`` section, the cache by name."""
    if teacher is None:
        return None
    section = schema["kd"]
    if not section.get("enabled", False):
        raise ValueError("a teacher was given but kd.enabled is false in the schema")
    return KDSetup(
        teacher=teacher,
        cache=REPO / "artifacts" / "logits" / f"{teacher.stem}.npz",
        temperature=float(section["temperature"]),
        lambda_kd=float(section["lambda_kd"]),
    )


def _objective(kd: KDSetup | None) -> dict[str, Any]:
    """Loss and metrics for ``compile``: the baseline's CE, or softmax KD."""
    if kd is None:
        return {
            "loss": keras.losses.SparseCategoricalCrossentropy(),
            "metrics": ["accuracy"],
        }
    return {
        "loss": KDLoss(temperature=kd.temperature, lambda_kd=kd.lambda_kd),
        "metrics": [keras.metrics.MeanMetricWrapper(kd_accuracy, name="accuracy")],
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: train from the experiment schema against the locked manifest."""
    with SCHEMA.open(encoding="utf-8") as fh:
        schema = yaml.safe_load(fh)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=int(schema["run"]["seed"]))
    parser.add_argument("--cell", default=str(schema["run"]["cell"]))
    parser.add_argument("--head", default=str(schema["model"]["head"]))
    parser.add_argument("--out", type=Path, default=REPO / "artifacts")
    parser.add_argument("--data-dir", type=Path, default=loader.DATA_DIR)
    parser.add_argument(
        "--teacher", type=Path, default=None, help="KD from this teacher"
    )
    args = parser.parse_args(argv)
    kd = kd_from_cli(args.teacher, schema)
    manifest = loader.read_manifest()
    if manifest_sha256(manifest) != loader.locked_manifest_sha256():
        raise RuntimeError("canonical manifest hash differs from the locked file hash")
    splits = (str(schema["data"]["train_split"]), str(schema["data"]["val_split"]))
    run_training(
        TrainConfig.from_schema(), manifest, args.data_dir, args.out,
        seed=args.seed, cell=args.cell, head=args.head, splits=splits, kd=kd,
    )  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
