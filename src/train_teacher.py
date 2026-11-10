"""Teacher training (tasks 2.2-2.3): a staged fine-tune with online best-accuracy selection.

Stages come from ``teacher.train`` in the schema: head warm-up on a frozen backbone, then the
backbone released, with a fresh optimizer at each stage. Selection is best accuracy on the
in-definition validation frame (DECISIONS.md 2026-11-02), and runs online: the selected epoch's
weights are kept at ``{stem}.keras`` beside the rolling resume checkpoint, so no per-epoch weights
accumulate and selection survives a crash (``restore_best``).

Teachers train without the determinism flags; the hashed checkpoint and logit cache are the
reproducibility boundary (DECISIONS.md 2026-11-02). ``main`` refuses to run with the flags on.

Usage (inside WSL, from the repo root; ``make train-teacher`` is the normal way in):
    CKD_TEACHER_NO_DETERMINISM=1 python -m src.train_teacher --cell teacher_a --objective ce --seed 1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import keras
import numpy as np
import tensorflow as tf
import yaml

from src import checkpoint, determinism
from src.data import frames, loader
from src.data.augment import AugmentConfig
from src.losses.focal import FocalLoss
from src.metrics.ece import ADAPTIVE_BINS, ece_adaptive, top_label
from src.models import teachers
from src.train import _git_sha, epoch_seeds, manifest_sha256

REPO = Path(__file__).resolve().parents[1]
SCHEMA = REPO / "configs" / "experiment_schema.yaml"
OBJECTIVES = ("ce", "focal")
SELECTION = "best val_accuracy, in-definition frame"
SELECTION_B = (
    "lowest val top-label adaptive-15 ECE, in-definition frame, among epochs with "
    "val_accuracy >= Teacher A seed s selected accuracy - 0.01"
)
ACCURACY_MARGIN = (
    0.01  # "within 1.0%" read as one point absolute (DECISIONS.md 2026-11-10)
)
EFFECTIVE_BATCH = 128  # ROADMAP §14 task 2.2


@dataclass(frozen=True)
class TeacherStage:
    """A run of ``epochs`` at one learning rate, with a fresh optimizer at its start."""

    epochs: int
    learning_rate: float
    backbone_trainable: bool


@dataclass(frozen=True)
class TeacherConfig:
    """The fine-tune recipe. ``batch_size`` is the physical batch."""

    batch_size: int
    accumulation_steps: int
    mixed_precision: bool
    stages: tuple[TeacherStage, ...]
    minimum_effective_batch: int = 1

    def __post_init__(self) -> None:
        if self.batch_size * self.accumulation_steps < self.minimum_effective_batch:
            raise ValueError(
                f"effective batch {self.batch_size * self.accumulation_steps} is under "
                f"{self.minimum_effective_batch}"
            )
        if not self.stages:
            raise ValueError("need at least one stage")

    @classmethod
    def from_schema(cls, path: Path = SCHEMA) -> TeacherConfig:
        with path.open(encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)["teacher"]["train"]
        stages = tuple(
            TeacherStage(
                int(s["epochs"]),
                float(s["learning_rate"]),
                bool(s["backbone_trainable"]),
            )
            for s in cfg["stages"]
        )
        return cls(
            int(cfg["batch_size"]),
            int(cfg["accumulation_steps"]),
            bool(cfg["mixed_precision"]),
            stages,
            minimum_effective_batch=EFFECTIVE_BATCH,
        )


def epoch_plan(cfg: TeacherConfig) -> list[tuple[int, float, bool, bool]]:
    """``(epoch, learning rate, fresh optimizer?, backbone trainable?)`` for every epoch."""
    plan: list[tuple[int, float, bool, bool]] = []
    for stage in cfg.stages:
        for i in range(stage.epochs):
            plan.append(
                (len(plan), stage.learning_rate, i == 0, stage.backbone_trainable)
            )
    return plan


def best_epoch(epochs: list[dict[str, Any]]) -> int | None:
    """The epoch with the highest validation accuracy; the earliest of any tie."""
    if not epochs:
        return None
    return int(max(epochs, key=lambda e: (e["val_accuracy"], -e["epoch"]))["epoch"])


def best_calibrated_epoch(epochs: list[dict[str, Any]], floor: float) -> int | None:
    """Teacher B: lowest ``val_ece`` among epochs with ``val_accuracy >= floor``; earliest tie."""
    inside = [e for e in epochs if e["val_accuracy"] >= floor]
    if not inside:
        return None
    return int(min(inside, key=lambda e: (e["val_ece"], e["epoch"]))["epoch"])


def accuracy_floor(artifacts: Path, seed: int) -> float:
    """Teacher A seed ``seed``'s selected frame accuracy, minus the margin."""
    path = artifacts / f"teacher_a_s{seed}_fp32.history.json"
    if not path.is_file():
        raise FileNotFoundError(f"Teacher A seed {seed} must train first: {path}")
    history = json.loads(path.read_text("utf-8"))
    selected = history["selected_epoch"]
    if selected is None:
        raise ValueError(f"Teacher A seed {seed} selected no epoch")
    return float(history["epochs"][selected]["val_accuracy"]) - ACCURACY_MARGIN


def _selector(floor: float | None) -> Any:
    if floor is None:
        return best_epoch
    return lambda epochs: best_calibrated_epoch(epochs, floor)


def _copy_atomically(source: Path, target: Path) -> None:
    temporary = target.with_name(f"{target.stem}.tmp{target.suffix}")
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)


def restore_best(
    saved: checkpoint.Checkpoint, best_path: Path, select: Any = best_epoch
) -> None:
    """Repair a crash between committing an epoch and copying it as the new best.

    Only the newest epoch's copy can have been lost, and that epoch is still the checkpoint.
    """
    if select(saved.epochs) == int(saved.epochs[-1]["epoch"]):
        _copy_atomically(saved.path, best_path)


def _pretrained_sha(weights: str | None) -> str | None:
    """Hash of the cached ImageNet weights, so the starting point is pinned in provenance."""
    if weights is None:
        return None
    found = sorted((Path.home() / ".keras" / "models").glob("resnet50*notop*.h5"))
    return checkpoint_hash(found[-1]) if found else None


def checkpoint_hash(path: Path) -> str:
    """SHA-256 of a file."""
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_teacher(
    cfg: TeacherConfig,
    manifest: dict[str, Any],
    data_dir: Path,
    out_dir: Path,
    *,
    seed: int,
    cell: str,
    objective: str,
    weights: str | None = "imagenet",
    floor: float | None = None,
    focal_gamma: float = 2.0,
) -> dict[str, Any]:
    """Train one teacher, or continue it; write ``{cell}_s{seed}_fp32.keras`` and its history.

    ``objective="focal"`` is Teacher B: focal loss, selected by ``best_calibrated_epoch`` against
    ``floor`` (``accuracy_floor``). A B run with no epoch inside the floor writes no checkpoint.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"objective {objective!r}: expected one of {OBJECTIVES}")
    if (objective == "focal") != (floor is not None):
        raise ValueError("focal teachers need an accuracy floor; CE teachers take none")
    select = _selector(floor)
    train_records = loader.split_records(manifest, loader.TRAIN_SPLIT)
    val_records = frames.in_definition_records(
        manifest, loader.split_records(manifest, frames.VALIDATION_SPLIT)
    )
    keras.utils.set_random_seed(seed)
    stem = f"{cell}_s{seed}_fp32"
    config = asdict(cfg)
    config["stages"] = list(config["stages"])
    provenance: dict[str, Any] = {
        "cell": cell, "seed": seed, "objective": objective, "precision": "fp32",
        "splits": [loader.TRAIN_SPLIT, frames.VALIDATION_SPLIT],
        "selection": SELECTION if floor is None else SELECTION_B,
        "frame_n": int(val_records.labels.size),
        "manifest_sha256": manifest_sha256(manifest), "git_commit": _git_sha(),
        "tf_version": tf.__version__, "config": config,
        "pretrained": {"weights": weights, "sha256": _pretrained_sha(weights)},
        "determinism": determinism.describe(),
    }  # fmt: skip
    if floor is not None:
        provenance.update(accuracy_floor=floor, focal_gamma=focal_gamma)
    state_dir = out_dir / "checkpoints" / stem
    best_path = out_dir / f"{stem}.keras"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = checkpoint.latest(state_dir)
    epochs: list[dict[str, Any]] = []
    if saved is None:
        model = teachers.build_teacher(
            seed=seed, weights=weights, mixed_precision=cfg.mixed_precision
        )
    else:
        checkpoint.require_same_run(saved.provenance, provenance)
        restore_best(saved, best_path, select)
        model = keras.saving.load_model(saved.path)
        epochs, provenance = saved.epochs, saved.provenance
        if saved.next_epoch < len(epoch_plan(cfg)):
            completed = saved.next_epoch - 1
            provenance["resumed_after_epochs"] = [
                *provenance.get("resumed_after_epochs", []), completed,
            ]  # fmt: skip
            print(f"resuming after epoch {completed} from {saved.path}", flush=True)
    augment = AugmentConfig.from_schema()
    val_ds = loader.make_dataset(
        manifest, val_records, data_dir, teachers.RESOLUTION, cfg.batch_size
    )
    accumulation = cfg.accumulation_steps if cfg.accumulation_steps > 1 else None
    for epoch, learning_rate, fresh, trainable in epoch_plan(cfg)[len(epochs) :]:
        if fresh:
            teachers.set_backbone_trainable(model, trainable=trainable)
            model.compile(
                optimizer=keras.optimizers.Adam(
                    learning_rate=learning_rate,
                    gradient_accumulation_steps=accumulation,
                ),
                loss=FocalLoss(gamma=focal_gamma)
                if objective == "focal"
                else keras.losses.SparseCategoricalCrossentropy(),
                metrics=["accuracy"],
            )
        shuffle_seed, augment_seed = epoch_seeds(seed, epoch)
        train_ds = loader.make_dataset(
            manifest, train_records, data_dir, teachers.RESOLUTION, cfg.batch_size,
            shuffle_seed=shuffle_seed, augment_config=augment, augment_seed=augment_seed,
        )  # fmt: skip
        started = time.monotonic()
        fit = model.fit(train_ds, epochs=1, verbose=0).history
        loss = float(fit["loss"][-1])
        if not math.isfinite(loss):
            raise RuntimeError(
                f"epoch {epoch}: training loss is {loss}; not checkpointing"
            )
        val = model.evaluate(val_ds, verbose=0, return_dict=True)
        epochs.append(
            {"epoch": epoch, "learning_rate": learning_rate, "backbone_trainable": trainable,
             "loss": loss, "accuracy": float(fit["accuracy"][-1]),
             "val_loss": float(val["loss"]), "val_accuracy": float(val["accuracy"]),
             "seconds": time.monotonic() - started}
        )  # fmt: skip
        if floor is not None:
            epochs[-1]["val_ece"] = _frame_ece(model, val_ds)
        print(json.dumps(epochs[-1]), flush=True)
        checkpoint.save(model, state_dir, provenance, epochs)
        if select(epochs) == epoch:
            latest = checkpoint.latest(state_dir)
            assert latest is not None
            _copy_atomically(latest.path, best_path)
    history = {
        "provenance": provenance, "epochs": epochs, "selected_epoch": select(epochs),
    }  # fmt: skip
    (out_dir / f"{stem}.history.json").write_text(
        json.dumps(history, indent=2), "utf-8"
    )
    return history


def _frame_ece(model: Any, val_ds: Any) -> float:
    """Top-label adaptive-15 ECE of ``model`` on the validation frame (Gate 2's form)."""
    pairs = [(np.asarray(model(x, training=False))[:, 1], y.numpy()) for x, y in val_ds]
    probs = np.concatenate([p for p, _ in pairs]).astype(np.float64)
    labels = np.concatenate([y for _, y in pairs])
    confidence, correct = top_label(probs, labels)
    return float(ece_adaptive(confidence, correct, ADAPTIVE_BINS))


def main(argv: list[str] | None = None) -> int:
    """CLI: train from the schema's recipe against the locked manifest."""
    determinism.require_opted_out()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cell", required=True)
    parser.add_argument("--objective", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, default=REPO / "artifacts")
    parser.add_argument("--data-dir", type=Path, default=loader.DATA_DIR)
    args = parser.parse_args(argv)
    manifest = loader.read_manifest()
    if manifest_sha256(manifest) != loader.locked_manifest_sha256():
        raise RuntimeError("canonical manifest hash differs from the locked file hash")
    floor, gamma = None, 2.0
    if args.objective == "focal":
        floor = accuracy_floor(args.out, args.seed)
        gamma = float(
            yaml.safe_load(SCHEMA.read_text("utf-8"))["teacher"]["focal_gamma"]
        )
    history = run_teacher(
        TeacherConfig.from_schema(), manifest, args.data_dir, args.out,
        seed=args.seed, cell=args.cell, objective=args.objective, floor=floor,
        focal_gamma=gamma,
    )  # fmt: skip
    if history["selected_epoch"] is None:
        print("no epoch inside the accuracy floor: nothing selected (γ loop-back)")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
