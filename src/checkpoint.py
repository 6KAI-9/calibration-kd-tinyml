"""Per-epoch training checkpoints: atomic writes, one kept, resume only into the same run.

A checkpoint is ``epoch_NNN.keras`` (weights and optimizer state) plus ``epoch_NNN.json`` (the
run's provenance and every finished epoch's record). The model is written to a temporary name
and renamed; the JSON is written last and is the commit point. A crash at any moment therefore
leaves the previous epoch as the latest, and older epochs are removed only after that.

A resume is refused if anything that defines the run differs, or if the training code changed
between the commit that started it and this one: a model trained by two versions of the code
could not honestly carry one commit SHA. Commits touching only docs or tests do not matter.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

REPO = Path(__file__).resolve().parents[1]
NOT_THE_RUN_ITSELF = frozenset({"git_commit", "resumed_after_epochs"})
TRAINING_CODE = ("src", "configs", "pyproject.toml", "uv.lock")


class SavableModel(Protocol):
    """What this module needs of a Keras model."""

    def save(self, path: Path) -> None: ...


@dataclass(frozen=True)
class Checkpoint:
    """The latest committed epoch of a run."""

    path: Path
    next_epoch: int
    provenance: dict[str, Any]
    epochs: list[dict[str, Any]]


def _name(epoch: int) -> str:
    return f"epoch_{epoch:03d}"


def save(
    model: SavableModel,
    directory: Path,
    provenance: dict[str, Any],
    epochs: list[dict[str, Any]],
) -> None:
    """Commit the state after ``epochs[-1]`` and remove every older checkpoint."""
    directory.mkdir(parents=True, exist_ok=True)
    name = _name(int(epochs[-1]["epoch"]))
    temporary = directory / f"{name}.tmp.keras"
    model.save(temporary)
    os.replace(temporary, directory / f"{name}.keras")
    marker = directory / f"{name}.tmp.json"
    marker.write_text(
        json.dumps({"provenance": provenance, "epochs": epochs}, indent=2), "utf-8"
    )
    os.replace(marker, directory / f"{name}.json")
    keep = {f"{name}.keras", f"{name}.json"}
    for path in directory.iterdir():
        if path.name not in keep:
            path.unlink()


def latest(directory: Path) -> Checkpoint | None:
    """The newest epoch whose marker was written, or ``None`` if there is none."""
    if not directory.is_dir():
        return None
    markers = sorted(
        p for p in directory.glob("epoch_*.json") if not p.name.endswith(".tmp.json")
    )
    if not markers:
        return None
    state = json.loads(markers[-1].read_text("utf-8"))
    return Checkpoint(
        path=markers[-1].with_suffix(".keras"),
        next_epoch=int(state["epochs"][-1]["epoch"]) + 1,
        provenance=state["provenance"],
        epochs=state["epochs"],
    )


def require_same_run(saved: dict[str, Any], current: dict[str, Any]) -> None:
    """Raise ``ValueError`` unless ``current`` may continue the run recorded as ``saved``."""
    for key in sorted((set(saved) | set(current)) - NOT_THE_RUN_ITSELF):
        if saved.get(key) != current.get(key):
            raise ValueError(
                f"checkpoint is from another run: {key} is {saved.get(key)!r}, "
                f"this run has {current.get(key)!r}; move the checkpoint aside to restart"
            )
    if _training_code_differs(str(saved["git_commit"]), str(current["git_commit"])):
        raise ValueError(
            f"training code changed since {saved['git_commit']}, which started this run; "
            "move the checkpoint aside to restart"
        )


def _training_code_differs(old: str, new: str) -> bool:
    """True if the commits differ in training code, or either cannot be compared."""
    if old == new:
        return False
    compared = subprocess.run(
        ["git", "diff", "--quiet", old, new, "--", *TRAINING_CODE],
        cwd=REPO,
        check=False,
        capture_output=True,
    )
    return compared.returncode != 0
