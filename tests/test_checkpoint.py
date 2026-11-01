"""Per-epoch checkpoints: which one counts as the latest, and which may be resumed.

The JSON marker is the commit point, so a crash at any moment leaves the previous epoch as the
latest. A model stand-in that writes bytes is enough here because this module never reads a
model; end-to-end resume through real Keras is in ``tests/test_train.py``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from src import checkpoint

REPO = Path(__file__).resolve().parents[1]
HEAD = subprocess.run(
    ["git", "rev-parse", "HEAD"], cwd=REPO, check=True, capture_output=True, text=True
).stdout.strip()
ROOT = subprocess.run(
    ["git", "rev-list", "--max-parents=0", "HEAD"],
    cwd=REPO,
    check=True,
    capture_output=True,
    text=True,
).stdout.split()[0]


class _Model:
    """Writes a file where a Keras model would, optionally dying first."""

    def __init__(self, *, dies: bool = False) -> None:
        self.dies = dies

    def save(self, path: Path) -> None:
        path.write_bytes(b"partial" if self.dies else b"model")
        if self.dies:
            raise KeyboardInterrupt


def _prov(**kw: Any) -> dict[str, Any]:
    return {
        "cell": "baseline", "seed": 1, "head": "softmax", "precision": "fp32",
        "splits": ["wv_train_quality", "wv_validation"], "manifest_sha256": "a" * 64,
        "git_commit": HEAD, "tf_version": "2.21.0", "config": {"batch_size": 32},
    } | kw  # fmt: skip


def _epochs(n: int) -> list[dict[str, Any]]:
    return [{"epoch": e, "loss": 1.0 / (e + 1)} for e in range(n)]


def test_no_directory_means_no_checkpoint(tmp_path: Path) -> None:
    assert checkpoint.latest(tmp_path / "absent") is None


def test_a_saved_epoch_reads_back(tmp_path: Path) -> None:
    checkpoint.save(_Model(), tmp_path, _prov(), _epochs(3))
    saved = checkpoint.latest(tmp_path)
    assert saved is not None
    assert saved.next_epoch == 3
    assert saved.path == tmp_path / "epoch_002.keras"
    assert saved.path.is_file()
    assert saved.provenance == _prov()
    assert saved.epochs == _epochs(3)


def test_only_the_latest_epoch_is_kept(tmp_path: Path) -> None:
    for n in (1, 2, 3):
        checkpoint.save(_Model(), tmp_path, _prov(), _epochs(n))
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "epoch_002.json",
        "epoch_002.keras",
    ]


def test_a_crash_while_writing_the_model_leaves_the_previous_epoch(
    tmp_path: Path,
) -> None:
    checkpoint.save(_Model(), tmp_path, _prov(), _epochs(2))
    with pytest.raises(KeyboardInterrupt):
        checkpoint.save(_Model(dies=True), tmp_path, _prov(), _epochs(3))
    saved = checkpoint.latest(tmp_path)
    assert saved is not None and saved.next_epoch == 2


def test_a_model_without_its_marker_is_not_the_latest(tmp_path: Path) -> None:
    """The crash window after the model landed and before the marker did."""
    checkpoint.save(_Model(), tmp_path, _prov(), _epochs(2))
    (tmp_path / "epoch_002.keras").write_bytes(b"model")
    saved = checkpoint.latest(tmp_path)
    assert saved is not None and saved.next_epoch == 2


def test_the_next_save_clears_leftovers_of_a_crash(tmp_path: Path) -> None:
    checkpoint.save(_Model(), tmp_path, _prov(), _epochs(2))
    (tmp_path / "epoch_002.tmp.keras").write_bytes(b"partial")
    checkpoint.save(_Model(), tmp_path, _prov(), _epochs(3))
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "epoch_002.json",
        "epoch_002.keras",
    ]


def test_the_same_run_may_resume() -> None:
    checkpoint.require_same_run(_prov(), _prov())


def test_the_resume_log_does_not_make_it_another_run() -> None:
    checkpoint.require_same_run(_prov(resumed_after_epochs=[3]), _prov())


@pytest.mark.parametrize(
    "change",
    [
        {"seed": 2},
        {"cell": "c1"},
        {"head": "evidential"},
        {"manifest_sha256": "b" * 64},
        {"tf_version": "2.22.0"},
        {"splits": ["wv_train_quality", "wv_test"]},
        {"config": {"batch_size": 64}},
        {"determinism": {"XLA_FLAGS": ""}},
    ],
)
def test_another_run_is_refused(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=next(iter(change))):
        checkpoint.require_same_run(_prov(), _prov(**change))


def test_a_checkpoint_from_code_that_has_since_changed_is_refused() -> None:
    """The root commit has no ``src/``, so the training code differs from it."""
    with pytest.raises(ValueError, match="changed"):
        checkpoint.require_same_run(_prov(git_commit=ROOT), _prov())


def test_an_unknown_commit_is_refused() -> None:
    with pytest.raises(ValueError, match="changed"):
        checkpoint.require_same_run(_prov(git_commit="0" * 40), _prov())


def test_the_marker_is_plain_json(tmp_path: Path) -> None:
    checkpoint.save(_Model(), tmp_path, _prov(), _epochs(1))
    marker = json.loads((tmp_path / "epoch_000.json").read_text("utf-8"))
    assert marker == {"provenance": _prov(), "epochs": _epochs(1)}
