"""ROADMAP §13.1 row 5 / task 1.3: the augmented batch is in `[-1, 1]` (`test_pixel_range`).

`scripts/dump_batch.py` writes one augmented training batch at seed 42 to
`artifacts/batch_s42.npz` — the single source of truth for "what the model actually sees"
(§6.2). The tests run the script on the real training shards into a temp directory.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "dump_batch.py"
MANIFEST = REPO / "manifests" / "splits_v1.json"


@cache
def _db() -> ModuleType:
    spec = importlib.util.spec_from_file_location("dump_batch_script", SCRIPT)
    assert spec is not None and spec.loader is not None, f"cannot load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def batch(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    out = tmp_path_factory.mktemp("dump") / "batch_s42.npz"
    assert _db().main(["--out", str(out), "--batch-size", "32"]) == 0
    with np.load(out) as npz:
        return {key: npz[key] for key in npz.files}


def test_pixel_range(batch: dict[str, Any]) -> None:
    assert batch["images"].min() >= -1.0 and batch["images"].max() <= 1.0


def test_batch_is_student_resolution_rgb_float32(batch: dict[str, Any]) -> None:
    assert batch["images"].shape == (32, 96, 96, 3)
    assert batch["images"].dtype == np.float32


def test_batch_labels_are_binary(batch: dict[str, Any]) -> None:
    assert set(batch["labels"].tolist()) <= {0, 1}
    assert batch["labels"].shape == (32,)


def test_batch_records_its_provenance(batch: dict[str, Any]) -> None:
    assert int(batch["seed"]) == 42
    assert str(batch["split"]) == "wv_train_quality"
    assert (
        str(batch["manifest_sha256"])
        == hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    )
    assert len(str(batch["git_commit"])) == 40


def test_batch_is_augmented(batch: dict[str, Any]) -> None:
    """The dump must show the training view, not the plain resize."""
    assert bool(batch["augmented"])


@pytest.mark.parametrize("bad", [1.0 + 1e-3, -1.0 - 1e-3, np.nan])
def test_range_guard_rejects_out_of_range_pixels(bad: float) -> None:
    images = np.zeros((2, 4, 4, 3), dtype=np.float32)
    images[1, 2, 3, 0] = bad
    with pytest.raises(ValueError, match="pixel range"):
        _db().check_pixel_range(images)


def test_range_guard_accepts_the_bounds() -> None:
    images = np.array([-1.0, 0.0, 1.0], dtype=np.float32).reshape(1, 1, 3, 1)
    _db().check_pixel_range(images)
