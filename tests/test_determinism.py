"""Acceptance tests for ROADMAP §0.4: fixed seed => bit-identical weights after training."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_determinism.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("verify_determinism", SCRIPT)
    assert spec is not None and spec.loader is not None, f"cannot load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_same_seed_gives_byte_identical_weights() -> None:
    vd = _load_script()
    first = vd.train_steps(seed=7, steps=2)
    second = vd.train_steps(seed=7, steps=2)
    assert len(first) == len(second) > 0
    for a, b in zip(first, second, strict=True):
        assert a.tobytes() == b.tobytes()


def test_training_actually_moves_the_weights() -> None:
    """Guards against a vacuous pass: zero steps must differ from two steps."""
    vd = _load_script()
    untrained = vd.train_steps(seed=7, steps=0)
    trained = vd.train_steps(seed=7, steps=2)
    assert any(
        a.tobytes() != b.tobytes() for a, b in zip(untrained, trained, strict=True)
    )


def test_script_exits_zero() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
