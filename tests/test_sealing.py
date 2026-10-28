"""Acceptance tests for ROADMAP §6.4 / §13.1 row 1: sealed splits raise from the train path.

The guard is exercised from real ``train.py`` / ``sweep.py`` / ``evaluate.py`` scripts run
as subprocesses, so the call stack it inspects is the genuine article, not a mock.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from src.data.sealing import is_sealed, require_unsealed

REPO = Path(__file__).resolve().parents[1]

HELPER = """
from src.data.sealing import require_unsealed

def load(split):
    require_unsealed(split)
    return split
"""


def _run_script(
    tmp_path: Path, name: str, split: str, *, via_helper: bool
) -> subprocess.CompletedProcess[str]:
    """Write ``name`` (e.g. train.py) requesting ``split`` and run it from a clean dir."""
    (tmp_path / "helper_loader.py").write_text(HELPER, encoding="utf-8")
    body = (
        f"import helper_loader\nhelper_loader.load({split!r})\n"
        if via_helper
        else f"from src.data.sealing import require_unsealed\nrequire_unsealed({split!r})\n"
    )
    script = tmp_path / name
    script.write_text(textwrap.dedent(body), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": f"{REPO}{os.pathsep}{tmp_path}"}
    return subprocess.run(
        [sys.executable, str(script)],
        check=False,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=120,
    )


@pytest.mark.parametrize("entry", ["train.py", "sweep.py"])
@pytest.mark.parametrize("split", ["wv_test", "wv_test_lighting", "wv_test_age"])
def test_sealing_raises(tmp_path: Path, entry: str, split: str) -> None:
    result = _run_script(tmp_path, entry, split, via_helper=False)
    assert result.returncode != 0
    assert "RuntimeError" in result.stderr
    assert split in result.stderr


@pytest.mark.parametrize("entry", ["train.py", "sweep.py"])
def test_sealing_raises_through_intermediate_module(tmp_path: Path, entry: str) -> None:
    """The guard checks the whole call stack, not just its immediate caller."""
    result = _run_script(tmp_path, entry, "wv_test_distance", via_helper=True)
    assert result.returncode != 0
    assert "RuntimeError" in result.stderr


def test_train_path_may_read_unsealed_splits(tmp_path: Path) -> None:
    result = _run_script(
        tmp_path, "train.py", "wake_vision_validation", via_helper=True
    )
    assert result.returncode == 0, result.stderr


def test_non_train_entry_point_is_not_blocked(tmp_path: Path) -> None:
    """evaluate.py is where P5 unseals; the guard itself only polices train/sweep."""
    result = _run_script(tmp_path, "evaluate.py", "wv_test", via_helper=True)
    assert result.returncode == 0, result.stderr


def test_every_configured_sealed_split_is_sealed() -> None:
    for split in (
        "wv_test",
        "wv_test_lighting",
        "wv_test_distance",
        "wv_test_depiction",
        "wv_test_gender",
        "wv_test_age",
    ):
        assert is_sealed(split)


def test_unlisted_wv_test_slice_is_still_sealed() -> None:
    """A future slice must not slip through by being missing from the config list."""
    assert is_sealed("wv_test_new_axis")


@pytest.mark.parametrize(
    "split",
    ["wake_vision_validation", "wake_vision_train_quality", "vww_test", "wv_testing"],
)
def test_other_splits_are_not_sealed(split: str) -> None:
    assert not is_sealed(split)


def test_require_unsealed_has_no_bypass_parameter() -> None:
    """§1.1: do not add a bypass flag."""
    import inspect

    assert list(inspect.signature(require_unsealed).parameters) == ["split"]
