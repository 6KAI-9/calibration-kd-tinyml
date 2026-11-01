"""Acceptance tests for ROADMAP §6.4 / §13.1 row 1: the seal is default-deny.

A sealed split raises from every caller until ``SHIFT_UNSEALED`` is set, which only the P5
commit tagged ``shift-unsealed`` does. Callers run as real subprocess scripts, so no entry
point can be special-cased by name without a test here failing.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from src.data import sealing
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


ANY_CALLER = ["train.py", "sweep.py", "evaluate.py", "notebook.py"]


@pytest.mark.parametrize("entry", ANY_CALLER)
@pytest.mark.parametrize("split", ["wv_test", "wv_test_lighting", "wv_test_age"])
def test_sealing_raises(tmp_path: Path, entry: str, split: str) -> None:
    result = _run_script(tmp_path, entry, split, via_helper=False)
    assert result.returncode != 0
    assert "RuntimeError" in result.stderr
    assert split in result.stderr


@pytest.mark.parametrize("entry", ANY_CALLER)
def test_sealing_raises_through_intermediate_module(tmp_path: Path, entry: str) -> None:
    """Routing the request through a helper changes nothing."""
    result = _run_script(tmp_path, entry, "wv_test_distance", via_helper=True)
    assert result.returncode != 0
    assert "RuntimeError" in result.stderr


def test_train_path_may_read_unsealed_splits(tmp_path: Path) -> None:
    result = _run_script(tmp_path, "train.py", "wv_validation", via_helper=True)
    assert result.returncode == 0, result.stderr


def test_the_seal_is_closed_until_the_p5_commit() -> None:
    """Flipping this is the P5 commit tagged ``shift-unsealed``, and nothing before it."""
    assert sealing.SHIFT_UNSEALED is False


def test_the_flag_opens_every_sealed_split(monkeypatch: pytest.MonkeyPatch) -> None:
    """P5 needs the open path to work; the flag is read at call time."""
    monkeypatch.setattr(sealing, "SHIFT_UNSEALED", True)
    for split in ("wv_test", "wv_test_lighting"):
        require_unsealed(split)


def test_the_environment_cannot_open_the_seal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The flag is committed code: only a commit changes it, never the shell."""
    monkeypatch.setenv("SHIFT_UNSEALED", "1")
    result = _run_script(tmp_path, "evaluate.py", "wv_test", via_helper=False)
    assert result.returncode != 0
    assert "RuntimeError" in result.stderr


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
    ["wv_validation", "wv_train_quality", "vww_test", "wv_testing"],
)
def test_other_splits_are_not_sealed(split: str) -> None:
    assert not is_sealed(split)


def test_require_unsealed_has_no_bypass_parameter() -> None:
    """§1.1: do not add a bypass flag."""
    import inspect

    assert list(inspect.signature(require_unsealed).parameters) == ["split"]
