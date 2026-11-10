"""The determinism flags are set in code, before TF reads them, and cannot be silently absent."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from src import determinism

REPO = Path(__file__).resolve().parents[1]


def _child(code: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run ``code`` with the flags removed from the environment, plus ``env``."""
    clean = {
        k: v
        for k, v in os.environ.items()
        if k not in ("TF_CUDNN_DETERMINISTIC", "XLA_FLAGS")
    }
    return subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        cwd=REPO,
        env={**clean, "PYTHONPATH": str(REPO), **env},
        timeout=120,
    )


READ = "import os, src; print(os.environ['TF_CUDNN_DETERMINISTIC'], os.environ['XLA_FLAGS'])"


def test_importing_the_package_sets_both_flags() -> None:
    """``python -m src.train`` therefore has them before its own ``import tensorflow``."""
    result = _child(READ, {})
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["1", "--xla_gpu_deterministic_ops=true"]


def test_existing_xla_flags_are_kept() -> None:
    result = _child(READ, {"XLA_FLAGS": "--xla_gpu_autotune_level=0"})
    assert result.stdout.split() == [
        "1",
        "--xla_gpu_autotune_level=0",
        "--xla_gpu_deterministic_ops=true",
    ]


def test_the_flag_is_not_added_twice() -> None:
    result = _child(READ, {"XLA_FLAGS": determinism.XLA_FLAG})
    assert result.stdout.split() == ["1", determinism.XLA_FLAG]


def test_a_contrary_xla_setting_is_refused() -> None:
    result = _child(READ, {"XLA_FLAGS": "--xla_gpu_deterministic_ops=false"})
    assert result.returncode != 0
    assert "xla_gpu_deterministic_ops" in result.stderr


def test_a_contrary_cudnn_setting_is_refused() -> None:
    result = _child(READ, {"TF_CUDNN_DETERMINISTIC": "0"})
    assert result.returncode != 0
    assert "TF_CUDNN_DETERMINISTIC" in result.stderr


def test_tensorflow_imported_first_without_the_flags_is_refused() -> None:
    """Too late to set them: TF may already have read its environment."""
    code = "import sys; sys.modules['tensorflow'] = object(); import src"
    result = _child(code, {})
    assert result.returncode != 0
    assert "before tensorflow" in result.stderr


def test_tensorflow_imported_first_is_fine_when_the_shell_set_the_flags() -> None:
    """The ``source scripts/env.sh`` path that every make target takes."""
    code = "import sys; sys.modules['tensorflow'] = object(); import src"
    env = {"TF_CUDNN_DETERMINISTIC": "1", "XLA_FLAGS": determinism.XLA_FLAG}
    result = _child(code, env)
    assert result.returncode == 0, result.stderr


def test_env_sh_exports_the_same_flags() -> None:
    text = (REPO / "scripts" / "env.sh").read_text("utf-8")
    assert "export TF_CUDNN_DETERMINISTIC=1" in text
    assert determinism.XLA_FLAG in text


def test_describe_names_what_a_run_ran_under(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TF_CUDNN_DETERMINISTIC", "1")
    monkeypatch.setenv("XLA_FLAGS", determinism.XLA_FLAG)
    assert determinism.describe() == {
        "TF_CUDNN_DETERMINISTIC": "1",
        "XLA_FLAGS": determinism.XLA_FLAG,
    }


@pytest.mark.parametrize(
    "path",
    ["src/train.py", "src/throughput.py", "scripts/verify_determinism.py"],
)
def test_nothing_turns_op_determinism_back_on(path: str) -> None:
    """It serialises ``tf.data`` and disables XLA (DECISIONS.md 2026-11-01)."""
    call = "enable_op_" + "determinism("
    assert call not in (REPO / path).read_text("utf-8")


def test_teacher_flag_opt_out() -> None:
    """DECISIONS.md 2026-11-02: teachers train flag-free; the switch strips both flags."""
    code = "import os, src; print(os.environ.get('TF_CUDNN_DETERMINISTIC', 'unset'), os.environ.get('XLA_FLAGS', 'unset'))"
    result = _child(code, {determinism.OPT_OUT: "1"})
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["unset", "unset"]


def test_the_opt_out_strips_what_env_sh_exported_and_keeps_other_xla_flags() -> None:
    code = "import os, src; print(os.environ.get('TF_CUDNN_DETERMINISTIC', 'unset'), os.environ['XLA_FLAGS'])"
    env = {
        determinism.OPT_OUT: "1",
        "TF_CUDNN_DETERMINISTIC": "1",
        "XLA_FLAGS": f"--xla_gpu_autotune_level=0 {determinism.XLA_FLAG}",
    }
    result = _child(code, env)
    assert result.stdout.split() == ["unset", "--xla_gpu_autotune_level=0"]


def test_the_opt_out_is_too_late_once_tensorflow_is_imported() -> None:
    code = "import sys; sys.modules['tensorflow'] = object(); import src"
    env = {
        determinism.OPT_OUT: "1",
        "TF_CUDNN_DETERMINISTIC": "1",
        "XLA_FLAGS": determinism.XLA_FLAG,
    }
    result = _child(code, env)
    assert result.returncode != 0
    assert "before tensorflow" in result.stderr


def test_student_training_refuses_the_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(determinism.OPT_OUT, "1")
    with pytest.raises(RuntimeError, match="student training requires"):
        determinism.require_active()


def test_student_training_refuses_missing_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(determinism.OPT_OUT, raising=False)
    monkeypatch.delenv("TF_CUDNN_DETERMINISTIC", raising=False)
    with pytest.raises(RuntimeError, match="student training requires"):
        determinism.require_active()


def test_teacher_training_refuses_to_run_with_the_flags_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(determinism.OPT_OUT, raising=False)
    with pytest.raises(RuntimeError, match=determinism.OPT_OUT):
        determinism.require_opted_out()


def test_teacher_training_accepts_the_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(determinism.OPT_OUT, "1")
    determinism.require_opted_out()
