"""``make train-teacher`` starts Teacher A under nohup. Only the recipe is inspected."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOG = "artifacts/teacher_a_s1_fp32.log"


def _recipe() -> str:
    return subprocess.run(
        ["make", "-n", "train-teacher"],
        check=True,
        capture_output=True,
        text=True,
        cwd=REPO,
    ).stdout


def test_it_opts_out_of_the_flags_and_runs_under_nohup() -> None:
    recipe = _recipe()
    assert (
        "CKD_TEACHER_NO_DETERMINISM=1 nohup python -u -m src.train_teacher "
        "--cell teacher_a --objective ce --seed 1"
    ) in recipe


def test_it_appends_to_its_log_and_says_where() -> None:
    recipe = _recipe()
    assert f">> {LOG} 2>&1" in recipe
    assert f"log: {LOG}" in recipe


def test_it_refuses_a_second_copy_and_uncommitted_training_code() -> None:
    recipe = _recipe()
    assert "pgrep -f '[s]rc.train_teacher --cell teacher_a'" in recipe
    assert "git status --porcelain -- src configs pyproject.toml uv.lock" in recipe


def test_the_recipe_is_valid_shell() -> None:
    subprocess.run(["bash", "-n"], input=_recipe(), check=True, text=True)


def _recipe_b() -> str:
    return subprocess.run(
        ["make", "-n", "train-teacher-b"],
        check=True,
        capture_output=True,
        text=True,
        cwd=REPO,
    ).stdout


def test_teacher_b_is_focal_with_its_own_log_and_guard() -> None:
    recipe = _recipe_b()
    assert (
        "CKD_TEACHER_NO_DETERMINISM=1 nohup python -u -m src.train_teacher "
        "--cell teacher_b --objective focal --seed 1"
    ) in recipe
    assert ">> artifacts/teacher_b_s1_fp32.log 2>&1" in recipe
    assert "pgrep -f '[s]rc.train_teacher --cell teacher_b'" in recipe
    assert "git status --porcelain -- src configs pyproject.toml uv.lock" in recipe
    subprocess.run(["bash", "-n"], input=recipe, check=True, text=True)
