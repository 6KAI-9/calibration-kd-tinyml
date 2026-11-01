"""``make train-baseline`` is the one way to start the P1 baseline: nothing typed by hand.

Only the recipe is inspected, through ``make -n``, so no training starts here.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOG = "artifacts/baseline_s1_fp32.log"


def _recipe() -> str:
    result = subprocess.run(
        ["make", "-n", "train-baseline"],
        check=True,
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    return result.stdout


def test_it_runs_the_baseline_under_nohup_with_the_flags_set_up() -> None:
    recipe = _recipe()
    assert (
        "nohup python -u -m src.train --cell baseline --head softmax --seed 1" in recipe
    )
    assert "source scripts/env.sh" in recipe


def test_it_appends_to_the_log_and_prints_where_that_is() -> None:
    recipe = _recipe()
    assert f">> {LOG} 2>&1" in recipe
    assert f"log: {LOG}" in recipe


def test_it_refuses_to_start_a_second_copy() -> None:
    assert "pgrep -f '[s]rc.train --cell baseline'" in _recipe()


def test_it_refuses_uncommitted_training_code() -> None:
    """The run records one commit SHA, and a resume compares these same paths."""
    assert "git status --porcelain -- src configs pyproject.toml uv.lock" in _recipe()


def test_the_recipe_is_valid_shell() -> None:
    subprocess.run(["bash", "-n"], input=_recipe(), check=True, text=True)
