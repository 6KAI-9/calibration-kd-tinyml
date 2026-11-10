"""``make ci`` runs each non-heavy test module in its own process (DECISIONS.md 2026-11-10).

In one process the suite's Keras/TF state grew past WSL's 8 GB cap (7.4 GB RSS + 8 GB swap) and
stalled the distro. Per-module processes bound it; coverage is appended so nothing is lost.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _recipe() -> str:
    return subprocess.run(
        ["make", "-n", "ci"], check=True, capture_output=True, text=True, cwd=REPO
    ).stdout


def test_each_module_gets_its_own_process_with_appended_coverage() -> None:
    recipe = _recipe()
    assert "for f in tests/test_*.py" in recipe
    assert '--cov=src --cov-append -m "not heavy" "$f"' in recipe
    assert "rm -f .coverage" in recipe


def test_a_failing_module_fails_ci_and_an_all_heavy_module_does_not() -> None:
    recipe = _recipe()
    assert "[ $code -eq 5 ]" in recipe  # pytest's "nothing collected"
    assert "|| code=$?" in recipe  # make runs recipes under -e
    assert "exit 1" in recipe


def test_heavy_tests_and_every_other_step_still_run() -> None:
    recipe = _recipe()
    for step in ("pytest -q -m heavy", "--cov-fail-under=100", "check_unsourced_numbers.py",
                 "verify_training_determinism.py --kd"):  # fmt: skip
        assert step in recipe


def test_the_recipe_is_valid_shell() -> None:
    subprocess.run(["bash", "-n"], input=_recipe(), check=True, text=True)
