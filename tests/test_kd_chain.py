"""``scripts/run_kd_chain.sh``: cache → spot check → determinism → KD student → INT8 → evaluation.

Only the script's text and its refusals are checked here; each step it calls is tested in its own
module. The chain runs detached under ``setsid``, so its order and its guards are what matter.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "run_kd_chain.sh"

STEPS = (
    "python -m src.logit_cache build",
    "python -m src.logit_cache check",
    "python scripts/verify_training_determinism.py --kd",
    "python -m src.train --cell",
    "python -m src.quant.export",
    "python -m src.evaluate",
)


def test_the_steps_run_in_order() -> None:
    text = SCRIPT.read_text("utf-8")
    positions = [text.index(step) for step in STEPS]
    assert positions == sorted(positions)


def test_only_the_cache_steps_opt_out_of_the_determinism_flags() -> None:
    lines = SCRIPT.read_text("utf-8").splitlines()
    opted = [line for line in lines if "CKD_TEACHER_NO_DETERMINISM=1" in line]
    assert opted and all("src.logit_cache" in line for line in opted)


def test_it_stops_on_the_first_failure_and_refuses_uncommitted_code() -> None:
    text = SCRIPT.read_text("utf-8")
    assert "set -euo pipefail" in text
    assert (
        "git status --porcelain -- src configs scripts pyproject.toml uv.lock" in text
    )


def test_an_existing_cache_is_never_rebuilt() -> None:
    """A rebuilt cache has new bytes, and a resumed student would then refuse its own run."""
    assert '[ -f "$CACHE" ] ||' in SCRIPT.read_text("utf-8")


def test_it_needs_a_cell_and_a_teacher() -> None:
    result = subprocess.run(
        ["bash", str(SCRIPT)], check=False, capture_output=True, text=True, cwd=REPO
    )
    assert result.returncode == 2 and "usage" in result.stderr


def test_the_script_is_valid_shell() -> None:
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)
