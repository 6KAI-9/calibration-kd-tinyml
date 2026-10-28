"""Sealing guard for the shift-evaluation splits (ROADMAP §6.4).

``wv_test`` and every ``wv_test_*`` slice stay sealed until P5. Any request for one from a
call stack that contains ``train.py`` or ``sweep.py`` raises ``RuntimeError``. There is
deliberately no bypass argument (§1.1); unsealing happens once, in ``evaluate.py``.
"""

from __future__ import annotations

import traceback
from functools import cache
from pathlib import Path

import yaml

SCHEMA = Path(__file__).resolve().parents[2] / "configs" / "experiment_schema.yaml"
SEALED_PREFIX = "wv_test"
GUARDED_ENTRY_POINTS = frozenset({"train.py", "sweep.py"})


@cache
def _configured_sealed_splits() -> frozenset[str]:
    """The ``data.sealed_splits`` list from the experiment schema."""
    with SCHEMA.open(encoding="utf-8") as fh:
        schema = yaml.safe_load(fh)
    return frozenset(schema["data"]["sealed_splits"])


def is_sealed(split: str) -> bool:
    """True if ``split`` is configured as sealed or is any ``wv_test`` slice.

    The prefix rule means a new slice is sealed even before it is added to the config.
    """
    return (
        split in _configured_sealed_splits()
        or split == SEALED_PREFIX
        or split.startswith(SEALED_PREFIX + "_")
    )


def require_unsealed(split: str) -> None:
    """Raise ``RuntimeError`` if a sealed ``split`` is requested from the train path.

    The whole call stack is inspected, so routing the request through a helper module
    does not get around the guard.
    """
    if not is_sealed(split):
        return
    callers = {Path(frame.filename).name for frame in traceback.extract_stack()}
    guarded = sorted(callers & GUARDED_ENTRY_POINTS)
    if guarded:
        raise RuntimeError(
            f"split {split!r} is sealed until P5 (ROADMAP §6.4) and was requested from "
            f"{', '.join(guarded)}"
        )
