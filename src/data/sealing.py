"""Sealing guard for the shift-evaluation splits (ROADMAP §6.4). Default-deny.

``wv_test`` and every ``wv_test_*`` slice stay sealed until P5. A request for one raises
``RuntimeError`` from every caller, whoever asks and however it is routed, until
``SHIFT_UNSEALED`` is set. That flag is committed code on purpose: there is no argument,
environment variable or CLI option that opens the seal, so opening it is a visible one-line
diff, made once, by the P5 commit tagged ``shift-unsealed`` (DECISIONS.md 2026-11-01).
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml

SCHEMA = Path(__file__).resolve().parents[2] / "configs" / "experiment_schema.yaml"
SEALED_PREFIX = "wv_test"
SHIFT_UNSEALED = False  # set only by the P5 commit tagged shift-unsealed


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
    """Raise ``RuntimeError`` if ``split`` is sealed and the seal has not been opened."""
    if is_sealed(split) and not SHIFT_UNSEALED:
        raise RuntimeError(
            f"split {split!r} is sealed until P5 (ROADMAP §6.4); only the commit tagged "
            "shift-unsealed opens it"
        )
