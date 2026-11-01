"""Deployment footprint of an INT8 flatbuffer: size and TFLite Micro arena (§12.1, task 1.8).

The arena is measured, not estimated: the smallest tensor arena with which the model allocates
and invokes in TFLite Micro's own interpreter, found by bisection (allocation succeeds at every
size above the minimum). The interpreter's default recording allocator is included, so the
figure is what this runtime needed, slightly above a bare production build. KB is decimal,
matching ``src/gate1.py``.

Every attempt runs in its own process (``src/quant/tflm_probe.py``) because TFLM can segfault or
abort rather than raise: a tiny arena does the first, and a network whose activations collapsed,
leaving quantization scales near zero, does the second (DECISIONS.md 2026-11-01). Either counts
as "does not run". A probe that fails for any other reason is a broken instrument and raises.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBE_MODULE = "src.quant.tflm_probe"
TOO_SMALL = (
    3  # tflm_probe.TOO_SMALL; that module imports TFLM, so it is not imported here
)
ARENA_LIMIT_BYTES = 8 * 1024 * 1024


def size_kb(tflite_model: bytes) -> float:
    """Flatbuffer size in decimal kilobytes."""
    return len(tflite_model) / 1000


def allocates_and_invokes(tflite_model: bytes, arena: int) -> bool:
    """Whether one inference on an all-zero input succeeds with an ``arena``-byte arena."""
    probe = subprocess.run(
        [sys.executable, "-m", PROBE_MODULE, str(arena)],
        input=tflite_model,
        cwd=REPO,
        check=False,
        capture_output=True,
    )
    if probe.returncode == 0:
        return True
    if probe.returncode == TOO_SMALL or probe.returncode < 0:
        return False
    raise RuntimeError(
        f"{PROBE_MODULE} failed with exit {probe.returncode}: "
        f"{probe.stderr.decode('utf-8', 'replace')[-500:]}"
    )


def arena_bytes(tflite_model: bytes, limit: int = ARENA_LIMIT_BYTES) -> int:
    """The smallest arena, in bytes, that runs the model; raises if ``limit`` is not enough."""
    if not allocates_and_invokes(tflite_model, limit):
        raise ValueError(f"model does not run within an arena of {limit} bytes")
    too_small, enough = 0, limit
    while enough - too_small > 1:
        middle = (too_small + enough) // 2
        if allocates_and_invokes(tflite_model, middle):
            enough = middle
        else:
            too_small = middle
    return enough
