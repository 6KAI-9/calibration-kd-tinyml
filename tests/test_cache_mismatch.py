"""Single-view cache mismatch (DECISIONS 2026-11-10): the cache holds the teacher's logits on the
un-augmented image; the student trains on augmented views. These statistics say how far apart
the two teacher outputs are. Expected values are hand-computed.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "measure_cache_mismatch.py"


def _load():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("measure_cache_mismatch", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mm = _load()


def test_identical_logits_have_no_mismatch() -> None:
    z = np.array([[0.0, 2.0], [1.0, -1.0]])
    stats = mm.mismatch_stats(z, z.copy(), temperature=4.0)
    assert stats["mean_abs_dp"] == 0.0 and stats["flip_rate"] == 0.0
    assert stats["mean_kl_tau"] == pytest.approx(0.0, abs=1e-12)
    assert stats["n"] == 2


def test_hand_computed_mismatch() -> None:
    # record 0: cached p(person)=sigmoid(2)=0.880797, live p=0.5 -> |dp|=0.380797, flip (1 vs tie->0)
    # record 1: identical -> 0
    cached = np.array([[0.0, 2.0], [0.0, -1.0]])
    live = np.array([[0.0, 0.0], [0.0, -1.0]])
    stats = mm.mismatch_stats(cached, live, temperature=1.0)
    p = 1 / (1 + math.exp(-2.0))
    assert stats["mean_abs_dp"] == pytest.approx((p - 0.5) / 2)
    kl0 = p * math.log(p / 0.5) + (1 - p) * math.log((1 - p) / 0.5)
    assert stats["mean_kl_tau"] == pytest.approx(kl0 / 2)
    assert stats["flip_rate"] == pytest.approx(0.5)
    assert stats["max_abs_dp"] == pytest.approx(p - 0.5)


def test_temperature_softens_both_sides_before_the_kl() -> None:
    cached = np.array([[0.0, 4.0]])
    live = np.array([[0.0, 0.0]])
    q = 1 / (1 + math.exp(-1.0))  # 4 / tau with tau = 4
    kl = q * math.log(q / 0.5) + (1 - q) * math.log((1 - q) / 0.5)
    assert mm.mismatch_stats(cached, live, temperature=4.0)[
        "mean_kl_tau"
    ] == pytest.approx(kl)


def test_shapes_must_match() -> None:
    with pytest.raises(ValueError):
        mm.mismatch_stats(np.zeros((3, 2)), np.zeros((2, 2)), temperature=4.0)
