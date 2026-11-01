"""Task 1.8: the deployment footprint is measured, not assumed (§12.1, §13.1 row 7).

The student's flatbuffer size barely depends on its weight values, so the size limit is checked
on the real converted student. The arena is defined operationally: the smallest TFLite Micro
tensor arena with which the model allocates and invokes. The lower bound is hand-derived: the
int8 input tensor alone is 96 * 96 * 3 bytes.

The student is trained for a few steps first. Untrained, its activations collapse with depth,
the converter emits quantization scales near zero and TFLM aborts on them (DECISIONS.md
2026-11-01); no deployed model looks like that.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

from src.quant import footprint

RES = 96
INPUT_BYTES = RES * RES * 3
MAX_SIZE_KB = 325.0
TRAIN_STEPS = 30
BATCH = 32
REP_IMAGES = 16


def _noise() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.uniform(-1.0, 1.0, size=(REP_IMAGES, RES, RES, 3)).astype(np.float32)


@cache
def _untrained_int8() -> bytes:
    from src.models.student import build_student
    from src.quant.export import convert_int8

    return convert_int8(build_student("softmax", seed=0), _noise())


@cache
def _student_int8() -> bytes:
    import keras

    from src.models.student import build_student
    from src.quant.export import convert_int8

    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, BATCH).astype(np.int32)
    images = rng.uniform(-0.2, 0.2, (BATCH, RES, RES, 3)).astype(np.float32)
    images[labels == 1, 30:60, 30:60, :] += 0.7  # something learnable
    model = build_student("softmax", seed=0)
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(),
    )
    for _ in range(TRAIN_STEPS):
        model.train_on_batch(images, labels)
    return convert_int8(model, images)


def test_model_size() -> None:
    assert footprint.size_kb(_student_int8()) <= MAX_SIZE_KB


def test_size_is_decimal_kilobytes() -> None:
    assert footprint.size_kb(b"x" * 2500) == 2.5


def test_arena_holds_at_least_the_input_tensor() -> None:
    assert footprint.arena_bytes(_student_int8()) >= INPUT_BYTES


def test_arena_is_the_smallest_that_allocates_and_invokes() -> None:
    model = _student_int8()
    arena = footprint.arena_bytes(model)
    assert footprint.allocates_and_invokes(model, arena)
    assert not footprint.allocates_and_invokes(model, arena - 1)


def test_a_model_needing_an_impossible_arena_raises() -> None:
    with pytest.raises(ValueError, match="arena"):
        footprint.arena_bytes(_student_int8(), limit=1024)


# --- TFLM can crash instead of raising; that must not take the caller down ---


@pytest.mark.parametrize("arena", [0, 16])
def test_an_arena_that_segfaults_tflm_counts_as_too_small(arena: int) -> None:
    assert not footprint.allocates_and_invokes(_student_int8(), arena)


def test_a_model_that_aborts_tflm_counts_as_not_running() -> None:
    assert not footprint.allocates_and_invokes(
        _untrained_int8(), footprint.ARENA_LIMIT_BYTES
    )


def test_a_broken_probe_is_an_error_not_a_small_arena(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Otherwise a missing module would read as "the model does not fit"."""
    monkeypatch.setattr(footprint, "PROBE_MODULE", "src.quant.no_such_probe")
    with pytest.raises(RuntimeError, match="no_such_probe"):
        footprint.allocates_and_invokes(b"", 1024)
