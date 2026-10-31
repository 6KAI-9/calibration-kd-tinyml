"""Task 1.7: `src/quant/rep_dataset.py` — the clean representative dataset (§11.1, §11.3).

`cleanrep` is ``rep_samples`` images drawn from clean ``validation`` with a fixed seed, so
every cell and seed quantizes against the same images. It is never drawn from any other
split. Images go through the evaluation preprocessing (no augmentation); fixture images are
constant-valued PNGs, so the expected pixel value ``v / 127.5 - 1`` is derived by hand.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.data import loader
from src.quant import rep_dataset
from tests.test_loader import TRAIN_0, _fixture, _manifest

VAL_0 = "data/validation-00000-of-00011.parquet"
VAL_1 = "data/validation-00001-of-00011.parquet"
VAL_VALUES = [10, 90, 170, 250, 30, 110]  # VAL_0 holds the first four, VAL_1 the rest


@pytest.fixture
def frame(tmp_path: Path) -> tuple[dict[str, Any], Path]:
    fixture = _fixture(
        tmp_path,
        {
            TRAIN_0: ([0, 40, 80, 120], [0, 1, 0, 1]),
            VAL_0: (VAL_VALUES[:4], [0, 1, 0, 1]),
            VAL_1: (VAL_VALUES[4:], [1, 0]),
        },
    )
    return _manifest(fixture), tmp_path


def _val(frame: tuple[dict[str, Any], Path]) -> loader.Records:
    return loader.split_records(frame[0], "wv_validation")


def test_positions_are_distinct_in_range_and_seeded(
    frame: tuple[dict[str, Any], Path],
) -> None:
    records = _val(frame)
    picked = rep_dataset.select_positions(records, n=4, seed=0)
    assert picked.shape == (4,)
    assert len(set(picked.tolist())) == 4  # without replacement
    assert all(0 <= p < 6 for p in picked.tolist())
    assert np.array_equal(picked, rep_dataset.select_positions(records, n=4, seed=0))


def test_seed_changes_the_draw(frame: tuple[dict[str, Any], Path]) -> None:
    records = _val(frame)
    draws = {
        tuple(rep_dataset.select_positions(records, n=3, seed=s).tolist())
        for s in range(10)
    }
    assert len(draws) > 1


def test_rep_is_never_drawn_outside_validation(
    frame: tuple[dict[str, Any], Path],
) -> None:
    train = loader.split_records(frame[0], "wv_train_quality")
    with pytest.raises(ValueError, match="validation"):
        rep_dataset.select_positions(train, n=2, seed=0)


def test_more_samples_than_records_is_refused(
    frame: tuple[dict[str, Any], Path],
) -> None:
    with pytest.raises(ValueError, match="7"):
        rep_dataset.select_positions(_val(frame), n=7, seed=0)


def test_images_are_the_unaugmented_eval_inputs_in_position_order(
    frame: tuple[dict[str, Any], Path],
) -> None:
    manifest, data_dir = frame
    # shards 0, 1, 0: the loader reads shard by shard, so a naive read returns 0, 3, 5
    positions = np.array([0, 5, 3])
    images = rep_dataset.rep_images(manifest, _val(frame), positions, data_dir, 16)
    assert images.shape == (3, 16, 16, 3) and images.dtype == np.float32
    expected = [10 / 127.5 - 1, 110 / 127.5 - 1, 250 / 127.5 - 1]
    for image, value in zip(images, expected, strict=True):
        np.testing.assert_allclose(image, value, atol=1e-6)
