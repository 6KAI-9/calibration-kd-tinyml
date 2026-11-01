"""Task 1.2: `src/data/augment.py` — random horizontal flip + random resized crop only (§6.2).

Crop parameters match the MLPerf Tiny VWW reference's zoom-in envelope (DECISIONS.md,
augmentation entry): per-axis kept fraction ~ U(0.9, 1.0), independently per axis. The
augmentation never sees the label (no class-conditional rules), and its randomness is
stateless — a function of (seed, record position) only — so batches are reproducible
regardless of `tf.data` threading.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from src.data import augment, loader, sealing
from tests.test_loader import TEST_0, TRAIN_0, TRAIN_1, _fixture, _manifest

SEEDS = range(40)


def _seed(i: int) -> tf.Tensor:
    return tf.constant([7, i], dtype=tf.int64)


def _ramp(height: int, width: int) -> tf.Tensor:
    """An image whose every pixel is unique, so a crop's position can be read back."""
    values = np.arange(height * width, dtype=np.int32).reshape(height, width, 1)
    return tf.constant(np.repeat(values, 3, axis=2))


# --- crop ---


def test_crop_keeps_the_configured_fraction_per_axis() -> None:
    image = _ramp(100, 200)
    for i in SEEDS:
        h, w, _ = augment.random_crop(image, _seed(i), (0.9, 1.0)).shape
        assert 90 <= h <= 100 and 180 <= w <= 200


def test_crop_is_a_window_of_the_input() -> None:
    image = _ramp(50, 80)
    for i in SEEDS:
        out = augment.random_crop(image, _seed(i), (0.9, 1.0)).numpy()
        top, left = divmod(int(out[0, 0, 0]), 80)
        h, w, _ = out.shape
        np.testing.assert_array_equal(
            out, image.numpy()[top : top + h, left : left + w]
        )


def test_full_fraction_crop_is_the_identity() -> None:
    image = _ramp(30, 40)
    out = augment.random_crop(image, _seed(3), (1.0, 1.0))
    np.testing.assert_array_equal(out.numpy(), image.numpy())


def test_crop_varies_with_the_seed_and_repeats_with_it() -> None:
    image = _ramp(100, 100)
    crops = [augment.random_crop(image, _seed(i), (0.9, 1.0)).numpy() for i in SEEDS]
    assert len({c.tobytes() for c in crops}) > 1
    again = augment.random_crop(image, _seed(5), (0.9, 1.0)).numpy()
    assert again.tobytes() == crops[5].tobytes()


@pytest.mark.parametrize("bad", [(0.0, 1.0), (0.9, 1.1), (0.95, 0.9)])
def test_invalid_fraction_range_is_refused(bad: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="fraction"):
        augment.AugmentConfig(horizontal_flip=True, crop_axis_fraction=bad)


# --- flip ---


def test_flip_mirrors_left_to_right_or_leaves_alone() -> None:
    image = _ramp(4, 6)
    outcomes = set()
    for i in SEEDS:
        out = augment.random_flip(image, _seed(i)).numpy()
        if np.array_equal(out, image.numpy()):
            outcomes.add("kept")
        else:
            np.testing.assert_array_equal(out, image.numpy()[:, ::-1])
            outcomes.add("flipped")
    assert outcomes == {"kept", "flipped"}


# --- the composed augmentation ---


def _png(pixels: np.ndarray) -> tf.Tensor:
    return tf.io.encode_png(tf.constant(pixels))


NOISE = np.random.default_rng(0).integers(0, 256, (120, 160, 3), dtype=np.uint8)


def test_identity_config_reduces_to_base_preprocessing() -> None:
    config = augment.AugmentConfig(horizontal_flip=False, crop_axis_fraction=(1.0, 1.0))
    out = augment.augment(_png(NOISE), 96, _seed(0), config)
    assert out.numpy().tobytes() == loader.preprocess(_png(NOISE), 96).numpy().tobytes()


@pytest.mark.parametrize("resolution", [96, 224])
def test_augmented_image_has_model_shape_and_range(resolution: int) -> None:
    config = augment.AugmentConfig.from_schema()
    for i in range(10):
        out = augment.augment(_png(NOISE), resolution, _seed(i), config).numpy()
        assert out.shape == (resolution, resolution, 3) and out.dtype == np.float32
        assert out.min() >= -1.0 and out.max() <= 1.0


def test_augmentation_never_receives_the_label() -> None:
    for fn in (augment.augment, augment.random_crop, augment.random_flip):
        assert "label" not in inspect.signature(fn).parameters, fn.__name__


def test_schema_carries_the_reference_matched_parameters() -> None:
    assert augment.AugmentConfig.from_schema() == augment.AugmentConfig(
        horizontal_flip=True, crop_axis_fraction=(0.9, 1.0)
    )


# --- through the loader ---


def _bytes(tmp_path: Path, labels: list[int], augment_seed: int | None) -> list[bytes]:
    fixture = _fixture(
        tmp_path, {TRAIN_0: ([0, 60, 120, 180], labels), TRAIN_1: ([30, 90], [0, 1])}
    )
    manifest = _manifest(fixture)
    records = loader.split_records(manifest, "wv_train_quality")
    ds = loader.make_dataset(
        manifest, records, tmp_path, resolution=96, batch_size=2, shuffle_seed=1,
        augment_config=augment.AugmentConfig.from_schema(), augment_seed=augment_seed,
    )  # fmt: skip
    return [x.numpy().tobytes() for x, _ in ds]


def test_augmented_batches_are_byte_identical_across_builds(tmp_path: Path) -> None:
    assert _bytes(tmp_path / "a", [0, 1, 0, 1], 11) == _bytes(
        tmp_path / "b", [0, 1, 0, 1], 11
    )


def test_augment_seed_changes_the_batches(tmp_path: Path) -> None:
    assert _bytes(tmp_path / "a", [0, 1, 0, 1], 11) != _bytes(
        tmp_path / "b", [0, 1, 0, 1], 12
    )


def test_augmentation_is_label_independent(tmp_path: Path) -> None:
    """Same images, different labels, same seeds: the augmented pixels are identical."""
    assert _bytes(tmp_path / "a", [0, 1, 0, 1], 11) == _bytes(
        tmp_path / "b", [1, 1, 0, 0], 11
    )


def test_augment_config_without_a_seed_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="augment_seed"):
        _bytes(tmp_path, [0, 1, 0, 1], None)


def test_evaluation_split_is_never_augmented(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sealing, "SHIFT_UNSEALED", True)  # as at P5
    fixture = _fixture(tmp_path, {TEST_0: ([0, 255], [1, 0])})
    manifest = _manifest(fixture)
    records = loader.split_records(manifest, "wv_test", drop_unlabelled=True)
    with pytest.raises(ValueError, match="augment"):
        loader.make_dataset(
            manifest, records, tmp_path, 96, batch_size=2,
            augment_config=augment.AugmentConfig.from_schema(), augment_seed=1,
        )  # fmt: skip
