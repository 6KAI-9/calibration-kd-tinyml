"""Task 2.2: the ResNet-50 teacher. ``weights=None`` here: ImageNet weights are not a test input."""

from __future__ import annotations

from pathlib import Path

import keras
import numpy as np
import pytest

from src.models import teachers

pytestmark = pytest.mark.heavy


def test_input_conversion_matches_the_imagenet_convention() -> None:
    """[-1, 1] RGB to caffe BGR. R=255, G=0, B=127.5, then BGR minus the ImageNet means."""
    image = np.array([[[[1.0, -1.0, 0.0]]]], dtype=np.float32)
    out = np.asarray(teachers.ImagenetInput()(image))
    assert out[0, 0, 0] == pytest.approx(
        [127.5 - 103.939, 0 - 116.779, 255 - 123.68], abs=1e-3
    )


@pytest.fixture(scope="module")
def model() -> keras.Model:
    return teachers.build_teacher(seed=1, weights=None, mixed_precision=False)


def test_it_takes_224_and_outputs_two_probabilities(model: keras.Model) -> None:
    assert model.input_shape == (None, 224, 224, 3)
    out = np.asarray(
        model(np.zeros((2, 224, 224, 3), dtype=np.float32), training=False)
    )
    assert out.shape == (2, 2)
    assert out.sum(axis=1) == pytest.approx([1.0, 1.0])


def test_the_logits_are_reachable_for_the_cache(model: keras.Model) -> None:
    assert model.get_layer("logits").output.shape == (None, 2)


def test_frozen_backbone_trains_only_the_head(model: keras.Model) -> None:
    teachers.set_backbone_trainable(model, trainable=False)
    # The head alone: 2048 inputs x 2 outputs + 2 biases.
    assert sum(int(np.prod(w.shape)) for w in model.trainable_weights) == 2048 * 2 + 2


def test_unfrozen_backbone_keeps_batchnorm_in_inference_mode(
    model: keras.Model,
) -> None:
    teachers.set_backbone_trainable(model, trainable=True)
    norms = [x for x in model.layers if isinstance(x, keras.layers.BatchNormalization)]
    assert norms and not any(x.trainable for x in norms)
    convs = [x for x in model.layers if isinstance(x, keras.layers.Conv2D)]
    assert convs and all(x.trainable for x in convs)


def test_a_saved_teacher_loads_and_predicts_the_same(
    model: keras.Model, tmp_path: Path
) -> None:
    path = tmp_path / "teacher.keras"
    model.save(path)
    loaded = keras.saving.load_model(path)
    x = np.full((1, 224, 224, 3), 0.25, dtype=np.float32)
    assert np.asarray(loaded(x, training=False)) == pytest.approx(
        np.asarray(model(x, training=False)), abs=1e-6
    )


def test_the_build_does_not_leak_mixed_precision_into_later_models() -> None:
    teachers.build_teacher(seed=1, weights=None, mixed_precision=True)
    assert keras.config.dtype_policy().name == "float32"


def test_mixed_precision_output_stays_float32() -> None:
    mixed = teachers.build_teacher(seed=1, weights=None, mixed_precision=True)
    assert mixed.output.dtype == "float32"
