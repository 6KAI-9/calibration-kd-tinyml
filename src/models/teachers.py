"""Task 2.2: the ResNet-50 teacher, ImageNet-pretrained, 224x224 (ROADMAP §5).

The loader gives every model ``[-1, 1]`` RGB (§6.2). ImageNet weights expect caffe-style BGR with
the channel means removed, so that conversion is a layer inside the model and a saved teacher
needs nothing beside it. BatchNorm stays in inference mode through the fine-tune: the physical
batch is small, and the ImageNet statistics are the stable choice.

Logits stay reachable as the ``logits`` layer for the logit cache (task 2.6).
"""

from __future__ import annotations

from typing import Any

import keras

RESOLUTION = 224
CLASSES = 2
HEAD = frozenset({"logits", "probabilities"})
_IMAGENET_BGR_MEANS = (103.939, 116.779, 123.68)


@keras.saving.register_keras_serializable(package="ckd")
class ImagenetInput(keras.layers.Layer):
    """``[-1, 1]`` RGB to the caffe BGR the ImageNet ResNet-50 weights expect."""

    def call(self, inputs: Any) -> Any:
        rgb = (inputs + 1.0) * 127.5
        bgr = keras.ops.flip(rgb, axis=-1)
        return bgr - keras.ops.convert_to_tensor(_IMAGENET_BGR_MEANS, dtype=bgr.dtype)


def build_teacher(
    *, seed: int, weights: str | None = "imagenet", mixed_precision: bool = True
) -> keras.Model:
    """ResNet-50 with a seeded two-class head. The precision policy does not outlive the build."""
    previous = keras.config.dtype_policy()
    keras.config.set_dtype_policy("mixed_float16" if mixed_precision else "float32")
    try:
        inputs = keras.Input(shape=(RESOLUTION, RESOLUTION, 3), name="image")
        prepared = ImagenetInput(dtype="float32", name="imagenet_input")(inputs)
        backbone = keras.applications.ResNet50(
            include_top=False, weights=weights, input_tensor=prepared, pooling="avg"
        )
        logits = keras.layers.Dense(
            CLASSES,
            name="logits",
            kernel_initializer=keras.initializers.GlorotUniform(seed=seed),
        )(backbone.output)
        outputs = keras.layers.Activation(
            "softmax", dtype="float32", name="probabilities"
        )(logits)
        return keras.Model(inputs, outputs, name="teacher_resnet50")
    finally:
        keras.config.set_dtype_policy(previous)


def set_backbone_trainable(model: keras.Model, *, trainable: bool) -> None:
    """Freeze or release the backbone. The head always trains; BatchNorm never does."""
    for layer in model.layers:
        if layer.name in HEAD:
            layer.trainable = True
        elif isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = trainable
