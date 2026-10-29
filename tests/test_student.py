"""Task 1.4: `src/models/student.py` — MobileNetV1 ×0.25 @ 96×96 (ROADMAP §5, §15 Gate 1).

The architecture is checked against the MLPerf Tiny VWW reference
(`mlcommons/tiny` `benchmark/training/visual_wake_words/vww_model.py` at `4addd0f`),
transcribed below as a layer spec. The expected parameter count is derived from that spec
by hand-written arithmetic, not read from a built model. Also closes §13.2's "fixed seed ⇒
byte-identical initial weights".
"""

from __future__ import annotations

import keras
import numpy as np
import pytest

from src.models import student

# Reference spec: stem conv 3x3/2 with 8 filters, then 13 depthwise-separable blocks
# (depthwise stride, pointwise filters).
STEM_FILTERS = 8
BLOCKS = [
    (1, 16), (2, 32), (1, 32), (2, 64), (1, 64), (2, 128),
    (1, 128), (1, 128), (1, 128), (1, 128), (1, 128), (2, 256), (1, 256),
]  # fmt: skip
NUM_CLASSES = 2
L2 = 1e-4


def _reference_params() -> int:
    """Trainable + BN statistics, from the spec: convs carry biases, as in the reference."""
    bn = 4  # gamma, beta, moving mean, moving variance per channel
    total = 3 * 3 * 3 * STEM_FILTERS + STEM_FILTERS + bn * STEM_FILTERS
    channels = STEM_FILTERS
    for _, filters in BLOCKS:
        total += 3 * 3 * channels + channels + bn * channels  # depthwise + bias + BN
        total += channels * filters + filters + bn * filters  # pointwise + bias + BN
        channels = filters
    return total + channels * NUM_CLASSES + NUM_CLASSES  # dense


def _layers(model: keras.Model, kind: type) -> list[keras.layers.Layer]:
    return [layer for layer in model.layers if type(layer) is kind]


@pytest.fixture(scope="module")
def softmax_model() -> keras.Model:
    return student.build_student("softmax", seed=1)


def test_input_is_96x96_rgb(softmax_model: keras.Model) -> None:
    assert tuple(softmax_model.input.shape) == (None, 96, 96, 3)


def test_stem_matches_the_reference(softmax_model: keras.Model) -> None:
    stem = [
        c
        for c in _layers(softmax_model, keras.layers.Conv2D)
        if c.kernel_size == (3, 3)
    ]
    assert len(stem) == 1
    assert (stem[0].filters, stem[0].strides) == (STEM_FILTERS, (2, 2))


def test_blocks_match_the_reference(softmax_model: keras.Model) -> None:
    depthwise = _layers(softmax_model, keras.layers.DepthwiseConv2D)
    pointwise = [
        c
        for c in _layers(softmax_model, keras.layers.Conv2D)
        if c.kernel_size == (1, 1)
    ]
    assert [
        (d.strides[0], p.filters) for d, p in zip(depthwise, pointwise, strict=True)
    ] == BLOCKS


def test_final_feature_map_is_3x3x256(softmax_model: keras.Model) -> None:
    pool = softmax_model.get_layer("pool")
    assert tuple(pool.input.shape) == (None, 3, 3, 256)


def test_activations_are_plain_relu(softmax_model: keras.Model) -> None:
    """The reference uses ReLU, not ReLU6 (and §5 locks ReLU for the evidence)."""
    relus = _layers(softmax_model, keras.layers.ReLU)
    assert len(relus) == 1 + 2 * len(BLOCKS)
    assert all(r.max_value is None for r in relus)


def test_regular_conv_kernels_carry_the_reference_l2_and_he_normal(
    softmax_model: keras.Model,
) -> None:
    for layer in _layers(softmax_model, keras.layers.Conv2D):
        assert layer.kernel_regularizer.get_config()["l2"] == pytest.approx(L2), (
            layer.name
        )
        assert isinstance(layer.kernel_initializer, keras.initializers.HeNormal)


def test_depthwise_kernels_match_what_the_reference_actually_trained(
    softmax_model: keras.Model,
) -> None:
    """The reference passes `kernel_*` kwargs to DepthwiseConv2D, which tf-keras's
    DepthwiseConv ignores for the depthwise kernel (it reads `depthwise_*`): effective
    init glorot_uniform, no L2 (DECISIONS.md, student entry)."""
    for layer in _layers(softmax_model, keras.layers.DepthwiseConv2D):
        assert layer.depthwise_regularizer is None, layer.name
        assert isinstance(layer.depthwise_initializer, keras.initializers.GlorotUniform)


def test_parameter_count_matches_the_reference(softmax_model: keras.Model) -> None:
    assert softmax_model.count_params() == _reference_params()


def test_softmax_head_outputs_probabilities(softmax_model: keras.Model) -> None:
    x = np.random.default_rng(0).uniform(-1, 1, (4, 96, 96, 3)).astype(np.float32)
    p = np.asarray(softmax_model(x, training=False))
    assert p.shape == (4, NUM_CLASSES)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)


def test_softmax_head_exposes_its_logits(softmax_model: keras.Model) -> None:
    """KD (P2) needs pre-softmax logits; they are the `logits` layer's output."""
    assert softmax_model.get_layer("logits").activation is keras.activations.linear


@pytest.mark.parametrize("variant", ["full_int8", "boundary_int8"])
def test_evidential_head_variants(variant: str) -> None:
    model = student.build_student("evidential", variant=variant, seed=1)
    x = np.random.default_rng(0).uniform(-1, 1, (3, 96, 96, 3)).astype(np.float32)
    out = np.asarray(model(x, training=False))
    assert out.shape == (3, NUM_CLASSES)
    if variant == "full_int8":
        np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-6)
    else:
        assert (out >= 0).all()


def test_backbones_are_identical_across_heads() -> None:
    """Every grid cell shares one student backbone; only the head differs."""
    soft = student.build_student("softmax", seed=3)
    evid = student.build_student("evidential", variant="full_int8", seed=3)
    soft_backbone = [
        w
        for layer in soft.layers
        if layer.name.startswith("block") or layer.name.startswith("stem")
        for w in layer.get_weights()
    ]
    evid_backbone = [
        w
        for layer in evid.layers
        if layer.name.startswith("block") or layer.name.startswith("stem")
        for w in layer.get_weights()
    ]
    assert len(soft_backbone) == len(evid_backbone) > 0
    assert all(
        a.tobytes() == b.tobytes()
        for a, b in zip(soft_backbone, evid_backbone, strict=True)
    )


def test_initial_weights_are_byte_identical_at_a_fixed_seed() -> None:
    """§13.2: fixed seed ⇒ byte-identical initial weights — independent of global RNG state."""
    first = student.build_student("softmax", seed=42).get_weights()
    keras.utils.set_random_seed(999)  # global state must not leak into the build
    np.random.default_rng(5).random(100)
    second = student.build_student("softmax", seed=42).get_weights()
    assert all(a.tobytes() == b.tobytes() for a, b in zip(first, second, strict=True))


def test_seed_changes_the_initial_weights() -> None:
    a = student.build_student("softmax", seed=1).get_weights()
    b = student.build_student("softmax", seed=2).get_weights()
    assert any(x.tobytes() != y.tobytes() for x, y in zip(a, b, strict=True))


def test_layers_do_not_share_an_initial_draw() -> None:
    """A seeded initializer reused across layers would repeat values; each layer differs."""
    model = student.build_student("softmax", seed=7)
    pointwise = [
        np.asarray(c.kernel).ravel()[:64]
        for c in _layers(model, keras.layers.Conv2D)
        if c.kernel_size == (1, 1) and c.filters == 128
    ]
    assert len({p.tobytes() for p in pointwise}) == len(pointwise)


def test_unknown_head_is_refused() -> None:
    with pytest.raises(ValueError, match="head"):
        student.build_student("sigmoid", seed=1)


def test_schema_selects_the_locked_student() -> None:
    model = student.build_from_schema(seed=1)
    assert tuple(model.input.shape) == (None, 96, 96, 3)
