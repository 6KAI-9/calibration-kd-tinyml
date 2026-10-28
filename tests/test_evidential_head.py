"""Acceptance tests for the evidential head (ROADMAP §9.3, §11.2, §13.2)."""

from __future__ import annotations

import keras
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from src.models.evidential_head import (
    VARIANTS,
    attach_head,
    boundary_host_probability,
    dirichlet_from_evidence,
)

K = 2
FEAT = 8

evidence_arrays = arrays(
    np.float32,
    st.tuples(st.integers(1, 16), st.just(K)),
    elements=st.floats(0.0, 1e4, allow_nan=False, width=32),
)


def _features_model(variant: str, seed: int = 0) -> keras.Model:
    keras.utils.set_random_seed(seed)
    inputs = keras.Input(shape=(FEAT,))
    return attach_head(inputs, inputs, num_classes=K, variant=variant)


@given(evidence_arrays)
@settings(max_examples=200, deadline=None)
def test_strength_at_least_num_classes(evidence: np.ndarray) -> None:
    _, strength, _ = dirichlet_from_evidence(evidence)
    assert np.all(strength >= K)


@given(evidence_arrays)
@settings(max_examples=200, deadline=None)
def test_expected_probability_sums_to_one(evidence: np.ndarray) -> None:
    _, _, prob = dirichlet_from_evidence(evidence)
    np.testing.assert_allclose(prob.sum(axis=-1), 1.0, rtol=0, atol=1e-6)
    assert np.all(prob > 0)


def test_dirichlet_hand_computed() -> None:
    # e = (3, 1): alpha = (4, 2), S = 6, p = (2/3, 1/3)
    alpha, strength, prob = dirichlet_from_evidence(np.array([[3.0, 1.0]], np.float32))
    np.testing.assert_array_equal(alpha, [[4.0, 2.0]])
    np.testing.assert_array_equal(strength, [[6.0]])
    np.testing.assert_allclose(prob, [[2 / 3, 1 / 3]], rtol=1e-6)


def test_zero_evidence_is_uniform() -> None:
    _, strength, prob = dirichlet_from_evidence(np.zeros((1, K), np.float32))
    np.testing.assert_array_equal(strength, [[float(K)]])
    np.testing.assert_allclose(prob, [[0.5, 0.5]])


def test_boundary_host_dequantizes_then_normalizes() -> None:
    # int8 q=(10, -20), scale 0.5, zero_point -20 -> e=(15, 0) -> alpha=(16, 1), S=17
    q = np.array([[10, -20]], np.int8)
    prob = boundary_host_probability(q, scale=0.5, zero_point=-20)
    assert prob.dtype == np.float32
    np.testing.assert_allclose(prob, [[16 / 17, 1 / 17]], rtol=1e-6)


def test_evidence_activation_is_relu() -> None:
    model = _features_model("boundary_int8")
    evidence_layer = model.get_layer("evidence")
    assert isinstance(evidence_layer, keras.layers.ReLU)


def test_boundary_output_is_nonnegative_evidence() -> None:
    model = _features_model("boundary_int8")
    x = np.random.default_rng(1).normal(size=(64, FEAT)).astype(np.float32) * 10
    evidence = model.predict(x, verbose=0)
    assert evidence.shape == (64, K)
    assert np.all(evidence >= 0)
    assert np.any(evidence == 0), "ReLU should clip some of 64 random pre-activations"


def test_full_output_is_expected_probability() -> None:
    model = _features_model("full_int8")
    x = np.random.default_rng(2).normal(size=(32, FEAT)).astype(np.float32)
    prob = model.predict(x, verbose=0)
    assert prob.shape == (32, K)
    np.testing.assert_allclose(prob.sum(axis=-1), 1.0, atol=1e-6)


def test_variants_agree_in_float_given_shared_weights() -> None:
    """full_int8 in-graph alpha/S must equal host alpha/S on boundary_int8 evidence."""
    full = _features_model("full_int8", seed=3)
    boundary = _features_model("boundary_int8", seed=4)
    boundary.get_layer("evidence_logits").set_weights(
        full.get_layer("evidence_logits").get_weights()
    )
    x = np.random.default_rng(5).normal(size=(32, FEAT)).astype(np.float32)
    _, _, host_prob = dirichlet_from_evidence(boundary.predict(x, verbose=0))
    np.testing.assert_allclose(
        full.predict(x, verbose=0), host_prob, rtol=1e-5, atol=1e-6
    )


def test_both_variants_are_exported() -> None:
    """§11.2: both variants are mandatory; full_int8 must never be dropped."""
    assert set(VARIANTS) == {"full_int8", "boundary_int8"}


def test_unknown_variant_rejected() -> None:
    with pytest.raises(ValueError, match="variant"):
        _features_model("softmax")
