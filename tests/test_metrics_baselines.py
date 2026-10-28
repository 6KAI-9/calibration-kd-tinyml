"""Temperature scaling (§12.3) by numpy bisection on the convex NLL in beta = 1/T."""

from __future__ import annotations

import numpy as np
import pytest

from src.metrics.baselines import fit_temperature, temperature_scaled_prob


def _nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    """Independent reference: NLL of softmax(logits / T), written out directly."""
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-log_p[np.arange(len(labels)), labels].mean())


def test_recovers_temperature_used_to_generate_labels() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3, size=(20_000, 2))
    true_t = 2.0
    p1 = 1 / (1 + np.exp(-(logits[:, 1] - logits[:, 0]) / true_t))
    labels = (rng.uniform(size=len(p1)) < p1).astype(np.int64)
    fit = fit_temperature(logits, labels)
    assert fit.converged
    assert fit.temperature == pytest.approx(true_t, rel=0.05)


def test_fitted_temperature_minimises_nll() -> None:
    rng = np.random.default_rng(1)
    logits = rng.normal(0, 4, size=(500, 2))
    labels = rng.integers(0, 2, size=500)
    t = fit_temperature(logits, labels).temperature
    best = _nll(logits, labels, t)
    for other in (t * 0.9, t * 1.1):
        assert best <= _nll(logits, labels, other) + 1e-12


def test_perfectly_separated_does_not_converge() -> None:
    """NLL keeps falling as T -> 0: no finite optimum; reported, not hidden."""
    logits = np.array([[2.0, -2.0], [-2.0, 2.0], [3.0, -1.0]])
    fit = fit_temperature(logits, np.array([0, 1, 0]))
    assert not fit.converged


def test_anti_informative_logits_do_not_converge() -> None:
    """Logits that rank the wrong class: NLL keeps falling as T -> inf; reported, not hidden."""
    logits = np.array([[2.0, -2.0], [-2.0, 2.0]])
    fit = fit_temperature(logits, np.array([1, 0]))
    assert not fit.converged
    assert fit.temperature == 1e3


def test_uninformative_logits_keep_temperature_one() -> None:
    fit = fit_temperature(np.zeros((4, 2)), np.array([0, 1, 0, 1]))
    assert fit.converged
    assert fit.temperature == 1.0


def test_scaled_probability_hand_computed() -> None:
    logits = np.array([[0.0, np.log(3.0)]])  # softmax -> p(person) = 0.75 at T = 1
    np.testing.assert_allclose(temperature_scaled_prob(logits, 1.0), [0.75])
    np.testing.assert_allclose(
        temperature_scaled_prob(logits, 2.0), [np.sqrt(3) / (1 + np.sqrt(3))]
    )


def test_scaling_never_mutates_logits() -> None:
    logits = np.array([[1.0, 2.0], [3.0, -1.0]])
    before = logits.copy()
    temperature_scaled_prob(logits, 1.7)
    fit_temperature(logits, np.array([1, 0]))
    np.testing.assert_array_equal(logits, before)


@pytest.mark.parametrize(
    ("logits", "labels", "match"),
    [
        (np.zeros((0, 2)), np.array([], dtype=np.int64), "empty"),
        (np.zeros((2, 3)), np.array([0, 1]), "shape"),
        (np.array([[np.nan, 0.0]]), np.array([0]), "finite"),
        (np.zeros((2, 2)), np.array([0, 2]), "0 or 1"),
        (np.zeros((2, 2)), np.array([0]), "length"),
    ],
)
def test_invalid_inputs_raise(
    logits: np.ndarray, labels: np.ndarray, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        fit_temperature(logits, labels)


def test_invalid_temperature_raises() -> None:
    with pytest.raises(ValueError, match="temperature"):
        temperature_scaled_prob(np.zeros((1, 2)), 0.0)
