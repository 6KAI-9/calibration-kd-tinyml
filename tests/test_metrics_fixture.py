"""§13.3 calibration regression gate: the committed fixture's metrics are stable to 1e-6.

Every expected value below is derived by hand from tests/fixtures/calibration_fixture.json
(prediction = person iff p > 0.5; confidence = max(p, 1 - p)):

    #   p       y  conf    correct
    1   0.5     0  0.5     1        (tie predicts class 0)
    2   0.5     0  0.5     1
    3   0.5625  0  0.5625  0
    4   0.4375  1  0.5625  0
    5   0.625   1  0.625   1
    6   0.75    1  0.75    1
    7   0.25    0  0.75    1
    8   0.75    0  0.75    0
    9   0.875   1  0.875   1
    10  1.0     1  1.0     1

Top-label, 10 equal-width bins (bin = floor(10c), 1.0 -> last):
    bin5 {1,2,3,4}: conf 0.53125, acc 0.5   -> 0.4 * 0.03125 = 0.0125
    bin6 {5}:       0.625 vs 1              -> 0.1 * 0.375   = 0.0375
    bin7 {6,7,8}:   0.75 vs 2/3             -> 0.3 * 1/12    = 0.025
    bin8 {9}:       0.875 vs 1              -> 0.1 * 0.125   = 0.0125
    bin9 {10}:      1.0 vs 1                -> 0
    ECE10 = 0.0875
Top-label, 15 bins: {1,2} 0.5 vs 1 -> 0.2*0.5 = 0.1; {3,4} 0.5625 vs 0 -> 0.2*0.5625 = 0.1125;
    {5} 0.0375; {6,7,8} 0.025; {9} 0.0125; {10} 0             -> ECE15 = 0.2875
Top-label, 20 bins: same groups as 15                       -> ECE20 = 0.2875
Top-label, adaptive 15 (N = 10, bin = floor(15 * count_before / 10), ties together):
    0.5 -> 0, 0.5625 -> 3, 0.625 -> 6, 0.75 -> 7, 0.875 -> 12, 1.0 -> 13: every distinct
    value alone, same groups as 15 equal-width               -> 0.2875
Positive-class, 10 bins on p vs y:
    bin2 {7}: 0.25 vs 0 -> 0.025; bin4 {4}: 0.4375 vs 1 -> 0.05625;
    bin5 {1,2,3}: mean 0.5208333 vs 0 -> 0.15625; bin6 {5}: 0.0375; bin7 {6,8}: 0.75 vs 0.5
    -> 0.05; bin8 {9}: 0.0125; bin9 {10}: 0                  -> 0.3375
Brier, mean (p - y)^2 = 1.9765625 / 10                      -> 0.19765625
Risk-coverage (top-label, distinct confidences descending):
    1.0: cov .1 err 0; .875: .2, 0; .75: .5, 1; .625: .6, 1; .5625: .8, 3; .5: 1.0, 3
    AURC = .1*0 + .1*0 + .3*(1/5) + .1*(1/6) + .2*(3/8) + .2*(3/10) = 0.2116666...
    optimal (3 errors ranked last): .1 * (1/8 + 2/9 + 3/10)   = 0.0647222...
NLL clip count: only p = 1.0 lies outside [1e-12, 1 - 1e-12] -> 1
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.metrics.ece import ece_adaptive, ece_equal_width, positive_class, top_label
from src.metrics.proper_scores import NLL_EPS, brier, nll
from src.metrics.risk_coverage import aurc, excess_aurc, optimal_aurc

FIXTURE = Path(__file__).parent / "fixtures" / "calibration_fixture.json"
TOL = 1e-6


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, np.ndarray]:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return np.array(raw["prob_person"]), np.array(raw["labels"])


def test_top_label_equal_width(data: tuple[np.ndarray, np.ndarray]) -> None:
    conf, correct = top_label(*data)
    assert ece_equal_width(conf, correct, 10) == pytest.approx(0.0875, abs=TOL)
    assert ece_equal_width(conf, correct, 15) == pytest.approx(0.2875, abs=TOL)
    assert ece_equal_width(conf, correct, 20) == pytest.approx(0.2875, abs=TOL)


def test_top_label_adaptive(data: tuple[np.ndarray, np.ndarray]) -> None:
    conf, correct = top_label(*data)
    assert ece_adaptive(conf, correct, 15) == pytest.approx(0.2875, abs=TOL)


def test_positive_class_differs_from_top_label(
    data: tuple[np.ndarray, np.ndarray],
) -> None:
    p, y = positive_class(*data)
    assert ece_equal_width(p, y, 10) == pytest.approx(0.3375, abs=TOL)


def test_brier(data: tuple[np.ndarray, np.ndarray]) -> None:
    assert brier(*data) == pytest.approx(0.19765625, abs=TOL)


def test_nll_value_and_clip_count(data: tuple[np.ndarray, np.ndarray]) -> None:
    p, y = data
    p_true = [0.5, 0.5, 0.4375, 0.4375, 0.625, 0.75, 0.75, 0.25, 0.875, 1.0 - NLL_EPS]
    expected = -sum(math.log(v) for v in p_true) / len(p_true)
    result = nll(p, y)
    assert result.value == pytest.approx(expected, abs=TOL)
    assert result.n_clipped == 1


def test_aurc(data: tuple[np.ndarray, np.ndarray]) -> None:
    conf, correct = top_label(*data)
    expected = 0.1 * 0 + 0.1 * 0 + 0.3 / 5 + 0.1 / 6 + 0.2 * 3 / 8 + 0.2 * 3 / 10
    optimal = 0.1 * (1 / 8 + 2 / 9 + 3 / 10)
    assert aurc(conf, correct) == pytest.approx(expected, abs=TOL)
    assert optimal_aurc(correct) == pytest.approx(optimal, abs=TOL)
    assert excess_aurc(conf, correct) == pytest.approx(expected - optimal, abs=TOL)
