from __future__ import annotations

import numpy as np
import pytest

from mediaforensics.training.metrics import (
    binary_metrics,
    equal_error_rate,
    expected_calibration_error,
    threshold_at_fnr,
    threshold_at_fpr,
    tpr_at_fpr,
)


def test_perfect_separation() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    m = binary_metrics(y, s)
    assert m["auc"] == 1.0
    assert m["eer"] == 0.0
    assert m["tpr_at_fpr_1pct"] == 1.0
    assert m["accuracy"] == 1.0


@pytest.mark.parametrize("target", [0.01, 0.05, 0.2])
def test_threshold_at_fpr_respects_target(target: float) -> None:
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(1000), np.ones(1000)].astype(int)
    s = np.r_[rng.normal(0.3, 0.15, 1000), rng.normal(0.7, 0.15, 1000)]
    t = threshold_at_fpr(y, s, target)
    assert np.mean(s[y == 0] >= t) <= target


@pytest.mark.parametrize("target", [0.01, 0.05, 0.2])
def test_threshold_at_fnr_respects_target(target: float) -> None:
    rng = np.random.default_rng(2)
    y = np.r_[np.zeros(1000), np.ones(1000)].astype(int)
    s = np.r_[rng.normal(0.3, 0.15, 1000), rng.normal(0.7, 0.15, 1000)]
    t = threshold_at_fnr(y, s, target)
    assert np.mean(s[y == 1] <= t) <= target


def test_eer_and_tpr_on_random_scores_are_near_chance() -> None:
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 5000)
    s = rng.random(5000)
    assert abs(equal_error_rate(y, s) - 0.5) < 0.05
    assert tpr_at_fpr(y, s, 0.05) < 0.1


def test_ece_zero_when_confident_and_right() -> None:
    y = np.array([0, 1, 0, 1])
    assert expected_calibration_error(y, y.astype(float)) == 0.0


def test_single_class_metrics_skip_auc() -> None:
    m = binary_metrics(np.zeros(10, dtype=int), np.linspace(0, 1, 10))
    assert "auc" not in m and m["n_ai"] == 0
