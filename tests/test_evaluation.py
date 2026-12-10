"""Tests for the walk-forward backtest. Synthetic data only, no network."""

import numpy as np
import pytest

from backend.evaluation import walk_forward_backtest
from backend.ML_models import RandomForestForecaster


class _SpyModel:
    """Records the largest training target index it saw, to check for look-ahead."""

    seen_train_sizes: list = []

    def fit(self, X, y):
        _SpyModel.seen_train_sizes.append(len(y))
        return self

    def predict(self, X):
        return np.zeros(len(X))


def test_walk_forward_never_trains_on_test_targets():
    _SpyModel.seen_train_sizes = []
    returns = np.random.default_rng(0).normal(0, 0.01, 300)
    window, n_test, every = 10, 100, 25
    res = walk_forward_backtest(returns, _SpyModel, window=window, n_test=n_test, retrain_every=every)
    n_samples = len(returns) - window
    start = n_samples - n_test
    # Retrained at the start of each block, on exactly the samples before it.
    assert _SpyModel.seen_train_sizes == [start, start + 25, start + 50, start + 75]
    assert res.n_retrains == 4
    assert res.n_test == n_test


def test_zero_model_matches_zero_baseline():
    returns = np.random.default_rng(1).normal(0, 0.01, 300)
    res = walk_forward_backtest(returns, _SpyModel, window=10, n_test=100)
    assert res.model_rmse == pytest.approx(res.zero_rmse)
    assert res.rmse_vs_zero == pytest.approx(1.0)


def test_walk_forward_finds_real_pattern():
    rng = np.random.default_rng(2)
    r = np.zeros(700)
    for t in range(1, len(r)):
        r[t] = 0.8 * r[t - 1] + rng.normal(0, 0.01)
    res = walk_forward_backtest(r, RandomForestForecaster, window=5, n_test=200, retrain_every=50)
    assert res.rmse_vs_zero < 0.9
    assert res.model_rmse < res.mean_rmse
    assert res.directional_accuracy > 0.6
    assert res.da_p_value < 0.01


def test_walk_forward_finds_nothing_in_noise():
    r = np.random.default_rng(3).normal(0, 0.01, 700)
    res = walk_forward_backtest(r, RandomForestForecaster, window=10, n_test=200, retrain_every=50)
    assert res.rmse_vs_zero > 0.97
    assert res.da_ci_low < 0.5 < res.da_ci_high


def test_rejects_bad_test_size():
    with pytest.raises(ValueError):
        walk_forward_backtest(np.zeros(50), _SpyModel, window=5, n_test=0)
