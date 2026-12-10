"""Tests for the forecasting models. Synthetic data only, no network."""

import numpy as np
import pytest

from backend.ML_models import (
    RandomForestForecaster,
    evaluate_one_step,
    make_sliding_windows,
    recursive_multi_step_forecast,
)


def test_sliding_windows_have_no_lookahead():
    returns = np.arange(10, dtype=float)
    data = make_sliding_windows(returns, window=3)
    assert data.X.shape == (7, 3)
    # Sample i uses returns[i:i+3] to predict returns[i+3].
    np.testing.assert_array_equal(data.X[0], [0, 1, 2])
    assert data.y[0] == 3
    np.testing.assert_array_equal(data.X[-1], [6, 7, 8])
    assert data.y[-1] == 9
    assert (data.X.max(axis=1) < data.y).all()


def test_sliding_windows_reject_short_series():
    with pytest.raises(ValueError):
        make_sliding_windows(np.zeros(5), window=5)


class _EchoLast:
    """Predicts the last value in the window: makes recursion easy to check."""

    def predict(self, X):
        return X[:, -1] + 1.0


def test_recursive_forecast_feeds_predictions_back():
    preds = recursive_multi_step_forecast(_EchoLast(), np.array([0.0, 0.0, 5.0]), horizon=3)
    np.testing.assert_array_equal(preds, [6.0, 7.0, 8.0])


def test_random_forest_learns_a_real_pattern():
    # AR(1)-like series with strong autocorrelation: a model should beat "predict 0".
    rng = np.random.default_rng(0)
    r = np.zeros(800)
    for t in range(1, len(r)):
        r[t] = 0.8 * r[t - 1] + rng.normal(0, 0.01)
    metrics = evaluate_one_step(r, RandomForestForecaster, window=5)
    assert metrics["rmse"] < metrics["naive_rmse"]
    assert metrics["directional_accuracy"] > 0.6


def test_random_forest_does_not_beat_naive_on_pure_noise():
    # Sanity check against overfitting: on white noise there is nothing to learn.
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, 800)
    metrics = evaluate_one_step(r, RandomForestForecaster, window=10)
    assert metrics["rmse"] >= 0.95 * metrics["naive_rmse"]
    assert metrics["n_test"] == int((800 - 10) * 0.2)
