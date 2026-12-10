"""Return-forecasting models: sliding windows, Random Forest, optional LSTM.

All models predict the **next day's log return** from the previous
``window`` log returns. Multi-day forecasts are produced recursively: each
prediction is appended to the window and fed back in.

TensorFlow is optional. It is too large for Vercel's serverless functions,
so the LSTM is only trained when TensorFlow is installed
(``pip install -r requirements-ml.txt``). Everything else runs on
NumPy and scikit-learn.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

DEFAULT_WINDOW = 20  # about one trading month of history per sample
SEED = 42


@dataclass
class WindowedData:
    X: np.ndarray  # shape (n_samples, window)
    y: np.ndarray  # shape (n_samples,)
    window: int


def make_sliding_windows(returns: np.ndarray, window: int = DEFAULT_WINDOW) -> WindowedData:
    """Turn a 1-D return series into (past ``window`` returns -> next return) pairs.

    Sample ``i`` uses ``returns[i : i + window]`` to predict ``returns[i + window]``,
    so every target lies strictly after its inputs (no look-ahead).
    """
    returns = np.asarray(returns, dtype=float)
    if len(returns) <= window:
        raise ValueError(f"Need more than {window} returns, got {len(returns)}.")
    X = np.lib.stride_tricks.sliding_window_view(returns[:-1], window)
    y = returns[window:]
    return WindowedData(X=X.copy(), y=y.copy(), window=window)


# --------------------------------------------------------------------------- models


class RandomForestForecaster:
    """Random Forest regressor on raw lagged returns (trees don't need scaling)."""

    name = "Random Forest"

    def __init__(self, n_estimators: int = 200, max_depth: int = 6, seed: int = SEED):
        # Shallow trees: daily returns are mostly noise and deep trees memorise it.
        self.model = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=5, random_state=seed, n_jobs=-1
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestForecaster":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


class LSTMForecaster:
    """Small single-layer LSTM. Inputs and targets are standardised with
    statistics from the training data only, and un-scaled on output."""

    name = "LSTM"

    def __init__(self, units: int = 32, dropout: float = 0.2, epochs: int = 30, seed: int = SEED):
        import tensorflow as tf  # imported lazily: optional dependency

        tf.keras.utils.set_random_seed(seed)
        self.tf = tf
        self.units, self.dropout, self.epochs = units, dropout, epochs
        self.scaler = StandardScaler()
        self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LSTMForecaster":
        tf = self.tf
        # One scaler for every value: inputs and targets are the same quantity.
        self.scaler.fit(np.concatenate([X.ravel(), y]).reshape(-1, 1))
        Xs = self._scale(X)[..., np.newaxis]
        ys = self._scale(y)

        self.model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(X.shape[1], 1)),
                tf.keras.layers.LSTM(self.units),
                tf.keras.layers.Dropout(self.dropout),
                tf.keras.layers.Dense(1),
            ]
        )
        self.model.compile(optimizer="adam", loss="mse")
        # validation_split takes the *last* 10% of samples, so validation is
        # still chronologically after training.
        self.model.fit(
            Xs,
            ys,
            epochs=self.epochs,
            batch_size=32,
            validation_split=0.1,
            shuffle=True,  # shuffling windows within the training period is fine
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
            verbose=0,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = self._scale(X)[..., np.newaxis]
        preds = self.model.predict(Xs, verbose=0).ravel()
        return self.scaler.inverse_transform(preds.reshape(-1, 1)).ravel()

    def _scale(self, a: np.ndarray) -> np.ndarray:
        return self.scaler.transform(np.asarray(a).reshape(-1, 1)).reshape(np.shape(a))


def tensorflow_available() -> bool:
    try:
        import tensorflow  # noqa: F401
    except ImportError:
        return False
    return True


def train_random_forest_baseline(X: np.ndarray, y: np.ndarray) -> RandomForestForecaster:
    return RandomForestForecaster().fit(X, y)


def train_lstm_configuration(X: np.ndarray, y: np.ndarray) -> Optional[LSTMForecaster]:
    """Train the LSTM, or return None if TensorFlow isn't installed."""
    if not tensorflow_available():
        logger.info("TensorFlow not installed, skipping LSTM.")
        return None
    return LSTMForecaster().fit(X, y)


# ------------------------------------------------------------------ forecasting


def recursive_multi_step_forecast(model, last_window: np.ndarray, horizon: int) -> np.ndarray:
    """Forecast ``horizon`` daily log returns by feeding predictions back in.

    Note: recursive forecasts of daily returns shrink toward the average
    return within a few steps, because one-day-ahead signal is weak. That is
    expected behaviour, not a bug, and is why the Monte Carlo envelope
    (driven by GARCH volatility) carries most of the information.
    """
    window = np.asarray(last_window, dtype=float).copy()
    preds = np.empty(horizon)
    for step in range(horizon):
        nxt = float(model.predict(window[np.newaxis, :])[0])
        preds[step] = nxt
        window = np.roll(window, -1)
        window[-1] = nxt
    return preds


# ------------------------------------------------------------------ evaluation


def evaluate_one_step(
    returns: np.ndarray,
    model_factory: Callable[[], object],
    window: int = DEFAULT_WINDOW,
    test_fraction: float = 0.2,
) -> dict:
    """Chronological hold-out evaluation of one-day-ahead predictions.

    Trains on the first ``1 - test_fraction`` of windows and tests on the
    rest. Compares against a naive baseline that always predicts a 0%
    return (the usual random-walk benchmark for daily prices).
    """
    data = make_sliding_windows(returns, window)
    n_test = max(1, int(len(data.y) * test_fraction))
    X_train, y_train = data.X[:-n_test], data.y[:-n_test]
    X_test, y_test = data.X[-n_test:], data.y[-n_test:]

    model = model_factory().fit(X_train, y_train)
    pred = model.predict(X_test)

    rmse = float(np.sqrt(np.mean((pred - y_test) ** 2)))
    naive_rmse = float(np.sqrt(np.mean(y_test**2)))
    # Direction: ignore days with exactly zero return.
    nonzero = y_test != 0
    directional = float(np.mean(np.sign(pred[nonzero]) == np.sign(y_test[nonzero]))) if nonzero.any() else float("nan")
    return {
        "n_train": int(len(y_train)),
        "n_test": int(n_test),
        "rmse": rmse,
        "naive_rmse": naive_rmse,
        "directional_accuracy": directional,
    }
