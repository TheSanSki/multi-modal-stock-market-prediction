"""Walk-forward backtesting for the return forecasters.

The API's ``evaluate_one_step`` uses a single 80/20 split, which is cheap
enough to run on every request but gives one noisy number. This module is
the offline, more rigorous version used by ``scripts/backtest.py``:

* **Walk-forward (expanding window):** the model is retrained every
  ``retrain_every`` days on all data seen so far, then predicts the next
  block of days. Every prediction uses only information available at the
  time, which mirrors how the model would actually be used.
* **Several baselines:** "predict 0%" (random walk) and "predict the
  historical mean return" (drift). A model is only interesting if it beats
  both.
* **Directional accuracy with context:** it is compared to the share of up
  days (what "always predict up" would score), and reported with a 95%
  Wilson confidence interval and a binomial test p-value against 50%.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
from scipy.stats import binomtest

from backend.ML_models import make_sliding_windows


@dataclass
class WalkForwardResult:
    n_test: int
    n_retrains: int
    model_rmse: float
    zero_rmse: float
    mean_rmse: float
    model_mae: float
    zero_mae: float
    directional_accuracy: float
    da_ci_low: float
    da_ci_high: float
    da_p_value: float  # two-sided binomial test vs. 50%
    up_day_share: float  # directional accuracy of "always predict up"

    @property
    def rmse_vs_zero(self) -> float:
        """Model RMSE divided by the random-walk RMSE. Below 1.0 means better."""
        return self.model_rmse / self.zero_rmse

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rmse_vs_zero"] = self.rmse_vs_zero
        return d


def walk_forward_backtest(
    returns: np.ndarray,
    model_factory: Callable[[], object],
    window: int,
    n_test: int,
    retrain_every: int = 21,
) -> WalkForwardResult:
    """Expanding-window walk-forward evaluation of one-day-ahead forecasts.

    Args:
        returns: 1-D array of daily log returns in chronological order.
        model_factory: zero-argument callable returning an object with
            ``fit(X, y)`` and ``predict(X)``.
        window: number of lagged returns per sample.
        n_test: how many of the final samples to forecast out of sample.
        retrain_every: retrain cadence in trading days (21 is about monthly).
    """
    data = make_sliding_windows(returns, window)
    n = len(data.y)
    if not 0 < n_test < n:
        raise ValueError(f"n_test must be between 1 and {n - 1}, got {n_test}.")

    start = n - n_test
    preds = np.empty(n_test)
    mean_preds = np.empty(n_test)
    n_retrains = 0
    for block_start in range(start, n, retrain_every):
        block_end = min(block_start + retrain_every, n)
        # Train only on samples whose target is before the block: no look-ahead.
        X_train, y_train = data.X[:block_start], data.y[:block_start]
        model = model_factory().fit(X_train, y_train)
        n_retrains += 1
        sl = slice(block_start - start, block_end - start)
        preds[sl] = model.predict(data.X[block_start:block_end])
        mean_preds[sl] = y_train.mean()

    y_test = data.y[start:]
    nonzero = y_test != 0
    hits = int(np.sum(np.sign(preds[nonzero]) == np.sign(y_test[nonzero])))
    trials = int(nonzero.sum())
    test = binomtest(hits, trials, p=0.5)
    ci = test.proportion_ci(confidence_level=0.95, method="wilson")

    return WalkForwardResult(
        n_test=n_test,
        n_retrains=n_retrains,
        model_rmse=_rmse(preds, y_test),
        zero_rmse=_rmse(np.zeros_like(y_test), y_test),
        mean_rmse=_rmse(mean_preds, y_test),
        model_mae=float(np.mean(np.abs(preds - y_test))),
        zero_mae=float(np.mean(np.abs(y_test))),
        directional_accuracy=hits / trials,
        da_ci_low=float(ci.low),
        da_ci_high=float(ci.high),
        da_p_value=float(test.pvalue),
        up_day_share=float(np.mean(y_test[nonzero] > 0)),
    )


def _rmse(pred: np.ndarray, actual: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - actual) ** 2)))
