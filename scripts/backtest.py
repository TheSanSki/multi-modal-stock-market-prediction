"""Reproducible walk-forward backtest of the Random Forest forecaster.

Downloads adjusted daily closes from Yahoo Finance for a fixed date range,
runs an expanding-window walk-forward backtest per ticker and writes:

  results/backtest_results.csv   one row per ticker, every metric
  results/backtest_results.md    the table used in the README

Usage (needs internet access to Yahoo Finance):

    python -m scripts.backtest
    python -m scripts.backtest --tickers AAPL MSFT --test-start 2024-01-01

The date range is fixed (not "last 2 years") so that re-running the script
gives the same numbers, as long as Yahoo doesn't revise its history.
"""

from __future__ import annotations

import argparse
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import yfinance as yf

from backend.evaluation import walk_forward_backtest
from backend.ML_models import DEFAULT_WINDOW, RandomForestForecaster

# Mix of sectors and volatility levels, plus the S&P 500 ETF as a benchmark.
DEFAULT_TICKERS = ["SPY", "AAPL", "MSFT", "JPM", "XOM", "JNJ", "TSLA", "NVDA"]
TRAIN_START = "2015-01-01"
TEST_START = "2023-01-01"
END = "2026-01-01"  # exclusive: data up to 2025-12-31

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
logger = logging.getLogger("backtest")


def load_log_returns(ticker: str, start: str, end: str) -> pd.Series:
    """Daily log returns of split- and dividend-adjusted closes."""
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError(f"No data for {ticker}.")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):  # newer yfinance returns MultiIndex columns
        close = close[ticker]
    close = close.dropna()
    return np.log(close).diff().dropna()


def run(tickers: list[str], train_start: str, test_start: str, end: str, window: int, retrain_every: int) -> pd.DataFrame:
    rows = []
    for ticker in tickers:
        returns = load_log_returns(ticker, train_start, end)
        # Sample i predicts returns[i + window], so target dates start at index `window`.
        target_dates = returns.index[window:]
        n_test = int((target_dates >= pd.Timestamp(test_start)).sum())
        logger.info("%s: %d returns, %d out-of-sample days", ticker, len(returns), n_test)
        res = walk_forward_backtest(
            returns.to_numpy(), RandomForestForecaster, window=window, n_test=n_test, retrain_every=retrain_every
        )
        rows.append({"ticker": ticker, "first_test_day": target_dates[-n_test].date(), **res.to_dict()})
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, meta: str) -> str:
    lines = [
        "| Ticker | Test days | RF RMSE / random-walk RMSE | RF vs. mean-return RMSE | Directional accuracy (95% CI) | p vs. 50% | Up-day share |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in df.itertuples():
        lines.append(
            f"| {r.ticker} | {r.n_test} | {r.rmse_vs_zero:.3f} | {r.model_rmse / r.mean_rmse:.3f} | "
            f"{r.directional_accuracy:.1%} ({r.da_ci_low:.1%}–{r.da_ci_high:.1%}) | {r.da_p_value:.2f} | {r.up_day_share:.1%} |"
        )
    return "\n".join(lines) + f"\n\n{meta}\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    p.add_argument("--train-start", default=TRAIN_START)
    p.add_argument("--test-start", default=TEST_START)
    p.add_argument("--end", default=END, help="exclusive end date")
    p.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    p.add_argument("--retrain-every", type=int, default=21)
    args = p.parse_args()

    df = run(args.tickers, args.train_start, args.test_start, args.end, args.window, args.retrain_every)

    meta = (
        f"_Walk-forward, expanding window, retrained every {args.retrain_every} trading days. "
        f"Training data from {args.train_start}, out-of-sample {args.test_start} to {args.end} (exclusive). "
        f"Generated {datetime.now(timezone.utc):%Y-%m-%d} with yfinance {yf.__version__}, "
        f"scikit-learn {sklearn.__version__}, Python {platform.python_version()}._"
    )
    md = to_markdown(df, meta)
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / "backtest_results.csv", index=False, float_format="%.6g")
    (RESULTS_DIR / "backtest_results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
