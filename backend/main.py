"""FastAPI app: POST /api/predict returns historical prices, model forecasts
and a GARCH + Monte Carlo uncertainty envelope.

Run locally:  uvicorn backend.main:app --reload
"""

import logging
import os
from pathlib import Path
from datetime import timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.data_pipeline import build_integrated_pipeline
from backend.ML_models import (
    DEFAULT_WINDOW,
    RandomForestForecaster,
    evaluate_one_step,
    make_sliding_windows,
    recursive_multi_step_forecast,
    train_lstm_configuration,
    train_random_forest_baseline,
)
from backend.quantitative import calculate_log_returns, forecast_volatility, generate_monte_carlo_envelope

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MC_SEED = 7  # fixed so the same request returns the same envelope

app = FastAPI(title="Multi-Modal Stock Predictor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # public, read-only API with no cookies
    allow_credentials=False,  # browsers reject credentials combined with a wildcard origin
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=10, description="Stock ticker symbol, e.g. AAPL")
    company_name: str = Field(..., min_length=1, max_length=100, description="Company name for the news search")
    horizon: int = Field(default=90, ge=1, le=120, description="Forecast horizon in trading days")


class Backtest(BaseModel):
    """One-day-ahead hold-out results for the Random Forest (last 20% of history)."""

    n_train: int
    n_test: int
    rmse: float
    naive_rmse: float
    directional_accuracy: float


class PredictionResponse(BaseModel):
    dates: List[str]
    historical_dates: List[str]
    historical_prices: List[float]
    lstm_median_path: Optional[List[float]]  # null when TensorFlow isn't installed (e.g. on Vercel)
    rf_median_path: List[float]
    lower_volatility_bound: List[float]
    upper_volatility_bound: List[float]
    recent_sentiment: float
    backtest: Backtest


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


def _price_path(last_price: float, log_returns: np.ndarray) -> List[float]:
    """Deterministic price path implied by a sequence of predicted log returns."""
    return (last_price * np.exp(np.cumsum(log_returns))).tolist()


@app.post("/api/predict", response_model=PredictionResponse)
def predict_stock_endpoint(request: PredictionRequest) -> PredictionResponse:
    ticker = request.ticker.strip().upper()
    logger.info("Prediction for %s (%s), horizon %d", ticker, request.company_name, request.horizon)

    df = build_integrated_pipeline(ticker=ticker, company_name=request.company_name, period="2y")
    if df.empty or "Close" not in df.columns or len(df) <= DEFAULT_WINDOW + 30:
        raise HTTPException(status_code=404, detail=f"Not enough price history found for '{ticker}'.")

    try:
        historical_dates = [d.strftime("%Y-%m-%d") for d in pd.to_datetime(df.index)]
        historical_prices = df["Close"].astype(float).tolist()
        last_price = historical_prices[-1]

        # Drop the artificial 0.0 return on the first day before modelling.
        returns = calculate_log_returns(df["Close"]).iloc[1:].to_numpy()

        # 1. Models: next-day log return from the previous DEFAULT_WINDOW returns.
        data = make_sliding_windows(returns, DEFAULT_WINDOW)
        last_window = returns[-DEFAULT_WINDOW:]

        rf_model = train_random_forest_baseline(data.X, data.y)
        rf_returns = recursive_multi_step_forecast(rf_model, last_window, request.horizon)

        lstm_model = train_lstm_configuration(data.X, data.y)
        lstm_returns = (
            recursive_multi_step_forecast(lstm_model, last_window, request.horizon) if lstm_model is not None else None
        )

        # 2. Uncertainty: GARCH(1,1) volatility + Monte Carlo around the primary model's drift.
        vols = forecast_volatility(pd.Series(returns), horizon=request.horizon)
        primary_returns = lstm_returns if lstm_returns is not None else rf_returns
        envelope = generate_monte_carlo_envelope(
            current_price=last_price,
            expected_returns=primary_returns,
            forecasted_vols=vols,
            horizon=request.horizon,
            num_simulations=1000,
            seed=MC_SEED,
        )

        # 3. Honest evaluation: how does the RF do on unseen recent history?
        backtest = evaluate_one_step(returns, RandomForestForecaster, DEFAULT_WINDOW)

        future_dates = pd.bdate_range(start=df.index[-1] + timedelta(days=1), periods=request.horizon)
        recent_sentiment = float(df["Sentiment"].iloc[-5:].mean()) if "Sentiment" in df else 0.0

        return PredictionResponse(
            dates=future_dates.strftime("%Y-%m-%d").tolist(),
            historical_dates=historical_dates,
            historical_prices=historical_prices,
            lstm_median_path=_price_path(last_price, lstm_returns) if lstm_returns is not None else None,
            rf_median_path=_price_path(last_price, rf_returns),
            lower_volatility_bound=envelope["lower_bound"],
            upper_volatility_bound=envelope["upper_bound"],
            recent_sentiment=0.0 if np.isnan(recent_sentiment) else recent_sentiment,
            backtest=Backtest(**backtest),
        )
    except Exception:
        logger.exception("Prediction pipeline failed for %s", ticker)
        raise HTTPException(status_code=500, detail="Prediction pipeline failed. See server logs.")


# Local development convenience: `uvicorn backend.main:app` also serves the
# dashboard at http://127.0.0.1:8000. On Vercel the static build serves it.
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.is_dir() and not os.environ.get("VERCEL"):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
