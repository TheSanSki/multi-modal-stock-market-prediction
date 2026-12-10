# Multi-Modal Stock Predictor

[![CI](https://github.com/TheSanSki/multi-modal-stock-market-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/TheSanSki/multi-modal-stock-market-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A full-stack forecasting dashboard. Enter a ticker and the API trains models on two years of daily returns, forecasts up to 120 trading days ahead, and wraps the forecast in a **GARCH(1,1) + Monte Carlo** uncertainty band. Every response also includes an out-of-sample **backtest against a naive baseline**, so you can see how much (or how little) the model actually knows.

<!-- TODO(Sanjay): add a screenshot of the dashboard at docs/screenshot.png and uncomment. -->
<!-- ![Dashboard](docs/screenshot.png) -->

<!-- TODO(Sanjay): if the Vercel deployment is live, add: **[Live demo →](https://YOUR-URL.vercel.app)** -->

## Features

- **FastAPI backend** with typed request/response models (Pydantic), input validation and a health endpoint.
- **Forecasting models:** a Random Forest on lagged log returns, plus an optional LSTM (TensorFlow) when installed locally.
- **Volatility modelling:** GARCH(1,1) per-day volatility forecast, with a rolling-volatility fallback when the fit fails.
- **Monte Carlo envelope:** 1,000 seeded simulations giving a 5th to 95th percentile band.
- **News sentiment:** Google News headlines scored with VADER (finance-tuned lexicon), aligned to trading days with a recency-weighted average.
- **Built-in honesty check:** hold-out RMSE and directional accuracy vs. "predict 0% return".
- **Dashboard:** vanilla JS + Chart.js fan chart; deployable to Vercel (static frontend + Python serverless API).

## Architecture

```
frontend/ (HTML, CSS, JS, Chart.js)
   │  POST /api/predict
   ▼
backend/main.py ── data_pipeline.py   yfinance prices, Google News → VADER → daily sentiment
                ├─ ML_models.py       sliding windows → Random Forest / LSTM → recursive forecast + backtest
                └─ quantitative.py    log returns → GARCH(1,1) → Monte Carlo band
```

Design details, formulas and trade-offs: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Results

<!-- TODO(Sanjay): run the app for a few tickers and paste the real "RF Backtest" numbers here. Don't round up. -->

| Ticker | Test days | RF RMSE | Naive RMSE | Directional accuracy |
|---|---|---|---|---|
| _fill in_ | | | | |

Daily returns are close to unpredictable, so expect the Random Forest to land near the naive baseline and around 50% directional accuracy. The value of this project is the end-to-end system and the uncertainty modelling, not beating the market. The test suite checks that the model *does* beat the baseline when there is a real pattern (an autocorrelated series) and *doesn't* on pure noise.

## Run locally

Requires Python 3.10+.

```bash
git clone https://github.com/TheSanSki/multi-modal-stock-market-prediction.git
cd multi-modal-stock-market-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # or requirements-ml.txt to enable the LSTM

uvicorn backend.main:app --reload
```

Open http://127.0.0.1:8000 for the dashboard; the API docs are at http://127.0.0.1:8000/docs.

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL", "company_name": "Apple", "horizon": 30}'
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

14 tests, no network calls: maths (log returns, sentiment weighting, GARCH fallback, Monte Carlo band), models (no look-ahead, recursion, overfitting check) and the API contract.

## Limitations

- **Sentiment is not a model input yet.** Google News RSS only covers recent weeks, so ~95% of the two-year training window would have a zero sentiment score. Using it would create a train/serve mismatch. A historical news archive (for example GDELT) is the fix. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#why-sentiment-isnt-a-model-input-yet).
- **Recursive forecasts are not reliable** beyond a few days. Errors compound, so the uncertainty band is the more meaningful output.
- **LSTM is local-only.** TensorFlow exceeds Vercel's serverless size limit, so the deployed API returns only the Random Forest.
- Models are retrained per request (simple, but slow for many users; caching per ticker per day is the next step).

## Deploying to Vercel

`vercel.json` serves `frontend/` as static files and routes `/api/*` to `api/index.py`, which imports the FastAPI app. `requirements.txt` deliberately excludes TensorFlow.

---

Educational project, not financial advice. MIT licensed.
