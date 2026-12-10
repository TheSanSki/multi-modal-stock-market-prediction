# Architecture

```
Browser (frontend/: vanilla JS + Chart.js)
   │  POST /api/predict {ticker, company_name, horizon}
   ▼
FastAPI (backend/main.py)
   ├─ data_pipeline.py   prices (yfinance) + headlines (Google News RSS) → VADER → trading-day sentiment
   ├─ quantitative.py    log returns, GARCH(1,1) volatility, Monte Carlo envelope
   └─ ML_models.py       sliding windows → Random Forest / LSTM → recursive forecast, hold-out backtest
```

## Data pipeline (`backend/data_pipeline.py`)

- **Prices:** two years of daily closes from yfinance, cleaned of NaN/inf, index normalised to tz-naive trading dates.
- **News:** Google News RSS search for the company name. Title and summary are scored with NLTK VADER, extended with a few finance terms (`bullish`, `bearish`, `rally`, `plummet`, ...).
- **Aligning news to trading days:** a headline counts toward day *T* if it was published after 16:00 ET on the previous trading day and up to 16:00 ET on *T* (the market close). Within that window, scores are combined with a weighted average:

  $$ s_T = \frac{\sum_i c_i \, w_i \, (1 + \ln(1 + E_i)) \, e^{-\lambda \Delta t_i}}{\sum_i w_i \, (1 + \ln(1 + E_i)) \, e^{-\lambda \Delta t_i}} $$

  where $c_i$ is the VADER compound score, $w_i$ a per-source weight, $E_i$ engagement, $\Delta t_i$ hours before the close and $\lambda = 0.05$. Recent headlines count more.

## Models (`backend/ML_models.py`)

- **Target:** the next day's log return, $r_{t+1} = \ln(P_{t+1}/P_t)$. Log returns are roughly stationary; prices are not.
- **Inputs:** the previous 20 log returns (a sliding window). Every target is strictly after its inputs.
- **Random Forest:** 200 shallow trees (`max_depth=6`, `min_samples_leaf=5`), because daily returns are mostly noise and deep trees memorise it.
- **LSTM (optional):** one LSTM layer (32 units) + dropout + dense output, inputs standardised with training statistics, early stopping on a chronologically later validation slice. Requires TensorFlow, which is too big for Vercel, so the deployed API returns `lstm_median_path: null`.
- **Multi-day forecast:** recursive. Each predicted return is appended to the window and fed back in.
- **Backtest:** each request also trains on the first 80% of windows and reports one-day-ahead RMSE and directional accuracy on the last 20%, next to a naive "always predict 0%" baseline.

## Uncertainty (`backend/quantitative.py`)

- **GARCH(1,1)** on returns ×100 (for optimiser stability) gives a daily volatility forecast $\sigma_t$ for each future day. If the fit fails (for example on flat data), it falls back to 21-day rolling volatility.
- **Monte Carlo:** 1,000 paths with daily log return $\mu_t + \sigma_t Z$, $Z \sim \mathcal N(0,1)$, where $\mu_t$ is the model's predicted log return. The 5th and 95th percentiles at each day form the band. Simulations are seeded so the same request gives the same band.

## Why sentiment isn't a model input (yet)

Google News RSS only returns recent articles, roughly the last few weeks. Over a two-year training window that means about 95% of days have no headlines and get a neutral score of 0. Training on a feature that is almost always zero and then predicting on days where it isn't is a train/serve distribution shift. So sentiment is computed and shown, but not fed to the models. Making the project fully multi-modal needs a historical news source (for example GDELT) so that training and inference see the same feature distribution.

## Tests (`tests/`)

- `test_math.py`: log returns, the sentiment-weighting formula, the GARCH fallback, Monte Carlo band ordering.
- `test_models.py`: no look-ahead in windows, recursive forecasting, RF beats the naive baseline on an autocorrelated series *and does not* on white noise (an overfitting check).
- `test_api.py`: the response contract, reproducibility, input validation and 404 handling, with the network pipeline stubbed out.
