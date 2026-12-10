"""API contract tests with the data pipeline stubbed out (no network)."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import backend.main as main


@pytest.fixture
def client(monkeypatch):
    def fake_pipeline(ticker, company_name, period):
        rng = np.random.default_rng(0)
        idx = pd.bdate_range("2023-01-02", periods=300)
        close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, len(idx))))
        return pd.DataFrame({"Close": close, "Sentiment": 0.1}, index=idx)

    monkeypatch.setattr(main, "build_integrated_pipeline", fake_pipeline)
    monkeypatch.setattr(main, "train_lstm_configuration", lambda X, y: None)  # keep tests fast, no TF
    return TestClient(main.app)


def test_predict_returns_consistent_shapes(client):
    resp = client.post("/api/predict", json={"ticker": "test", "company_name": "Test Inc", "horizon": 15})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["dates"]) == 15
    assert len(body["rf_median_path"]) == 15
    assert len(body["lower_volatility_bound"]) == 15
    assert body["lstm_median_path"] is None
    assert len(body["historical_prices"]) == len(body["historical_dates"]) == 300
    assert all(lo <= hi for lo, hi in zip(body["lower_volatility_bound"], body["upper_volatility_bound"]))
    assert body["dates"][0] > body["historical_dates"][-1]
    assert body["backtest"]["n_test"] > 0


def test_predict_is_reproducible(client):
    payload = {"ticker": "TEST", "company_name": "Test Inc", "horizon": 10}
    assert client.post("/api/predict", json=payload).json() == client.post("/api/predict", json=payload).json()


def test_horizon_is_validated(client):
    resp = client.post("/api/predict", json={"ticker": "TEST", "company_name": "Test Inc", "horizon": 500})
    assert resp.status_code == 422


def test_unknown_ticker_is_404(monkeypatch):
    monkeypatch.setattr(main, "build_integrated_pipeline", lambda **kw: pd.DataFrame(columns=["Close", "Sentiment"]))
    resp = TestClient(main.app).post("/api/predict", json={"ticker": "ZZZZ", "company_name": "Nope"})
    assert resp.status_code == 404


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}
