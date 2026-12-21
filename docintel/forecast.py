"""Forecasting with foundation models, always compared against a simple baseline.

* `timesfm_forecaster`: Google's TimesFM time-series foundation model (zero-shot).
* `tabpfn_forecaster`: TabPFN tabular foundation model on lag features.
* `seasonal_naive`: repeats the last season; the baseline every model must beat.

`backtest` uses a rolling origin so each model is scored on the same held-out windows.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import polars as pl

Forecaster = Callable[[np.ndarray, int], np.ndarray]


def seasonal_naive(season: int = 1) -> Forecaster:
    def forecast(history: np.ndarray, horizon: int) -> np.ndarray:
        last = history[-season:]
        return np.array([last[i % season] for i in range(horizon)], dtype=float)
    return forecast


def lag_features(series: np.ndarray, n_lags: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the previous n_lags values (X) and the next value (y)."""
    X = np.array([series[i - n_lags:i] for i in range(n_lags, len(series))], dtype=float)
    y = np.asarray(series[n_lags:], dtype=float)
    return X, y


def regressor_forecaster(make_model: Callable[[], object], n_lags: int = 12) -> Forecaster:
    """Turn any scikit-learn-style regressor into a recursive multi-step forecaster."""
    def forecast(history: np.ndarray, horizon: int) -> np.ndarray:
        X, y = lag_features(history, n_lags)
        model = make_model()
        model.fit(X, y)
        window = list(history[-n_lags:])
        preds = []
        for _ in range(horizon):
            nxt = float(model.predict(np.array([window[-n_lags:]]))[0])
            preds.append(nxt)
            window.append(nxt)
        return np.array(preds)
    return forecast


def tabpfn_forecaster(n_lags: int = 12) -> Forecaster:
    from tabpfn import TabPFNRegressor  # optional dependency; downloads weights on first use

    return regressor_forecaster(lambda: TabPFNRegressor(device="cpu"), n_lags)


def timesfm_forecaster(checkpoint: str = "google/timesfm-1.0-200m-pytorch", context_len: int = 512) -> Forecaster:
    """Zero-shot TimesFM on CPU. Written against the timesfm 1.x API; check your installed version."""
    import timesfm

    model = timesfm.TimesFm(
        hparams=timesfm.TimesFmHparams(backend="cpu", per_core_batch_size=8, horizon_len=128, context_len=context_len),
        checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id=checkpoint),
    )

    def forecast(history: np.ndarray, horizon: int) -> np.ndarray:
        point, _ = model.forecast([history[-context_len:]], freq=[0])
        return np.asarray(point[0][:horizon], dtype=float)
    return forecast


def backtest(series: np.ndarray, forecaster: Forecaster, horizon: int, folds: int = 3) -> float:
    """Mean absolute error over `folds` rolling-origin windows at the end of the series."""
    series = np.asarray(series, dtype=float)
    errors = []
    for f in range(folds, 0, -1):
        cut = len(series) - f * horizon
        if cut <= 0:
            raise ValueError("Series too short for this horizon and number of folds")
        pred = forecaster(series[:cut], horizon)
        errors.append(np.mean(np.abs(pred - series[cut:cut + horizon])))
    return float(np.mean(errors))


def compare(series: np.ndarray, forecasters: dict[str, Forecaster], horizon: int, folds: int = 3) -> pl.DataFrame:
    """MAE per model and its improvement over the first entry (the baseline)."""
    names = list(forecasters)
    maes = {name: backtest(series, forecasters[name], horizon, folds) for name in names}
    base = maes[names[0]]
    return pl.DataFrame({
        "model": names,
        "mae": [round(maes[n], 4) for n in names],
        "improvement_vs_baseline_pct": [round(100 * (base - maes[n]) / base, 1) if base else None for n in names],
    })
