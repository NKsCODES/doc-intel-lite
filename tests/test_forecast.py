import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from docintel.forecast import backtest, compare, lag_features, regressor_forecaster, seasonal_naive


def test_seasonal_naive_is_exact_on_a_pure_seasonal_series():
    series = np.tile([1.0, 2.0, 3.0, 4.0], 10)
    assert backtest(series, seasonal_naive(season=4), horizon=4) == pytest.approx(0.0)


def test_lag_features_shape():
    X, y = lag_features(np.arange(10.0), n_lags=3)
    assert X.shape == (7, 3)
    assert list(X[0]) == [0, 1, 2] and y[0] == 3


def test_regressor_forecaster_beats_naive_on_a_trend():
    series = np.arange(60, dtype=float) * 2.0 + 5.0
    result = compare(series, {
        "naive": seasonal_naive(1),
        "linear_lags": regressor_forecaster(LinearRegression, n_lags=6),
    }, horizon=6)
    maes = dict(zip(result["model"], result["mae"]))
    assert maes["linear_lags"] < maes["naive"]
    assert result.filter(result["model"] == "linear_lags")["improvement_vs_baseline_pct"][0] > 90


def test_backtest_rejects_short_series():
    with pytest.raises(ValueError):
        backtest(np.arange(5.0), seasonal_naive(1), horizon=3, folds=3)
