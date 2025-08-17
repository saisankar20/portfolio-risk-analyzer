# portfolio-risk-analyzer/tests/test_risk_calculator.py
import numpy as np
import pandas as pd

from analytics.risk_calculator import historical_var, sharpe_ratio, beta, max_drawdown
from analytics.portfolio_metrics import cumulative_returns_from_log


def test_historical_var_simple():
    # 100 days of ~N(0, 1%) log returns
    np.random.seed(0)
    r = pd.Series(np.random.normal(0, 0.01, 1000))
    v = historical_var(r, alpha=0.95)
    # For normal 0,1% VaR ~ 1.645 * 1% = 1.645% (approx)
    assert 0.012 < v < 0.02


def test_sharpe_ratio_constant_positive():
    r = pd.Series([0.001] * 252)  # 0.1% daily
    sr = sharpe_ratio(r, risk_free_rate_annual=0.0)
    # Zero stdev => NaN
    assert np.isnan(sr)


def test_beta_known():
    # Perfect 2x beta: asset = 2 * market
    market = pd.Series(np.linspace(-0.01, 0.01, 100))
    asset = 2 * market
    b = beta(asset, market)
    assert 1.95 < b < 2.05


def test_max_drawdown():
    # Wealth climbs to 2, drops to 1.5 => dd=25%
    w = pd.Series([1.0, 1.2, 1.5, 2.0, 1.5])
    mdd = max_drawdown(w)
    assert 0.24 < mdd < 0.26


def test_cumulative_from_log():
    r = pd.Series([0.0, 0.0, 0.0])
    w = cumulative_returns_from_log(r)
    assert np.allclose(w.values, [1.0, 1.0, 1.0])
