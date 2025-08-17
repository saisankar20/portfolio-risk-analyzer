# portfolio-risk-analyzer/analytics/risk_calculator.py
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd


def portfolio_series(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """
    Compute portfolio return series: r_p(t) = w' * r(t)
    Returns aligned Series.
    """
    weights = weights.reindex(returns.columns).fillna(0.0)
    return (returns * weights).sum(axis=1)


# --------- Core Risk Metrics ---------
def historical_var(
    returns: pd.Series,
    alpha: float = 0.95,
) -> float:
    """
    Historical VaR at confidence alpha using empirical distribution of returns.

    Definition (loss is positive): VaR_alpha = - Q_{1-alpha}(r)
    Where Q is the quantile of returns. For alpha=0.95, use the 5th percentile.

    The output is a positive number representing a loss threshold over one period.
    """
    if returns is None or returns.empty:
        return float("nan")
    q = returns.quantile(1 - alpha)
    return float(-q)


def parametric_var(
    mu: float, sigma: float, alpha: float = 0.95, assume_normal: bool = True
) -> float:
    """
    Parametric (Variance-Covariance) VaR.

    If returns ~ N(mu, sigma^2), then:
        VaR_alpha = - ( mu + z_{1-alpha} * sigma )
    where z_{1-alpha} is the standard normal quantile (e.g., z_0.05 ≈ -1.64485 for alpha=0.95).
    We return a positive loss number ⇒ VaR = -(mu + z * sigma).

    Note: Using mu/sigma per *period* of interest (daily).
    """
    if not assume_normal:
        raise NotImplementedError("Only normal assumption supported here.")
    if any(map(lambda x: (x is None) or math.isnan(x), [mu, sigma])):
        return float("nan")
    from scipy.stats import norm  # small, widely available

    z = norm.ppf(1 - alpha)
    return float(-(mu + z * sigma))


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate_annual: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """
    Sharpe Ratio (annualized):
        SR = ( E[r_p - r_f_per_period] / std(r_p) ) * sqrt(N)
    where r_f_per_period = (1 + rf_annual)^(1/N) - 1 (convert annual to per period).
    """
    if returns is None or returns.empty:
        return float("nan")
    rf_per_period = (1 + risk_free_rate_annual) ** (1 / periods_per_year) - 1
    excess = returns - rf_per_period
    mu = excess.mean()
    sigma = excess.std(ddof=1)
    if sigma == 0 or math.isnan(sigma):
        return float("nan")
    return float(mu / sigma * math.sqrt(periods_per_year))


def beta(
    asset_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """
    CAPM Beta:
        β = Cov(r_i, r_m) / Var(r_m)
    """
    df = pd.concat([asset_returns, benchmark_returns], axis=1).dropna()
    if df.shape[0] < 3:
        return float("nan")
    cov = np.cov(df.iloc[:, 0], df.iloc[:, 1], ddof=1)[0, 1]
    var_m = np.var(df.iloc[:, 1], ddof=1)
    if var_m == 0:
        return float("nan")
    return float(cov / var_m)


def max_drawdown(cum_returns: pd.Series) -> float:
    """
    Maximum Drawdown:
        For cumulative wealth series W_t = Π (1 + r_t) for simple returns
        or W_t = exp(Σ r_t) for log returns, drawdown_t = 1 - W_t / max(W_0..t)
        MDD = max(drawdown_t)

    We accept any monotonic wealth-like series; assumes > 0 values.
    """
    if cum_returns is None or cum_returns.empty:
        return float("nan")
    x = cum_returns.astype(float)
    running_max = x.cummax()
    dd = 1.0 - (x / running_max)
    return float(dd.max())


def rolling_volatility(
    returns: pd.Series, window: int = 21, periods_per_year: int = 252
) -> pd.Series:
    """
    Rolling annualized volatility:
        vol_ann(t) = std(r_{t-window+1..t}) * sqrt(N)
    """
    return returns.rolling(window).std(ddof=1) * math.sqrt(periods_per_year)
