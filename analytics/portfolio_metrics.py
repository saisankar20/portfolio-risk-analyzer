# portfolio-risk-analyzer/analytics/portfolio_metrics.py
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .risk_calculator import portfolio_series


def cumulative_returns_from_log(returns: pd.Series) -> pd.Series:
    """
    Given log returns, wealth_t = exp(Σ r_i) normalized to start at 1.0
    """
    if returns is None or returns.empty:
        return returns
    return (returns.cumsum()).apply(np.exp)


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.corr()


def compute_portfolio_returns(returns: pd.DataFrame, weights: Dict[str, float]) -> pd.Series:
    w = pd.Series(weights, dtype=float)
    return portfolio_series(returns, w)


# --------- Simple Mean-Variance Optimization ----------
def max_sharpe_allocation(
    returns: pd.DataFrame,
    risk_free_rate_annual: float = 0.0,
    periods_per_year: int = 252,
    nonnegative: bool = True,
) -> pd.Series:
    """
    Compute an approximate maximum Sharpe portfolio:

    Unconstrained analytic solution (not scale-invariant with constraints):
        w* ∝ Σ^{-1} (μ - r_f_per_period)
        Then normalize to sum(w)=1.
    If nonnegative=True, project negative weights to 0 and renormalize (heuristic).

    This avoids heavy dependencies while giving strong baseline behavior.
    """
    if returns.empty:
        return pd.Series(dtype=float)

    rf_per_period = (1 + risk_free_rate_annual) ** (1 / periods_per_year) - 1
    mu = returns.mean()
    cov = returns.cov()
    # Numerical stability
    cov += np.eye(cov.shape[0]) * 1e-9

    try:
        inv = np.linalg.pinv(cov.values)
        excess = (mu - rf_per_period).values.reshape(-1, 1)
        w = (inv @ excess).ravel()
    except Exception:
        # Fallback equal weights
        w = np.ones(len(mu)) / len(mu)

    w = pd.Series(w, index=returns.columns, dtype=float)

    if nonnegative:
        w[w < 0] = 0.0

    s = w.sum()
    if s <= 0:
        w = pd.Series(1.0 / len(w), index=w.index)
    else:
        w = w / s
    return w


def rebalance_suggestions(current_w: pd.Series, target_w: pd.Series, threshold: float = 0.02) -> pd.Series:
    """
    Suggest trades when |delta| >= threshold. Positive => buy, negative => sell.
    """
    idx = sorted(set(current_w.index) | set(target_w.index))
    cur = current_w.reindex(idx).fillna(0.0)
    tgt = target_w.reindex(idx).fillna(0.0)
    delta = tgt - cur
    mask = delta.abs() >= threshold
    return delta.where(mask).dropna()
