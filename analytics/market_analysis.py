# portfolio-risk-analyzer/analytics/market_analysis.py
from __future__ import annotations

import math
from typing import Dict, Optional

import pandas as pd

from .risk_calculator import beta as capm_beta


def sector_allocation(holdings: Dict[str, float], metadata: Dict[str, Dict[str, Optional[str]]]) -> pd.Series:
    """
    Aggregate weights by sector from symbol metadata. Unknown -> 'Unknown'.
    """
    s = pd.Series(holdings, dtype=float)
    sectors = []
    for sym in s.index:
        info = metadata.get(sym.upper(), {})
        sector = (info or {}).get("sector") or "Unknown"
        sectors.append(sector)
    df = pd.DataFrame({"symbol": s.index, "weight": s.values, "sector": sectors})
    return df.groupby("sector")["weight"].sum().sort_values(ascending=False)


def benchmark_comparison(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    risk_free_rate_annual: float = 0.0,
    periods_per_year: int = 252,
) -> Dict[str, float]:
    """
    Compute tracking error (TE), information ratio (IR), and CAPM alpha.

    active_t = r_p - r_b
    TE_ann = std(active) * sqrt(N)
    IR     = mean(active)/std(active) * sqrt(N)
    Alpha (annualized) from CAPM:
        alpha = [E(r_p) - r_f] - β [E(r_b) - r_f], then multiply by N to annualize
    """
    df = pd.concat([portfolio_returns, benchmark_returns], axis=1).dropna()
    if df.shape[0] < 5:
        return {"tracking_error": float("nan"), "information_ratio": float("nan"), "alpha": float("nan"), "beta": float("nan")}

    rp = df.iloc[:, 0]
    rb = df.iloc[:, 1]
    active = rp - rb

    te = active.std(ddof=1) * math.sqrt(periods_per_year)
    ir = (active.mean() / active.std(ddof=1)) * math.sqrt(periods_per_year) if active.std(ddof=1) > 0 else float("nan")

    rf_per_period = (1 + risk_free_rate_annual) ** (1 / periods_per_year) - 1
    b = capm_beta(rp, rb)
    alpha = ((rp.mean() - rf_per_period) - b * (rb.mean() - rf_per_period)) * periods_per_year

    return {"tracking_error": float(te), "information_ratio": float(ir), "alpha": float(alpha), "beta": float(b)}
