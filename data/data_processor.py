# portfolio-risk-analyzer/data/data_processor.py
from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Tuple, Optional

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


def to_price_frame(
    rows: List[Tuple[str, str, float, float, float, float, float, int]]
) -> pd.DataFrame:
    """
    Convert DB price rows to a pivoted DataFrame indexed by date with columns per symbol (Adj Close).
    """
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(
        rows,
        columns=["symbol", "date", "open", "high", "low", "close", "adj_close", "volume"],
    )
    df["date"] = pd.to_datetime(df["date"])
    px = df.pivot_table(index="date", columns="symbol", values="adj_close").sort_index()
    return px


def compute_returns(prices: pd.DataFrame, method: str = "log") -> pd.DataFrame:
    """
    Compute daily returns from adjusted close prices.

    Simple returns: r_t = P_t / P_{t-1} - 1
    Log returns:    r_t = ln(P_t) - ln(P_{t-1})

    Log returns aggregate additively and are common in risk modeling.
    """
    if prices is None or prices.empty:
        return pd.DataFrame()
    prices = prices.ffill().dropna(how="all")
    if method == "simple":
        rets = prices.pct_change()
    elif method == "log":
        rets = np.log(prices / prices.shift(1))
    else:
        raise ValueError("method must be 'simple' or 'log'")
    return rets.dropna(how="all")


def align_on_business_days(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    idx = pd.bdate_range(df.index.min(), df.index.max())
    out = df.reindex(idx).ffill()
    out.index.name = "date"
    return out


def validate_weights(holdings: Dict[str, float]) -> Dict[str, float]:
    if not holdings:
        raise ValueError("Holdings cannot be empty.")
    weights = {k.upper(): float(v) for k, v in holdings.items() if v > 0}
    s = sum(weights.values())
    if s <= 0:
        raise ValueError("Sum of positive weights must be > 0.")
    return {k: v / s for k, v in weights.items()}
