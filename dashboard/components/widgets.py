# portfolio-risk-analyzer/dashboard/components/widgets.py
from __future__ import annotations

from typing import Dict, Tuple
import streamlit as st
import pandas as pd


def portfolio_input(default: Dict[str, float] | None = None) -> Dict[str, float]:
    """
    Render a small weights editor. User can paste tickers & weights; we normalize in the backend.
    """
    st.subheader("Portfolio Weights")
    st.caption("Enter tickers and weights (they will be normalized to sum to 1).")

    df = pd.DataFrame(
        [{"Symbol": k, "Weight": v} for k, v in (default or {"AAPL": 0.25, "MSFT": 0.25, "GOOGL": 0.25, "AMZN": 0.25}).items()]
    )
    edited = st.data_editor(
        df,
        num_rows="dynamic",
        key="weights_editor",
        use_container_width=True,
        hide_index=True,
        column_config={"Symbol": st.column_config.TextColumn(width="small"), "Weight": st.column_config.NumberColumn(format="%.4f")},
    )
    data = {str(r["Symbol"]).upper(): float(r["Weight"]) for _, r in edited.iterrows() if str(r["Symbol"]).strip()}
    return {k: v for k, v in data.items() if v > 0}


def date_range_controls() -> Tuple[pd.Timestamp, pd.Timestamp]:
    col1, col2 = st.columns(2)
    start = col1.date_input("Start", pd.to_datetime("today") - pd.Timedelta(days=365 * 3))
    end = col2.date_input("End", pd.to_datetime("today"))
    return pd.to_datetime(start), pd.to_datetime(end)


def metrics_cards(metrics: Dict[str, float]) -> None:
    cols = st.columns(min(4, len(metrics)) or 1)
    for i, (k, v) in enumerate(metrics.items()):
        with cols[i % len(cols)]:
            st.metric(k, f"{v:.4f}" if v == v else "—")
