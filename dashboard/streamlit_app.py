# portfolio-risk-analyzer/dashboard/streamlit_app.py
from __future__ import annotations

import logging
import os
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from data.database_manager import DatabaseManager
from data.data_fetcher import fetch_and_store_prices
from data.data_processor import to_price_frame, compute_returns, align_on_business_days, validate_weights
from analytics.risk_calculator import (
    historical_var, parametric_var, sharpe_ratio, max_drawdown, rolling_volatility
)
from analytics.portfolio_metrics import (
    compute_portfolio_returns, cumulative_returns_from_log, correlation_matrix, max_sharpe_allocation, rebalance_suggestions
)
from analytics.market_analysis import sector_allocation, benchmark_comparison
from .charts import line_timeseries, histogram_series, heatmap, scatter_vol_return, bar_sector, drawdown
from .components.widgets import portfolio_input, date_range_controls, metrics_cards

# --------------- Setup ---------------
logging.basicConfig(level=os.getenv("LOGLEVEL", "INFO"))
st.set_page_config(page_title="Portfolio Risk Analytics", layout="wide")


@st.cache_data(show_spinner=False)
def _get_prices(db_path: str, symbols: list[str], start: str, end: str) -> pd.DataFrame:
    db = DatabaseManager()
    fetch_and_store_prices(db, symbols, start, end, auto_metadata=True)
    rows = db.get_price_history(symbols, start, end)
    px = to_price_frame(rows)
    return px


def main():
    st.title("📊 Portfolio Risk Analytics Dashboard")

    # Controls
    rf = st.sidebar.number_input("Risk-free (annual, e.g. 0.02 = 2%)", min_value=0.0, max_value=0.2, value=0.02, step=0.005)
    benchmark = st.sidebar.text_input("Benchmark ticker (for beta/TE/IR)", value="SPY").upper().strip()
    st.sidebar.caption("Tip: Use a broad ETF like SPY, VT, QQQ, IWM, etc.")

    default_weights = {"AAPL": 0.25, "MSFT": 0.25, "GOOGL": 0.25, "AMZN": 0.25}
    holdings = portfolio_input(default=default_weights)
    start, end = date_range_controls()

    if not holdings:
        st.warning("Add at least one asset with a positive weight.")
        st.stop()

    name = st.text_input("Portfolio Name", value="My Demo Portfolio").strip()
    symbols = sorted(holdings.keys() | {benchmark})

    # Data
    with st.spinner("Fetching and caching market data…"):
        px = _get_prices("portfolio.db", symbols, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
    if px.empty or px.shape[0] < 30:
        st.error("Not enough price history found for the selected period.")
        st.stop()

    px = px.loc[:, sorted(px.columns)]
    prices = align_on_business_days(px)
    rets = compute_returns(prices, method="log").dropna()

    # Separate portfolio & benchmark
    bench_ret = rets[benchmark].rename(benchmark)
    asset_returns = rets.drop(columns=[benchmark], errors="ignore")

    weights = validate_weights({k: v for k, v in holdings.items() if k in asset_returns.columns})
    port_ret = compute_portfolio_returns(asset_returns, weights)

    # Performance & Risk
    cum = cumulative_returns_from_log(port_ret)
    sr = sharpe_ratio(port_ret, risk_free_rate_annual=rf)
    hv = historical_var(port_ret, alpha=0.95)
    from scipy.stats import norm
    pv = parametric_var(port_ret.mean(), port_ret.std(ddof=1), alpha=0.95)
    mdd = max_drawdown(cum)
    roll_vol = rolling_volatility(port_ret, window=21)

    # Optimization
    opt_w = max_sharpe_allocation(asset_returns, risk_free_rate_annual=rf, nonnegative=True)
    deltas = rebalance_suggestions(pd.Series(weights), opt_w)

    # Benchmark analytics
    if benchmark in rets.columns:
        bm = benchmark_comparison(port_ret, bench_ret, risk_free_rate_annual=rf)
    else:
        bm = {"tracking_error": np.nan, "information_ratio": np.nan, "alpha": np.nan, "beta": np.nan}

    # Layout
    st.markdown("### Current Portfolio Metrics")
    metrics_cards(
        {
            "Sharpe (ann)": sr,
            "VaR 95% (1d)": hv,
            "Parametric VaR 95% (1d)": pv,
            "Max Drawdown": mdd,
            "Ann Vol (21d)": roll_vol.dropna().iloc[-1] if roll_vol.notna().any() else np.nan,
        }
    )

    # Charts
    st.plotly_chart(line_timeseries(prices[asset_returns.columns], "Adjusted Close Prices"), use_container_width=True)

    colA, colB = st.columns(2)
    with colA:
        st.plotly_chart(line_timeseries(cum.to_frame("Wealth"), "Portfolio Cumulative Wealth (log returns)"), use_container_width=True)
        st.plotly_chart(drawdown(cum, "Portfolio Drawdown"), use_container_width=True)
    with colB:
        st.plotly_chart(histogram_series(port_ret, "Distribution of Daily Portfolio Returns (log)"), use_container_width=True)
        st.plotly_chart(heatmap(correlation_matrix(asset_returns), "Asset Return Correlation"), use_container_width=True)

    # Sector
    md = DatabaseManager().get_symbol_metadata(list(weights.keys()))
    sect = sector_allocation(weights, md)
    st.plotly_chart(bar_sector(sect, "Sector Allocation (by weight)"), use_container_width=True)

    # Optimization & Rebalancing
    st.markdown("### Suggested Max-Sharpe Allocation (Heuristic)")
    st.dataframe(opt_w.rename("Target Weight").to_frame().style.format("{:.4f}"), use_container_width=True)
    if not deltas.empty:
        st.info("**Rebalance suggestions** (positive=buy / negative=sell, threshold=2%):")
        st.dataframe(deltas.rename("Δ weight").to_frame().style.format("{:.4f}"), use_container_width=True)
    else:
        st.success("Current weights are within ±2% of target.")

    # Benchmark section
    if benchmark in rets.columns:
        st.markdown(f"### vs. Benchmark: {benchmark}")
        st.write(
            {
                "Tracking Error (ann)": round(bm["tracking_error"], 4) if bm["tracking_error"] == bm["tracking_error"] else "—",
                "Information Ratio": round(bm["information_ratio"], 4) if bm["information_ratio"] == bm["information_ratio"] else "—",
                "CAPM Alpha (ann)": round(bm["alpha"], 4) if bm["alpha"] == bm["alpha"] else "—",
                "Beta": round(bm["beta"], 4) if bm["beta"] == bm["beta"] else "—",
            }
        )

    # Persist metrics snapshot
    try:
        db = DatabaseManager()
        pid = db.upsert_portfolio(name, weights)
        db.save_metrics(
            portfolio_id=pid,
            as_of=datetime.utcnow().date().isoformat(),
            metrics={
                "sharpe_annual": sr,
                "var95_hist_1d": hv,
                "var95_param_1d": pv,
                "max_drawdown": mdd,
                "ann_vol_21d": roll_vol.dropna().iloc[-1] if roll_vol.notna().any() else np.nan,
                "beta_vs_" + benchmark: bm.get("beta", np.nan),
                "alpha_vs_" + benchmark: bm.get("alpha", np.nan),
                "te_vs_" + benchmark: bm.get("tracking_error", np.nan),
                "ir_vs_" + benchmark: bm.get("information_ratio", np.nan),
            },
            lookback_days=252,
            notes="Daily log-returns; heuristic max-Sharpe target.",
        )
        st.caption(f"Saved metrics snapshot for portfolio **{name}**.")
    except Exception as e:
        st.warning(f"Could not save metrics snapshot: {e}")


if __name__ == "__main__":
    main()
