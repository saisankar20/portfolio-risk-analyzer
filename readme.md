# Portfolio Risk Analyzer

A production-ready **Portfolio Risk Analytics Dashboard** demonstrating quant research, database design, and interactive visualization. Built with Python (pandas/numpy), **SQLite**, **Streamlit**, **Plotly**, and **yfinance**.

## Features

- **Risk Metrics**: Historical & parametric **VaR (95%)**, **Sharpe Ratio** (annualized), **Max Drawdown**, **Rolling Volatility**  
- **Performance**: Cumulative wealth (log returns), correlation matrix, distribution histograms  
- **Optimization**: Heuristic **max-Sharpe** allocation (Σ⁻¹μ) with non-negative projection + **rebalance suggestions**  
- **Market Analysis**: Sector allocation via ticker metadata; benchmark **TE/IR/Alpha/Beta**  
- **Persistence**: Idempotent **SQLite** schema for prices, portfolios, metrics snapshots, and symbol metadata  

## Quickstart

```bash
# 1) Create env
python -m venv .venv
source .venv/bin/activate  # (Windows) .venv\Scripts\activate

# 2) Install
pip install -U pip
pip install -r requirements.txt

# 3) Run tests (sanity)
pytest -q

# 4) Launch Streamlit app
streamlit run dashboard/streamlit_app.py
