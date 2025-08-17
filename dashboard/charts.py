# portfolio-risk-analyzer/dashboard/charts.py
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def line_timeseries(df: pd.DataFrame, title: str):
    fig = px.line(df, title=title)
    fig.update_layout(legend_title_text="", hovermode="x unified")
    return fig


def histogram_series(s: pd.Series, title: str):
    fig = px.histogram(s.dropna(), nbins=50, title=title)
    fig.update_layout(bargap=0.02)
    return fig


def heatmap(df: pd.DataFrame, title: str):
    fig = px.imshow(df, text_auto=True, aspect="auto", title=title, color_continuous_scale="RdBu", zmin=-1, zmax=1)
    return fig


def scatter_vol_return(vol: pd.Series, ret: pd.Series, title: str):
    df = pd.DataFrame({"Volatility (ann)": vol, "Return (ann)": ret})
    fig = px.scatter(df, x="Volatility (ann)", y="Return (ann)", text=df.index, title=title)
    fig.update_traces(textposition="top center")
    return fig


def bar_sector(s: pd.Series, title: str):
    fig = px.bar(s.reset_index().rename(columns={"index": "Sector", 0: "Weight"}), x="Sector", y="Weight", title=title)
    fig.update_layout(xaxis_tickangle=-30)
    return fig


def drawdown(cum_wealth: pd.Series, title: str):
    running_max = cum_wealth.cummax()
    dd = 1 - cum_wealth / running_max
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dd.index, y=dd.values, fill="tozeroy", name="Drawdown"))
    fig.update_layout(title=title, yaxis_tickformat=".0%", hovermode="x unified")
    return fig
