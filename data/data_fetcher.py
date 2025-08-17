# portfolio-risk-analyzer/data/data_fetcher.py
from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Optional, Tuple
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

from .database_manager import DatabaseManager

LOGGER = logging.getLogger(__name__)


def _normalize_download(df: pd.DataFrame) -> pd.DataFrame:
    """
    yfinance.download returns either:
      - MultiIndex columns for multiple tickers
      - Single-level for one ticker
    Normalize to columns: ['Symbol','Date','Open','High','Low','Close','Adj Close','Volume']
    """
    if df.empty:
        return pd.DataFrame(columns=["Symbol", "Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"])
    if isinstance(df.columns, pd.MultiIndex):
        frames = []
        for sym in df.columns.levels[1] if df.columns.names[0] == 'Attributes' else df.columns.levels[0]:
            # robust selection regardless of names
            try:
                sub = df.xs(sym, axis=1, level=-1)
            except Exception:
                # alternate form
                sub = df[sym]
            sub = sub.reset_index().rename(
                columns={
                    "Open": "Open",
                    "High": "High",
                    "Low": "Low",
                    "Close": "Close",
                    "Adj Close": "Adj Close",
                    "Volume": "Volume",
                }
            )
            sub["Symbol"] = sym
            frames.append(sub)
        out = pd.concat(frames, ignore_index=True)
    else:
        out = df.reset_index()
        out["Symbol"] = getattr(df, "ticker", None) or "UNKNOWN"
        out.rename(
            columns={"Adj Close": "Adj Close"},
            inplace=True,
        )

    # Enforce columns
    needed = ["Symbol", "Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    out = out[needed]
    out["Date"] = pd.to_datetime(out["Date"]).dt.date.astype(str)
    return out.sort_values(["Symbol", "Date"]).reset_index(drop=True)


def fetch_and_store_prices(
    db: DatabaseManager,
    symbols: Iterable[str],
    start: Optional[str] = None,
    end: Optional[str] = None,
    auto_metadata: bool = True,
) -> int:
    """
    Download daily OHLCV with yfinance and persist in SQLite (idempotent upsert).
    Returns number of rows written.
    """
    symbols = [s.strip().upper() for s in symbols if s.strip()]
    if not symbols:
        return 0

    if not start and not end:
        # default: last 5 years to ensure enough history for analytics
        start = (datetime.utcnow().date() - timedelta(days=365 * 5)).isoformat()

    LOGGER.info("Downloading price history for %s (%s -> %s)", symbols, start, end)
    df = yf.download(
        tickers=" ".join(symbols),
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    norm = _normalize_download(df)

    rows: List[Tuple[str, str, float, float, float, float, float, int]] = []
    for _, r in norm.iterrows():
        rows.append(
            (
                r["Symbol"],
                r["Date"],
                float(r["Open"]) if pd.notna(r["Open"]) else None,
                float(r["High"]) if pd.notna(r["High"]) else None,
                float(r["Low"]) if pd.notna(r["Low"]) else None,
                float(r["Close"]) if pd.notna(r["Close"]) else None,
                float(r["Adj Close"]) if pd.notna(r["Adj Close"]) else None,
                int(r["Volume"]) if pd.notna(r["Volume"]) else None,
            )
        )

    written = db.upsert_price_rows(rows)

    if auto_metadata:
        _fetch_and_store_symbol_meta(db, symbols)

    LOGGER.info("Wrote %s price rows.", written)
    return written


def _fetch_and_store_symbol_meta(db: DatabaseManager, symbols: Iterable[str]) -> None:
    for sym in symbols:
        try:
            t = yf.Ticker(sym)
            info: Dict = {}
            # yfinance 0.2.x: get_info can be slow; guard with try
            try:
                info = t.get_info() or {}
            except Exception:
                info = {}
            long_name = info.get("longName") or info.get("shortName")
            sector = info.get("sector")
            industry = info.get("industry")
            db.upsert_symbol(sym, long_name, sector, industry)
        except Exception:
            LOGGER.exception("Failed fetching metadata for %s", sym)
