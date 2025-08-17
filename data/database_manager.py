# portfolio-risk-analyzer/data/database_manager.py
from __future__ import annotations

import os
import sqlite3
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple
from datetime import datetime

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DBConfig:
    path: str = os.getenv("PRA_DB_PATH", "portfolio.db")
    timeout: float = 30.0  # generous for bulk upserts


class DatabaseManager:
    """
    Thin wrapper around sqlite3 with:
    - Safe schema creation
    - Idempotent "upsert" helpers for prices/holdings/metrics
    - Convenience getters
    """

    def __init__(self, config: Optional[DBConfig] = None) -> None:
        self.config = config or DBConfig()
        os.makedirs(os.path.dirname(self.config.path) or ".", exist_ok=True)
        self._ensure_db()

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.config.path, timeout=self.config.timeout)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            LOGGER.exception("Database error; rolled back.")
            raise
        finally:
            conn.close()

    def _ensure_db(self) -> None:
        with self.connect() as conn:
            self._create_schema(conn)

    # ----------------------- Schema ------------------------
    @staticmethod
    def _create_schema(conn: sqlite3.Connection) -> None:
        # Symbol metadata
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS symbols (
              symbol TEXT PRIMARY KEY,
              long_name TEXT,
              sector TEXT,
              industry TEXT,
              last_updated TIMESTAMP
            );
            """
        )

        # Daily OHLCV price history
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS price_history (
              symbol TEXT NOT NULL,
              date TEXT NOT NULL,  -- ISO date string
              open REAL, high REAL, low REAL, close REAL,
              adj_close REAL, volume INTEGER,
              PRIMARY KEY (symbol, date),
              FOREIGN KEY (symbol) REFERENCES symbols(symbol) ON DELETE CASCADE
            );
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_price_symbol ON price_history(symbol);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_price_date ON price_history(date);")

        # Portfolios
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS portfolios (
              portfolio_id INTEGER PRIMARY KEY AUTOINCREMENT,
              name TEXT UNIQUE NOT NULL,
              created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
              updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )

        # Portfolio holdings (weights)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS portfolio_holdings (
              portfolio_id INTEGER NOT NULL,
              symbol TEXT NOT NULL,
              weight REAL NOT NULL CHECK(weight >= 0.0),
              PRIMARY KEY (portfolio_id, symbol),
              FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id) ON DELETE CASCADE,
              FOREIGN KEY (symbol) REFERENCES symbols(symbol) ON DELETE CASCADE
            );
            """
        )

        # Calculated metrics history
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS metrics_history (
              portfolio_id INTEGER NOT NULL,
              as_of TEXT NOT NULL,
              metric_name TEXT NOT NULL,
              metric_value REAL,
              lookback_days INTEGER,  -- e.g., 252 for 1Y trading days
              notes TEXT,
              PRIMARY KEY (portfolio_id, as_of, metric_name, COALESCE(lookback_days, -1)),
              FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id) ON DELETE CASCADE
            );
            """
        )

        # Simple settings store
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_settings (
              key TEXT PRIMARY KEY,
              value TEXT
            );
            """
        )

    # ------------------- Symbols & Prices -------------------
    def upsert_symbol(
        self, symbol: str, long_name: Optional[str], sector: Optional[str], industry: Optional[str]
    ) -> None:
        now = datetime.utcnow().isoformat()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO symbols(symbol, long_name, sector, industry, last_updated)
                VALUES(?, ?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    long_name=excluded.long_name,
                    sector=excluded.sector,
                    industry=excluded.industry,
                    last_updated=excluded.last_updated;
                """,
                (symbol.upper(), long_name, sector, industry, now),
            )

    def upsert_price_rows(self, rows: Iterable[Tuple[str, str, float, float, float, float, float, int]]) -> int:
        """
        rows: iterable of (symbol, date, open, high, low, close, adj_close, volume)
        Returns number of rows written.
        """
        with self.connect() as conn:
            cur = conn.executemany(
                """
                INSERT INTO price_history (symbol, date, open, high, low, close, adj_close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, date) DO UPDATE SET
                    open=excluded.open,
                    high=excluded.high,
                    low=excluded.low,
                    close=excluded.close,
                    adj_close=excluded.adj_close,
                    volume=excluded.volume;
                """,
                rows,
            )
            return cur.rowcount or 0

    def get_price_history(
        self, symbols: List[str], start: Optional[str] = None, end: Optional[str] = None
    ) -> List[Tuple[str, str, float, float, float, float, float, int]]:
        if not symbols:
            return []
        placeholders = ",".join(["?"] * len(symbols))
        query = f"""
            SELECT symbol, date, open, high, low, close, adj_close, volume
            FROM price_history
            WHERE symbol IN ({placeholders})
        """
        params: List[str] = [s.upper() for s in symbols]
        if start:
            query += " AND date >= ?"
            params.append(start)
        if end:
            query += " AND date <= ?"
            params.append(end)
        query += " ORDER BY date ASC;"
        with self.connect() as conn:
            return list(conn.execute(query, params))

    # ------------------- Portfolios -------------------
    def upsert_portfolio(self, name: str, holdings: Dict[str, float]) -> int:
        """
        Create/Update a portfolio and its holdings. Returns portfolio_id.
        """
        name = name.strip()
        if not name:
            raise ValueError("Portfolio name must be non-empty.")
        total_w = sum(max(0.0, float(w)) for w in holdings.values())
        if total_w <= 0:
            raise ValueError("At least one positive weight is required.")
        # Normalize
        norm = {sym.upper(): float(w) / total_w for sym, w in holdings.items() if w > 0}

        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO portfolios(name) VALUES(?)
                ON CONFLICT(name) DO UPDATE SET updated_at=CURRENT_TIMESTAMP;
                """,
                (name,),
            )
            # Fetch id
            pid = conn.execute("SELECT portfolio_id FROM portfolios WHERE name=?", (name,)).fetchone()[0]
            # Replace holdings atomically
            conn.execute("DELETE FROM portfolio_holdings WHERE portfolio_id=?", (pid,))
            conn.executemany(
                "INSERT INTO portfolio_holdings(portfolio_id, symbol, weight) VALUES(?, ?, ?)",
                [(pid, sym, w) for sym, w in norm.items()],
            )
            return pid

    def get_portfolio(self, name_or_id: str | int) -> Tuple[int, str, Dict[str, float]]:
        with self.connect() as conn:
            if isinstance(name_or_id, int) or str(name_or_id).isdigit():
                row = conn.execute(
                    "SELECT portfolio_id, name FROM portfolios WHERE portfolio_id=?",
                    (int(name_or_id),),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT portfolio_id, name FROM portfolios WHERE name=?",
                    (str(name_or_id),),
                ).fetchone()
            if not row:
                raise KeyError(f"Portfolio not found: {name_or_id}")
            pid, name = row
            holdings = conn.execute(
                "SELECT symbol, weight FROM portfolio_holdings WHERE portfolio_id=? ORDER BY symbol ASC",
                (pid,),
            ).fetchall()
        return pid, name, {s: float(w) for s, w in holdings}

    # ------------------- Metrics History -------------------
    def save_metrics(
        self,
        portfolio_id: int,
        as_of: str,
        metrics: Dict[str, float],
        lookback_days: Optional[int] = None,
        notes: Optional[str] = None,
    ) -> None:
        rows = [
            (portfolio_id, as_of, k, float(v), lookback_days, notes)
            for k, v in metrics.items()
            if v is not None
        ]
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO metrics_history(portfolio_id, as_of, metric_name, metric_value, lookback_days, notes)
                VALUES(?, ?, ?, ?, ?, ?)
                ON CONFLICT(portfolio_id, as_of, metric_name, COALESCE(lookback_days, -1))
                DO UPDATE SET metric_value=excluded.metric_value, notes=excluded.notes;
                """,
                rows,
            )

    def get_symbol_metadata(self, symbols: List[str]) -> Dict[str, Dict[str, Optional[str]]]:
        if not symbols:
            return {}
        placeholders = ",".join(["?"] * len(symbols))
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT symbol, long_name, sector, industry FROM symbols WHERE symbol IN ({placeholders})",
                [s.upper() for s in symbols],
            ).fetchall()
        return {s: {"long_name": n, "sector": sec, "industry": ind} for s, n, sec, ind in rows}
