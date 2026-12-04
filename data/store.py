"""SQLite WAL persistence layer for real market bars, L2 snapshots, macro series, and news."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence


@dataclass(frozen=True)
class Bar:
    symbol: str
    timeframe: str
    ts_utc: int          # Bar open timestamp in UTC epoch seconds
    open: float
    high: float
    low: float
    close: float
    volume: float
    taker_buy_volume: float = 0.0
    trade_count: int = 0
    source: str = ""


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS bars (
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    ts_utc INTEGER NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL,
    taker_buy_volume REAL NOT NULL DEFAULT 0.0,
    trade_count INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (symbol, timeframe, ts_utc)
);
CREATE INDEX IF NOT EXISTS idx_bars_lookup ON bars(symbol, timeframe, ts_utc);

CREATE TABLE IF NOT EXISTS macro_series (
    series_id TEXT NOT NULL,
    date_utc TEXT NOT NULL,
    value REAL NOT NULL,
    source TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (series_id, date_utc)
);

CREATE TABLE IF NOT EXISTS economic_calendar (
    event_id TEXT PRIMARY KEY,
    ts_utc INTEGER NOT NULL,
    country TEXT NOT NULL,
    impact TEXT NOT NULL,
    title TEXT NOT NULL,
    actual TEXT NOT NULL DEFAULT '',
    forecast TEXT NOT NULL DEFAULT '',
    previous TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_cal_ts ON economic_calendar(ts_utc);

CREATE TABLE IF NOT EXISTS news_items (
    item_id TEXT PRIMARY KEY,
    ts_utc INTEGER NOT NULL,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    link TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_news_ts ON news_items(ts_utc);

CREATE TABLE IF NOT EXISTS depth_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    ts_utc INTEGER NOT NULL,
    best_bid REAL NOT NULL,
    best_ask REAL NOT NULL,
    spread REAL NOT NULL,
    bid_depth_10 REAL NOT NULL,
    ask_depth_10 REAL NOT NULL,
    imbalance REAL NOT NULL,
    raw_json TEXT NOT NULL
);
"""


class MarketStore:
    """Thread/process-safe SQLite store for raw historical and live market data."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            cal_cols = {r["name"] for r in conn.execute("PRAGMA table_info(economic_calendar)").fetchall()}
            if "actual" not in cal_cols:
                conn.execute("ALTER TABLE economic_calendar ADD COLUMN actual TEXT NOT NULL DEFAULT ''")

    def upsert_bars(self, bars: Iterable[Bar]) -> int:
        rows = [
            (
                b.symbol, b.timeframe, int(b.ts_utc),
                float(b.open), float(b.high), float(b.low), float(b.close),
                float(b.volume), float(b.taker_buy_volume), int(b.trade_count), b.source,
            )
            for b in bars
        ]
        if not rows:
            return 0
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO bars (
                    symbol, timeframe, ts_utc, open, high, low, close,
                    volume, taker_buy_volume, trade_count, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, timeframe, ts_utc) DO UPDATE SET
                    open=excluded.open,
                    high=excluded.high,
                    low=excluded.low,
                    close=excluded.close,
                    volume=excluded.volume,
                    taker_buy_volume=excluded.taker_buy_volume,
                    trade_count=excluded.trade_count,
                    source=excluded.source
                """,
                rows,
            )
        return len(rows)

    def load_bars(
        self,
        symbol: str,
        timeframe: str,
        start_ts: int | None = None,
        end_ts: int | None = None,
        limit: int | None = None,
    ) -> list[Bar]:
        clauses = ["symbol = ?", "timeframe = ?"]
        params: list[object] = [symbol, timeframe]
        if start_ts is not None:
            clauses.append("ts_utc >= ?")
            params.append(int(start_ts))
        if end_ts is not None:
            clauses.append("ts_utc <= ?")
            params.append(int(end_ts))
        where = " AND ".join(clauses)
        if limit is not None:
            sql = (
                f"SELECT * FROM (SELECT * FROM bars WHERE {where} "
                "ORDER BY ts_utc DESC LIMIT ?) ORDER BY ts_utc ASC"
            )
            params.append(int(limit))
        else:
            sql = f"SELECT * FROM bars WHERE {where} ORDER BY ts_utc ASC"

        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            Bar(
                symbol=r["symbol"],
                timeframe=r["timeframe"],
                ts_utc=int(r["ts_utc"]),
                open=float(r["open"]),
                high=float(r["high"]),
                low=float(r["low"]),
                close=float(r["close"]),
                volume=float(r["volume"]),
                taker_buy_volume=float(r["taker_buy_volume"]),
                trade_count=int(r["trade_count"]),
                source=r["source"],
            )
            for r in rows
        ]

    def get_latest_bar_ts(self, symbol: str, timeframe: str) -> int | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT MAX(ts_utc) AS max_ts FROM bars WHERE symbol = ? AND timeframe = ?",
                (symbol, timeframe),
            ).fetchone()
        return int(row["max_ts"]) if row and row["max_ts"] is not None else None

    def upsert_macro_series(self, series_id: str, points: Sequence[tuple[str, float]], source: str) -> int:
        if not points:
            return 0
        rows = [(series_id, d, float(v), source) for d, v in points]
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO macro_series (series_id, date_utc, value, source)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(series_id, date_utc) DO UPDATE SET
                    value=excluded.value,
                    source=excluded.source
                """,
                rows,
            )
        return len(rows)

    def load_macro_series(self, series_id: str, end_date_utc: str | None = None, limit: int | None = None) -> list[tuple[str, float]]:
        clauses = ["series_id = ?"]
        params: list[object] = [series_id]
        if end_date_utc is not None:
            clauses.append("date_utc <= ?")
            params.append(end_date_utc)
        where = " AND ".join(clauses)
        if limit is not None:
            sql = (
                f"SELECT date_utc, value FROM (SELECT date_utc, value FROM macro_series "
                f"WHERE {where} ORDER BY date_utc DESC LIMIT ?) ORDER BY date_utc ASC"
            )
            params.append(int(limit))
        else:
            sql = f"SELECT date_utc, value FROM macro_series WHERE {where} ORDER BY date_utc ASC"
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [(str(r["date_utc"]), float(r["value"])) for r in rows]

    def upsert_calendar_events(self, events: Sequence[dict]) -> int:
        if not events:
            return 0
        rows = [
            (
                ev["event_id"],
                int(ev["ts_utc"]),
                ev["country"],
                ev["impact"],
                ev["title"],
                ev.get("actual", ""),
                ev.get("forecast", ""),
                ev.get("previous", ""),
                ev.get("source", ""),
            )
            for ev in events
        ]
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO economic_calendar (
                    event_id, ts_utc, country, impact, title, actual, forecast, previous, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    ts_utc=excluded.ts_utc,
                    impact=excluded.impact,
                    actual=excluded.actual,
                    forecast=excluded.forecast,
                    previous=excluded.previous
                """,
                rows,
            )
        return len(rows)

    def load_calendar_window(self, start_ts: int, end_ts: int, countries: Sequence[str] = ("USD", "All")) -> list[dict]:
        placeholders = ",".join("?" for _ in countries)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM economic_calendar
                WHERE ts_utc BETWEEN ? AND ? AND country IN ({placeholders})
                ORDER BY ts_utc ASC
                """,
                [int(start_ts), int(end_ts), *countries],
            ).fetchall()
        return [dict(r) for r in rows]

    def upsert_news_items(self, items: Sequence[dict]) -> int:
        if not items:
            return 0
        rows = [
            (it["item_id"], int(it["ts_utc"]), it["source"], it["title"], it.get("summary", ""), it.get("link", ""))
            for it in items
        ]
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO news_items (item_id, ts_utc, source, title, summary, link)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(item_id) DO NOTHING
                """,
                rows,
            )
        return len(rows)

    def load_recent_news(self, end_ts: int, lookback_sec: int = 86400, limit: int = 20) -> list[dict]:
        start_ts = int(end_ts) - int(lookback_sec)
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM news_items
                WHERE ts_utc BETWEEN ? AND ?
                ORDER BY ts_utc DESC
                LIMIT ?
                """,
                (start_ts, int(end_ts), int(limit)),
            ).fetchall()
        return [dict(r) for r in rows]

    def save_depth_snapshot(self, symbol: str, ts_utc: int, bids: list[list[float]], asks: list[list[float]]) -> None:
        if not bids or not asks:
            return
        best_bid = float(bids[0][0])
        best_ask = float(asks[0][0])
        spread = max(0.0, best_ask - best_bid)
        bid_depth = sum(float(b[1]) for b in bids[:10])
        ask_depth = sum(float(a[1]) for a in asks[:10])
        denom = bid_depth + ask_depth
        imbalance = (bid_depth - ask_depth) / denom if denom > 0 else 0.0
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO depth_snapshots (
                    symbol, ts_utc, best_bid, best_ask, spread, bid_depth_10, ask_depth_10, imbalance, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (symbol, int(ts_utc), best_bid, best_ask, spread, bid_depth, ask_depth, imbalance, json.dumps({"bids": bids[:10], "asks": asks[:10]})),
            )

    def summary_stats(self) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT symbol, timeframe, COUNT(*) AS cnt, MIN(ts_utc) AS min_ts, MAX(ts_utc) AS max_ts
                FROM bars GROUP BY symbol, timeframe ORDER BY symbol, timeframe
                """
            ).fetchall()
        return [dict(r) for r in rows]
