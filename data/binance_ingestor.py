"""Binance Spot PAXGUSDT ingestor (24/7 Spot Gold proxy with taker-buy volume + L2 depth)."""

from __future__ import annotations

import logging
import time
from typing import Iterable

import requests

from ..config import SystemConfig
from .store import Bar, MarketStore

logger = logging.getLogger(__name__)

BINANCE_BASE = "https://api.binance.com"

TF_SECONDS: dict[str, int] = {
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}


def fetch_binance_klines(
    symbol: str = "PAXGUSDT",
    timeframe: str = "15m",
    start_ts_utc: int | None = None,
    end_ts_utc: int | None = None,
    max_bars: int = 10000,
    cfg: SystemConfig | None = None,
) -> list[Bar]:
    """Paginate historical klines from Binance public API (no API key needed)."""
    cfg = cfg or SystemConfig()
    if timeframe not in TF_SECONDS:
        raise ValueError(f"Unsupported Binance timeframe: {timeframe}")

    step_ms = TF_SECONDS[timeframe] * 1000
    now_ms = int(time.time() * 1000)
    end_ms = int(end_ts_utc * 1000) if end_ts_utc else now_ms
    cursor_ms = int(start_ts_utc * 1000) if start_ts_utc else (end_ms - max_bars * step_ms)

    collected: list[Bar] = []
    while cursor_ms < end_ms and len(collected) < max_bars:
        limit = min(1000, max_bars - len(collected))
        params = {
            "symbol": symbol,
            "interval": timeframe,
            "startTime": cursor_ms,
            "endTime": end_ms,
            "limit": limit,
        }
        resp = requests.get(f"{BINANCE_BASE}/api/v3/klines", params=params, timeout=cfg.request_timeout_sec)
        resp.raise_for_status()
        rows = resp.json()
        if not rows:
            break
        for k in rows:
            open_ms = int(k[0])
            close_ms = int(k[6])
            # Skip unclosed live bar in historical sync? Keep exact open_ts; causal filter handles completeness
            collected.append(
                Bar(
                    symbol=symbol,
                    timeframe=timeframe,
                    ts_utc=open_ms // 1000,
                    open=float(k[1]),
                    high=float(k[2]),
                    low=float(k[3]),
                    close=float(k[4]),
                    volume=float(k[5]),
                    taker_buy_volume=float(k[9]),
                    trade_count=int(k[8]),
                    source="binance_spot",
                )
            )
            _ = close_ms
        last_open_ms = int(rows[-1][0])
        if last_open_ms <= cursor_ms:
            break
        cursor_ms = last_open_ms + step_ms
        if len(rows) < limit:
            break
        time.sleep(0.08)

    return collected


def fetch_and_store_depth(
    store: MarketStore,
    symbol: str = "PAXGUSDT",
    limit: int = 20,
    cfg: SystemConfig | None = None,
) -> dict:
    """Capture live L2 orderbook snapshot for spread and imbalance measurement."""
    cfg = cfg or SystemConfig()
    resp = requests.get(
        f"{BINANCE_BASE}/api/v3/depth",
        params={"symbol": symbol, "limit": limit},
        timeout=cfg.request_timeout_sec,
    )
    resp.raise_for_status()
    data = resp.json()
    bids = [[float(p), float(q)] for p, q in data.get("bids", [])]
    asks = [[float(p), float(q)] for p, q in data.get("asks", [])]
    ts = int(time.time())
    store.save_depth_snapshot(symbol, ts, bids, asks)
    best_bid = bids[0][0] if bids else 0.0
    best_ask = asks[0][0] if asks else 0.0
    return {
        "symbol": symbol,
        "ts_utc": ts,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "spread": max(0.0, best_ask - best_bid),
    }


def sync_binance_gold(
    store: MarketStore,
    cfg: SystemConfig | None = None,
    days_back_15m: int = 180,
    days_back_1h: int = 730,
    timeframes: Iterable[str] = ("15m", "1h", "4h", "1d"),
) -> dict[str, int]:
    """Incremental sync for PAXGUSDT across multiple timeframes + live L2 snapshot."""
    cfg = cfg or SystemConfig()
    now_ts = int(time.time())
    counts: dict[str, int] = {}
    default_days = {"5m": 45, "15m": days_back_15m, "1h": days_back_1h, "4h": 1095, "1d": 1825}

    for tf in timeframes:
        latest = store.get_latest_bar_ts("PAXGUSDT", tf)
        step = TF_SECONDS[tf]
        if latest is not None:
            start_ts = latest - step * 2  # overlap 2 bars to update latest close cleanly
        else:
            start_ts = now_ts - default_days.get(tf, 180) * 86400
        max_bars = max(1000, int((now_ts - start_ts) / step) + 10)
        try:
            bars = fetch_binance_klines("PAXGUSDT", tf, start_ts_utc=start_ts, max_bars=max_bars, cfg=cfg)
            counts[f"PAXGUSDT:{tf}"] = store.upsert_bars(bars)
        except Exception as exc:
            logger.warning("Binance sync failed for PAXGUSDT %s: %s", tf, exc)
            counts[f"PAXGUSDT:{tf}"] = -1

    try:
        fetch_and_store_depth(store, "PAXGUSDT", cfg=cfg)
        counts["PAXGUSDT:depth"] = 1
    except Exception as exc:
        logger.warning("Binance depth failed: %s", exc)
        counts["PAXGUSDT:depth"] = -1

    return counts
