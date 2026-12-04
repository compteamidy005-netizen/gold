"""Yahoo Finance chart API ingestor (no yfinance dependency, pure requests)."""

from __future__ import annotations

import logging
from typing import Iterable

import requests

from ..config import SystemConfig
from .store import Bar, MarketStore

logger = logging.getLogger(__name__)

# Canonical symbol mapping: internal_symbol -> yahoo_ticker
YAHOO_SYMBOLS: dict[str, str] = {
    "GC_F": "GC=F",          # COMEX Gold Futures (with real volume)
    "DXY": "DX-Y.NYB",       # US Dollar Index
    "US10Y": "^TNX",         # US 10-Year Treasury Yield (x10, e.g. 42.5 = 4.25%)
    "EURUSD": "EURUSD=X",    # EUR/USD spot proxy
    "USDJPY": "JPY=X",       # USD/JPY spot proxy
    "GBPUSD": "GBPUSD=X",    # GBP/USD spot proxy
    "EURGBP": "EURGBP=X",    # EUR/GBP cross proxy
    "EURJPY": "EURJPY=X",    # EUR/JPY cross proxy
    "GBPJPY": "GBPJPY=X",    # GBP/JPY cross proxy
    "AUDUSD": "AUDUSD=X",    # AUD/USD spot proxy
    "USDCAD": "USDCAD=X",    # USD/CAD spot proxy
    "USDCHF": "USDCHF=X",    # USD/CHF spot proxy
    "VIX": "^VIX",           # CBOE Volatility Index
    "SI_F": "SI=F",          # COMEX Silver Futures (Gold/Silver ratio)
    "TIP": "TIP",            # iShares TIPS Bond ETF
}

TIMEFRAME_TO_YAHOO: dict[str, tuple[str, str]] = {
    "5m": ("5m", "60d"),
    "15m": ("15m", "60d"),
    "1h": ("1h", "730d"),
    "1d": ("1d", "10y"),
}


def fetch_yahoo_bars(
    internal_symbol: str,
    timeframe: str,
    cfg: SystemConfig | None = None,
    range_override: str | None = None,
) -> list[Bar]:
    """Fetch historical/near-live OHLCV bars from Yahoo Finance v8 chart API."""
    cfg = cfg or SystemConfig()
    ticker = YAHOO_SYMBOLS.get(internal_symbol, internal_symbol)
    if timeframe not in TIMEFRAME_TO_YAHOO:
        raise ValueError(f"Unsupported Yahoo timeframe: {timeframe}")
    iv, default_rng = TIMEFRAME_TO_YAHOO[timeframe]
    rng = range_override or default_rng

    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {"range": rng, "interval": iv, "includePrePost": "false"}
    headers = {"User-Agent": cfg.yahoo_user_agent}

    resp = requests.get(url, params=params, headers=headers, timeout=cfg.request_timeout_sec)
    resp.raise_for_status()
    payload = resp.json()

    results = payload.get("chart", {}).get("result") or []
    if not results:
        return []
    res = results[0]
    timestamps = res.get("timestamp") or []
    quote = (res.get("indicators", {}).get("quote") or [{}])[0]
    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    volumes = quote.get("volume") or []

    bars: list[Bar] = []
    for i, ts in enumerate(timestamps):
        if i >= len(closes):
            break
        o = opens[i] if i < len(opens) else None
        h = highs[i] if i < len(highs) else None
        l = lows[i] if i < len(lows) else None
        c = closes[i]
        v = volumes[i] if i < len(volumes) else 0.0
        if None in (o, h, l, c):
            continue
        ts_int = int(ts)
        # Normalize 1h/15m/5m bar opens cleanly to interval boundary
        if timeframe == "5m":
            ts_int -= ts_int % 300
        elif timeframe == "15m":
            ts_int -= ts_int % 900
        elif timeframe == "1h":
            ts_int -= ts_int % 3600
        elif timeframe == "1d":
            ts_int -= ts_int % 86400

        bars.append(
            Bar(
                symbol=internal_symbol,
                timeframe=timeframe,
                ts_utc=ts_int,
                open=float(o),
                high=float(h),
                low=float(l),
                close=float(c),
                volume=float(v or 0.0),
                source="yahoo_chart_v8",
            )
        )
    return bars


def sync_yahoo_universe(
    store: MarketStore,
    cfg: SystemConfig | None = None,
    symbols: Iterable[str] | None = None,
    timeframes: Iterable[str] = ("15m", "1h", "1d"),
) -> dict[str, int]:
    """Sync Yahoo symbols & timeframes into MarketStore."""
    cfg = cfg or SystemConfig()
    target_syms = list(symbols or YAHOO_SYMBOLS.keys())
    counts: dict[str, int] = {}
    for sym in target_syms:
        for tf in timeframes:
            # Skip 5m/15m for purely daily/macro tickers if unnecessary, keep all for core price/FX
            if tf == "5m" and sym not in ("GC_F", "DXY", "EURUSD", "USDJPY", "GBPUSD", "EURGBP", "EURJPY", "GBPJPY", "AUDUSD", "USDCAD", "USDCHF"):
                continue
            try:
                bars = fetch_yahoo_bars(sym, tf, cfg=cfg)
                n = store.upsert_bars(bars)
                counts[f"{sym}:{tf}"] = n
            except Exception as exc:
                logger.warning("Yahoo sync failed for %s %s: %s", sym, tf, exc)
                counts[f"{sym}:{tf}"] = -1
    return counts
