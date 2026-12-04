"""Real-time Forex Spot XAU/USD ingestor (Swissquote public BBO feed, zero API key) + tick candle builder."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import requests

from ..config import SystemConfig, get_instrument_spec, price_decimals
from .store import Bar, MarketStore

SWISSQUOTE_BASE_URL = "https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/"
SWISSQUOTE_XAUUSD_URL = f"{SWISSQUOTE_BASE_URL}XAU/USD"
SWISSQUOTE_URLS: dict[str, str] = {
    "XAUUSD": f"{SWISSQUOTE_BASE_URL}XAU/USD",
    "EURUSD": f"{SWISSQUOTE_BASE_URL}EUR/USD",
    "USDJPY": f"{SWISSQUOTE_BASE_URL}USD/JPY",
    "GBPUSD": f"{SWISSQUOTE_BASE_URL}GBP/USD",
    "EURGBP": f"{SWISSQUOTE_BASE_URL}EUR/GBP",
    "EURJPY": f"{SWISSQUOTE_BASE_URL}EUR/JPY",
    "GBPJPY": f"{SWISSQUOTE_BASE_URL}GBP/JPY",
    "AUDUSD": f"{SWISSQUOTE_BASE_URL}AUD/USD",
    "USDCAD": f"{SWISSQUOTE_BASE_URL}USD/CAD",
    "USDCHF": f"{SWISSQUOTE_BASE_URL}USD/CHF",
}
FOREX_TFS: dict[str, int] = {"5m": 300, "15m": 900, "1h": 3600, "1d": 86400}


@dataclass(frozen=True)
class XauUsdProfile:
    """Single Swissquote spread profile quote."""

    server: str
    profile: str
    bid: float
    ask: float
    spread: float


@dataclass(frozen=True)
class XauUsdQuote:
    """Authentic Forex Spot XAU/USD live Bid/Ask snapshot."""

    bid: float
    ask: float
    mid: float
    spread: float
    ts_ms: int
    server: str
    profile: str
    age_sec: int
    is_market_open: bool
    profiles: tuple[XauUsdProfile, ...] = ()


def is_forex_weekend_closed(ts_sec: int | None = None) -> bool:
    """Forex Spot XAU/USD is closed Fri 22:00 UTC through Sun 23:00 UTC (winter EST schedule)."""
    dt = datetime.fromtimestamp(ts_sec if ts_sec is not None else datetime.now(timezone.utc).timestamp(), tz=timezone.utc)
    wd = dt.weekday()  # Mon=0 .. Fri=4, Sat=5, Sun=6
    if wd == 4 and dt.hour >= 22:
        return True
    if wd == 5:
        return True
    if wd == 6 and dt.hour < 23:
        return True
    return False


def next_forex_open_info(ts_sec: int | None = None) -> dict[str, Any]:
    """Return next Forex Spot opening timestamp and human countdown (Sunday 23:00 UTC / 02:00 Mada)."""
    now = int(ts_sec if ts_sec is not None else datetime.now(timezone.utc).timestamp())
    if not is_forex_weekend_closed(now):
        return {"closed": False, "open_ts_utc": now, "seconds_until": 0, "label": "OUVERT"}
    dt = datetime.fromtimestamp(now, tz=timezone.utc)
    days_ahead = (6 - dt.weekday()) % 7
    open_dt = (dt + timedelta(days=days_ahead)).replace(hour=23, minute=0, second=0, microsecond=0)
    if open_dt <= dt:
        open_dt += timedelta(days=7)
    sec_rem = max(0, int(open_dt.timestamp()) - now)
    hh, mm = sec_rem // 3600, (sec_rem % 3600) // 60
    return {
        "closed": True,
        "open_ts_utc": int(open_dt.timestamp()),
        "seconds_until": sec_rem,
        "label": f"Ouvre 23:00 UTC / 02h00 Mada (dans {hh}h{mm:02d}m)",
    }


def parse_swissquote_bbo(
    payload: list[dict[str, Any]],
    now_ms: int | None = None,
    decimals: int = 2,
) -> XauUsdQuote:
    """Parse Swissquote Spot BBO array cleanly without fabricating data."""
    if not isinstance(payload, list) or not payload:
        raise ValueError("Swissquote BBO payload vide")

    cur_ms = int(now_ms if now_ms is not None else datetime.now(timezone.utc).timestamp() * 1000)
    profiles: list[XauUsdProfile] = []
    best_ts = 0
    prof_dec = max(decimals, 3)

    for entry in payload:
        ts_val = int(entry.get("ts") or 0)
        if ts_val > best_ts:
            best_ts = ts_val
        topo = entry.get("topo") or {}
        server = str(topo.get("server") or topo.get("platform") or "Swissquote")
        for sp in entry.get("spreadProfilePrices") or []:
            bid = float(sp.get("bid") or 0.0)
            ask = float(sp.get("ask") or 0.0)
            if bid <= 0 or ask <= 0 or ask < bid:
                continue
            profiles.append(
                XauUsdProfile(
                    server=server,
                    profile=str(sp.get("spreadProfile") or "standard"),
                    bid=round(bid, prof_dec),
                    ask=round(ask, prof_dec),
                    spread=round(ask - bid, prof_dec),
                )
            )

    if not profiles:
        raise ValueError("Aucun cours Bid/Ask valide dans Swissquote BBO")

    # Prefer realistic retail 'standard' or 'prime' quote with tight positive spread
    preferred = [p for p in profiles if p.profile in ("prime", "standard", "premium")]
    chosen = min(preferred or profiles, key=lambda p: (0 if p.profile == "standard" else 1 if p.profile == "prime" else 2, p.spread))

    # Guard against corrupted future/bogus server clocks while preserving real tick recency
    age_sec = max(0, (cur_ms - best_ts) // 1000) if best_ts > 0 else 99999
    mkt_open = (not is_forex_weekend_closed(cur_ms // 1000)) and (age_sec <= 300)
    mid = round((chosen.bid + chosen.ask) / 2.0, decimals)
    return XauUsdQuote(
        bid=round(chosen.bid, decimals),
        ask=round(chosen.ask, decimals),
        mid=mid,
        spread=round(chosen.ask - chosen.bid, decimals),
        ts_ms=best_ts or cur_ms,
        server=chosen.server,
        profile=chosen.profile,
        age_sec=age_sec,
        is_market_open=mkt_open,
        profiles=tuple(profiles),
    )


def fetch_forex_bbo(symbol: str = "XAUUSD", cfg: SystemConfig | None = None, timeout: float = 6.0) -> XauUsdQuote:
    """Fetch live Spot Bid/Ask quote from Swissquote public BBO endpoint for XAUUSD, EURUSD, or USDJPY."""
    cfg = cfg or SystemConfig()
    sym_u = symbol.upper()
    spec = get_instrument_spec(sym_u)
    url = SWISSQUOTE_URLS.get(sym_u)
    if not url and spec.swissquote_pair:
        url = f"{SWISSQUOTE_BASE_URL}{spec.swissquote_pair}"
    if not url:
        raise ValueError(f"Unsupported Swissquote symbol: {symbol}")
    resp = requests.get(
        url,
        headers={"User-Agent": cfg.yahoo_user_agent},
        timeout=timeout,
    )
    resp.raise_for_status()
    return parse_swissquote_bbo(resp.json(), decimals=price_decimals(sym_u))


def fetch_xauusd_bbo(cfg: SystemConfig | None = None, timeout: float = 6.0) -> XauUsdQuote:
    """Fetch live Spot XAU/USD Bid/Ask quote from Swissquote public BBO endpoint."""
    return fetch_forex_bbo("XAUUSD", cfg=cfg, timeout=timeout)


class SpotCandleBuilder:
    """Builds authentic XAUUSD 5m/15m/1h/1d OHLC bars strictly from incoming live Spot ticks."""

    def __init__(self, symbol: str = "XAUUSD", seed_bars: dict[str, Bar] | None = None) -> None:
        self.symbol = symbol
        self.current: dict[str, Bar] = dict(seed_bars or {})

    def update(self, mid_price: float, ts_sec: int) -> tuple[dict[str, Bar], list[Bar]]:
        """Update in-progress candles with a live tick and return (active_bars, closed_bars)."""
        if mid_price <= 0 or ts_sec <= 0:
            return self.current, []

        closed: list[Bar] = []
        for tf, sec_len in FOREX_TFS.items():
            bucket = ts_sec - (ts_sec % sec_len)
            prev = self.current.get(tf)
            if prev is None:
                self.current[tf] = Bar(
                    symbol=self.symbol,
                    timeframe=tf,
                    ts_utc=bucket,
                    open=mid_price,
                    high=mid_price,
                    low=mid_price,
                    close=mid_price,
                    volume=1.0,
                    trade_count=1,
                    source="swissquote_spot",
                )
            elif bucket > prev.ts_utc:
                closed.append(prev)
                self.current[tf] = Bar(
                    symbol=self.symbol,
                    timeframe=tf,
                    ts_utc=bucket,
                    open=mid_price,
                    high=mid_price,
                    low=mid_price,
                    close=mid_price,
                    volume=1.0,
                    trade_count=1,
                    source="swissquote_spot",
                )
            elif bucket == prev.ts_utc:
                self.current[tf] = Bar(
                    symbol=self.symbol,
                    timeframe=tf,
                    ts_utc=bucket,
                    open=prev.open,
                    high=max(prev.high, mid_price),
                    low=min(prev.low, mid_price),
                    close=mid_price,
                    volume=float(prev.volume) + 1.0,
                    trade_count=int(prev.trade_count) + 1,
                    source="swissquote_spot",
                )
        return self.current, closed


def load_mtf_inputs_for_symbol(
    store: MarketStore,
    symbol: str,
    limit_intraday: int = 350,
    limit_daily: int = 150,
) -> dict[str, Any]:
    """Load symbol bars for MTF analysis, transparently using GC_F COMEX macro proxy for XAUUSD while Spot bars warm up."""
    b5 = store.load_bars(symbol, "5m", limit=limit_intraday)
    b15 = store.load_bars(symbol, "15m", limit=limit_intraday)
    b1h = store.load_bars(symbol, "1h", limit=250)
    b1d = store.load_bars(symbol, "1d", limit=limit_daily)

    spot_counts = {"5m": len(b5), "15m": len(b15), "1h": len(b1h), "1d": len(b1d)}
    spot_bars_by_tf = {"5m": b5, "15m": b15, "1h": b1h, "1d": b1d}

    if symbol != "XAUUSD":
        return {
            "mtf_bars": spot_bars_by_tf,
            "chart_bars": spot_bars_by_tf,
            "spot_counts": spot_counts,
            "mtf_proxy_used": False,
            "mtf_source": symbol,
            "gc_last_price": 0.0,
            "paxg_last_price": 0.0,
        }

    # For XAUUSD: chart NEVER mixes GC_F candles; MTF uses real XAUUSD Spot bars when >= 30, else explicit GC_F COMEX reference
    gc_5 = store.load_bars("GC_F", "5m", limit=limit_intraday)
    gc_15 = store.load_bars("GC_F", "15m", limit=limit_intraday)
    gc_1h = store.load_bars("GC_F", "1h", limit=250)
    gc_1d = store.load_bars("GC_F", "1d", limit=limit_daily)
    paxg_15 = store.load_bars("PAXGUSDT", "15m", limit=5)

    proxy_5 = len(b5) < 30 and len(gc_5) > 0
    proxy_15 = len(b15) < 30 and len(gc_15) > 0
    proxy_1h = len(b1h) < 30 and len(gc_1h) > 0
    proxy_1d = len(b1d) < 30 and len(gc_1d) > 0
    any_proxy = proxy_5 or proxy_15 or proxy_1h or proxy_1d

    return {
        "mtf_bars": {
            "5m": gc_5 if proxy_5 else b5,
            "15m": gc_15 if proxy_15 else b15,
            "1h": gc_1h if proxy_1h else b1h,
            "1d": gc_1d if proxy_1d else b1d,
        },
        "chart_bars": spot_bars_by_tf,
        "spot_counts": spot_counts,
        "mtf_proxy_used": any_proxy,
        "mtf_source": "GC_F_COMEX_PROXY" if any_proxy else "XAUUSD_SPOT",
        "gc_last_price": float(gc_15[-1].close) if gc_15 else (float(gc_1h[-1].close) if gc_1h else 0.0),
        "paxg_last_price": float(paxg_15[-1].close) if paxg_15 else 0.0,
    }
