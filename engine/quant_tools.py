"""Deterministic quantitative tools invoked by the AI Trader Agent (zero LLM arithmetic)."""

from __future__ import annotations

from bisect import bisect_right
from datetime import datetime, timezone
from typing import Sequence

import numpy as np

from ..config import SystemConfig, TradingSession, get_instrument_spec, price_decimals
from ..data.store import Bar, MarketStore
from .mtf import CausalMTFBuilder, MultiTimeframeSnapshot
from .regime import detect_market_regime


def compute_atr(bars: Sequence[Bar], period: int = 14) -> float:
    """Wilder's RMA Average True Range in price dollars (recursive alpha=1/period)."""
    if len(bars) < 2:
        return abs(bars[-1].high - bars[-1].low) if bars else 0.0
    trs: list[float] = []
    for i in range(1, len(bars)):
        hi, lo, prev_c = bars[i].high, bars[i].low, bars[i - 1].close
        trs.append(max(hi - lo, abs(hi - prev_c), abs(lo - prev_c)))
    if len(trs) <= period:
        return float(np.mean(trs)) if trs else 0.0
    atr = float(np.mean(trs[:period]))
    alpha = 1.0 / float(period)
    for val in trs[period:]:
        atr = (1.0 - alpha) * atr + alpha * float(val)
    return atr


def _ema(values: Sequence[float], period: int) -> float:
    if not values:
        return 0.0
    alpha = 2.0 / (period + 1.0)
    val = float(values[0])
    for x in values[1:]:
        val = alpha * float(x) + (1.0 - alpha) * val
    return val


def compute_rsi(closes: Sequence[float], period: int = 14) -> float:
    """Wilder's RSI(14) over closed bars."""
    if len(closes) < period + 1:
        return 50.0
    deltas = np.diff(np.asarray(closes[-(period * 3 + 1) :], dtype=float))
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_g = float(np.mean(gains[:period]))
    avg_l = float(np.mean(losses[:period]))
    alpha = 1.0 / float(period)
    for g, l in zip(gains[period:], losses[period:]):
        avg_g = (1.0 - alpha) * avg_g + alpha * float(g)
        avg_l = (1.0 - alpha) * avg_l + alpha * float(l)
    if avg_l <= 1e-12:
        return 100.0 if avg_g > 0 else 50.0
    rs = avg_g / avg_l
    return 100.0 - (100.0 / (1.0 + rs))


def classify_session_gmt(ts_utc: int, cfg: SystemConfig | None = None) -> str:
    cfg = cfg or SystemConfig()
    hour = datetime.fromtimestamp(ts_utc, tz=timezone.utc).hour
    s = cfg.sessions
    if s.asia_start_hour <= hour < s.asia_end_hour:
        return TradingSession.ASIA.value
    if s.london_open_start <= hour < s.london_open_end:
        return TradingSession.LONDON_OPEN.value
    if s.london_open_end <= hour < s.nylon_start_hour:
        return TradingSession.LONDON_MID.value
    if s.nylon_start_hour <= hour < s.nylon_end_hour:
        return TradingSession.NYLON_KILLZONE.value
    if s.nylon_end_hour <= hour < 21:
        return TradingSession.NY_PM.value
    return TradingSession.ROLLOVER.value


def _tf_trend(bars: Sequence[Bar], decimals: int = 2) -> dict:
    if len(bars) < 10:
        return {
            "bias": "NEUTRAL",
            "close": round(bars[-1].close, decimals) if bars else 0.0,
            "atr": round(compute_atr(bars), decimals),
        }
    closes = [b.close for b in bars]
    ema20 = _ema(closes[-60:], 20)
    ema50 = _ema(closes[-100:], 50)
    last_close = closes[-1]
    atr = compute_atr(bars, 14)

    # Swing highs/lows over lookback blocks
    half = min(20, len(bars) // 2)
    recent_hi = max(b.high for b in bars[-half:])
    prior_hi = max(b.high for b in bars[-2 * half : -half])
    recent_lo = min(b.low for b in bars[-half:])
    prior_lo = min(b.low for b in bars[-2 * half : -half])

    score = 0
    if last_close > ema20 > ema50:
        score += 2
    elif last_close < ema20 < ema50:
        score -= 2
    elif last_close > ema20:
        score += 1
    elif last_close < ema20:
        score -= 1

    if recent_hi > prior_hi and recent_lo > prior_lo:
        score += 1
    elif recent_hi < prior_hi and recent_lo < prior_lo:
        score -= 1

    bias = "BULLISH" if score >= 2 else ("BEARISH" if score <= -2 else "NEUTRAL")
    return {
        "bias": bias,
        "score": score,
        "close": round(last_close, decimals),
        "ema20": round(ema20, decimals),
        "ema50": round(ema50, decimals),
        "atr": round(atr, decimals),
        "swing_high": round(recent_hi, decimals),
        "swing_low": round(recent_lo, decimals),
    }


def analyze_liquidity_and_sessions(snap: MultiTimeframeSnapshot, cfg: SystemConfig | None = None) -> dict:
    """Compute exact PDH/PDL, PWH/PWL, Asian Range, and Daily ATR budget consumed."""
    cfg = cfg or SystemConfig()
    dec = price_decimals(snap.symbol)
    as_of_ts = snap.as_of_ts
    day_start = as_of_ts - (as_of_ts % 86400)
    asia_end = day_start + cfg.sessions.asia_end_hour * 3600

    # Asian range strictly from closed 15m (or 1h) bars in [day_start, min(asia_end, as_of_ts))
    base_bars = snap.bars_15m if snap.bars_15m else snap.bars_1h
    asia_bars = [b for b in base_bars if day_start <= b.ts_utc < asia_end]
    asia_high = max((b.high for b in asia_bars), default=None)
    asia_low = min((b.low for b in asia_bars), default=None)

    pdh = snap.bars_1d[-1].high if snap.bars_1d else None
    pdl = snap.bars_1d[-1].low if snap.bars_1d else None
    pwh = snap.bars_1w[-1].high if snap.bars_1w else None
    pwl = snap.bars_1w[-1].low if snap.bars_1w else None

    atr_1d = compute_atr(snap.bars_1d, 14)
    today_high = snap.forming_1d.high if snap.forming_1d else (snap.bars_15m[-1].high if snap.bars_15m else None)
    today_low = snap.forming_1d.low if snap.forming_1d else (snap.bars_15m[-1].low if snap.bars_15m else None)
    today_range = (today_high - today_low) if (today_high is not None and today_low is not None) else 0.0
    atr_budget_used_pct = (today_range / atr_1d * 100.0) if atr_1d > 0 else 0.0

    current_price = (
        snap.bars_15m[-1].close
        if snap.bars_15m
        else (snap.bars_1h[-1].close if snap.bars_1h else 0.0)
    )

    # Equal Highs / Equal Lows within 0.12% tolerance on 1H bars
    eqh: list[float] = []
    eql: list[float] = []
    h_bars = snap.bars_1h[-48:]
    if len(h_bars) >= 6:
        tol = current_price * 0.0012
        for i in range(2, len(h_bars) - 2):
            if h_bars[i].high >= max(h_bars[i - 1].high, h_bars[i + 1].high):
                for j in range(i + 2, len(h_bars) - 1):
                    if abs(h_bars[i].high - h_bars[j].high) <= tol and h_bars[j].high > current_price:
                        eqh.append(round((h_bars[i].high + h_bars[j].high) / 2.0, dec))
                        break
            if h_bars[i].low <= min(h_bars[i - 1].low, h_bars[i + 1].low):
                for j in range(i + 2, len(h_bars) - 1):
                    if abs(h_bars[i].low - h_bars[j].low) <= tol and h_bars[j].low < current_price:
                        eql.append(round((h_bars[i].low + h_bars[j].low) / 2.0, dec))
                        break

    return {
        "session": classify_session_gmt(as_of_ts, cfg),
        "current_price": round(current_price, dec),
        "asia_high": round(asia_high, dec) if asia_high is not None else None,
        "asia_low": round(asia_low, dec) if asia_low is not None else None,
        "asia_complete": as_of_ts >= asia_end and len(asia_bars) > 0,
        "pdh": round(pdh, dec) if pdh is not None else None,
        "pdl": round(pdl, dec) if pdl is not None else None,
        "pwh": round(pwh, dec) if pwh is not None else None,
        "pwl": round(pwl, dec) if pwl is not None else None,
        "eqh_above": sorted(set(eqh))[:3],
        "eql_below": sorted(set(eql), reverse=True)[:3],
        "atr_1d": round(atr_1d, dec),
        "today_range": round(today_range, dec),
        "atr_budget_used_pct": round(atr_budget_used_pct, 1),
    }


def detect_sweep_and_mss(snap: MultiTimeframeSnapshot, liquidity: dict) -> dict:
    """Detect institutional liquidity sweeps followed by impulsive Market Structure Shift (MSS)."""
    dec = price_decimals(snap.symbol)
    bars = snap.bars_15m if len(snap.bars_15m) >= 20 else snap.bars_1h
    if len(bars) < 20:
        return {"signal": "NONE", "reason": "insufficient_bars"}

    atr = compute_atr(bars, 14)
    if atr <= 0:
        return {"signal": "NONE", "reason": "zero_atr"}

    recent = bars[-8:]
    last = recent[-1]
    body = abs(last.close - last.open)
    displacement_ratio = body / atr
    vol_mean = float(np.mean([b.volume for b in bars[-25:-1]])) if len(bars) >= 25 else 0.0
    vol_ratio = (last.volume / vol_mean) if vol_mean > 0 else 1.0

    # Orderflow delta ratio when real taker_buy_volume exists (e.g., PAXGUSDT)
    delta_ratio = 0.0
    if last.volume > 0 and last.taker_buy_volume > 0:
        delta_ratio = (2.0 * last.taker_buy_volume - last.volume) / last.volume

    high_pools = [
        (name, val)
        for name, val in [("PDH", liquidity.get("pdh")), ("ASIA_HIGH", liquidity.get("asia_high")), ("PWH", liquidity.get("pwh"))]
        if val is not None
    ]
    low_pools = [
        (name, val)
        for name, val in [("PDL", liquidity.get("pdl")), ("ASIA_LOW", liquidity.get("asia_low")), ("PWL", liquidity.get("pwl"))]
        if val is not None
    ]

    prior_swing_low = min(b.low for b in bars[-10:-2])
    prior_swing_high = max(b.high for b in bars[-10:-2])

    # Bearish Sweep + MSS: swept above high pool in recent 5 bars, latest candle closes back below pool & prior swing low
    for pname, pval in high_pools:
        swept = any(b.high > pval for b in recent[-5:])
        if swept and last.close < pval and last.close < prior_swing_low and last.close < last.open and displacement_ratio >= 0.65:
            return {
                "signal": "BEARISH_SWEEP_MSS",
                "swept_pool": pname,
                "pool_level": pval,
                "sweep_extreme": round(max(b.high for b in recent[-5:]), dec),
                "displacement_atr": round(displacement_ratio, 2),
                "volume_ratio": round(vol_ratio, 2),
                "delta_ratio": round(delta_ratio, 3),
                "atr_15m": round(atr, dec),
            }

    # Bullish Sweep + MSS: swept below low pool in recent 5 bars, latest candle closes back above pool & prior swing high
    for pname, pval in low_pools:
        swept = any(b.low < pval for b in recent[-5:])
        if swept and last.close > pval and last.close > prior_swing_high and last.close > last.open and displacement_ratio >= 0.65:
            return {
                "signal": "BULLISH_SWEEP_MSS",
                "swept_pool": pname,
                "pool_level": pval,
                "sweep_extreme": round(min(b.low for b in recent[-5:]), dec),
                "displacement_atr": round(displacement_ratio, 2),
                "volume_ratio": round(vol_ratio, 2),
                "delta_ratio": round(delta_ratio, 3),
                "atr_15m": round(atr, dec),
            }

    # Delayed 2h Sweep+MSS (swept pool 2..8 bars on 15m or 2..3 bars on 1h, MSS close confirms on last bar)
    is_15m = len(snap.bars_15m) >= 20
    look_win = 8 if is_15m else 3
    delayed_info: dict = {"delayed_signal": "NONE"}
    if len(bars) >= look_win + 12:
        win = bars[-look_win - 1 : -1]
        d_prior_hi = max(b.high for b in bars[-look_win - 10 : -look_win - 1])
        d_prior_lo = min(b.low for b in bars[-look_win - 10 : -look_win - 1])
        prev_bar = bars[-2]
        if displacement_ratio >= 0.55:
            for pname, pval in high_pools:
                if any(b.high > pval for b in win) and prev_bar.close >= d_prior_lo and last.close < d_prior_lo and last.close < pval and last.close < last.open:
                    delayed_info = {
                        "delayed_signal": "BEARISH_DELAYED_SWEEP",
                        "delayed_pool": pname,
                        "delayed_extreme": round(max(b.high for b in bars[-look_win - 1 :]), dec),
                    }
                    break
            if delayed_info["delayed_signal"] == "NONE":
                for pname, pval in low_pools:
                    if any(b.low < pval for b in win) and prev_bar.close <= d_prior_hi and last.close > d_prior_hi and last.close > pval and last.close > last.open:
                        delayed_info = {
                            "delayed_signal": "BULLISH_DELAYED_SWEEP",
                            "delayed_pool": pname,
                            "delayed_extreme": round(min(b.low for b in bars[-look_win - 1 :]), dec),
                        }
                        break

    return {
        "signal": "NONE",
        "displacement_atr": round(displacement_ratio, 2),
        "volume_ratio": round(vol_ratio, 2),
        "delta_ratio": round(delta_ratio, 3),
        "atr_15m": round(atr, dec),
        **delayed_info,
    }


def detect_asia_breakout(snap: MultiTimeframeSnapshot, liquidity: dict) -> dict:
    """Detect high-volume London/NY breakout of the completed Asia accumulation range."""
    dec = price_decimals(snap.symbol)
    bars = snap.bars_15m if len(snap.bars_15m) >= 25 else snap.bars_1h
    if len(bars) < 25 or not liquidity.get("asia_complete"):
        return {"signal": "NONE"}
    ah = liquidity.get("asia_high")
    al = liquidity.get("asia_low")
    if ah is None or al is None:
        return {"signal": "NONE"}

    atr = compute_atr(bars, 14)
    if atr <= 0:
        return {"signal": "NONE"}

    prev = bars[-2]
    last = bars[-1]
    disp = abs(last.close - last.open) / atr
    vol_mean = float(np.mean([b.volume for b in bars[-25:-1]]))
    vol_ratio = (last.volume / vol_mean) if vol_mean > 0 else 1.0
    vol_ok = (vol_ratio >= 1.3) if vol_mean > 0 else (disp >= 0.85)

    if prev.close <= float(ah) < last.close and disp >= 0.75 and vol_ok:
        return {
            "signal": "BULLISH_ASIA_BREAK",
            "break_level": float(ah),
            "stop_anchor": round(min(b.low for b in bars[-4:]), dec),
            "displacement_atr": round(disp, 2),
            "volume_ratio": round(vol_ratio, 2),
            "atr_15m": round(atr, dec),
        }
    if prev.close >= float(al) > last.close and disp >= 0.75 and vol_ok:
        return {
            "signal": "BEARISH_ASIA_BREAK",
            "break_level": float(al),
            "stop_anchor": round(max(b.high for b in bars[-4:]), dec),
            "displacement_atr": round(disp, 2),
            "volume_ratio": round(vol_ratio, 2),
            "atr_15m": round(atr, dec),
        }
    return {"signal": "NONE"}


def detect_compression_breakout(snap: MultiTimeframeSnapshot) -> dict:
    """Detect expansion out of a tight 12-bar volatility compression box (<= 4.0x ATR)."""
    dec = price_decimals(snap.symbol)
    bars = snap.bars_15m if len(snap.bars_15m) >= 20 else snap.bars_1h
    if len(bars) < 20:
        return {"signal": "NONE"}
    atr = compute_atr(bars, 14)
    if atr <= 0:
        return {"signal": "NONE"}
    box = bars[-13:-1]
    b_hi = max(b.high for b in box)
    b_lo = min(b.low for b in box)
    last = bars[-1]
    body = abs(last.close - last.open)
    rng = max(1e-9, last.high - last.low)
    if (b_hi - b_lo) <= 4.0 * atr and body >= 0.85 * atr and (body / rng) >= 0.58:
        mid = (b_hi + b_lo) / 2.0
        if last.close > b_hi:
            return {"signal": "BULLISH_COMP_BREAK", "stop_anchor": round(min(last.low, mid), dec), "atr_15m": round(atr, dec)}
        if last.close < b_lo:
            return {"signal": "BEARISH_COMP_BREAK", "stop_anchor": round(max(last.high, mid), dec), "atr_15m": round(atr, dec)}
    return {"signal": "NONE"}


def analyze_structure_mtf(snap: MultiTimeframeSnapshot, cfg: SystemConfig | None = None) -> dict:
    """Full Top-Down structural analysis (1W -> 1D -> 4H -> 1H -> 15m) + Sweep/MSS + Asia/Compression Breakout + Regime."""
    dec = price_decimals(snap.symbol)
    liq = analyze_liquidity_and_sessions(snap, cfg)
    sweep = detect_sweep_and_mss(snap, liq)
    asia_brk = detect_asia_breakout(snap, liq)
    comp_brk = detect_compression_breakout(snap)
    bars_r = snap.bars_15m if len(snap.bars_15m) >= 30 else snap.bars_1h
    atr_fast = compute_atr(bars_r[-20:], 7) if len(bars_r) >= 8 else 0.0
    atr_slow = compute_atr(bars_r[-60:], 28) if len(bars_r) >= 30 else 0.0
    mkt_regime = detect_market_regime([b.close for b in bars_r[-30:]], atr_fast, atr_slow)
    rsi_14 = compute_rsi([b.close for b in bars_r[-45:]], 14) if bars_r else 50.0
    lb = bars_r[-1] if bars_r else None
    last_bar = (
        {
            "open": lb.open,
            "high": lb.high,
            "low": lb.low,
            "close": lb.close,
            "ts_utc": lb.ts_utc,
        }
        if lb is not None
        else None
    )
    prev_bar = bars_r[-2] if len(bars_r) >= 2 else None
    return {
        "as_of_ts": snap.as_of_ts,
        "timeframes": {
            "1w": _tf_trend(snap.bars_1w, decimals=dec),
            "1d": _tf_trend(snap.bars_1d, decimals=dec),
            "4h": _tf_trend(snap.bars_4h, decimals=dec),
            "1h": _tf_trend(snap.bars_1h, decimals=dec),
            "15m": _tf_trend(snap.bars_15m, decimals=dec),
        },
        "liquidity_and_session": liq,
        "sweep_mss": sweep,
        "asia_breakout": asia_brk,
        "compression_breakout": comp_brk,
        "market_regime": mkt_regime,
        "rsi_14": round(rsi_14, 2),
        "last_bar": last_bar,
        "prev_bar": (
            {"open": prev_bar.open, "high": prev_bar.high, "low": prev_bar.low, "close": prev_bar.close}
            if prev_bar is not None
            else None
        ),
    }


def _pct_change(bars: Sequence[Bar], lookback_bars: int) -> float:
    if len(bars) <= lookback_bars or bars[-1 - lookback_bars].close == 0:
        return 0.0
    return (bars[-1].close - bars[-1 - lookback_bars].close) / bars[-1 - lookback_bars].close * 100.0


class CausalMacroCache:
    """In-memory O(log N) causal cache for macro series, calendar events, and news."""

    def __init__(self, store: MarketStore, gold_symbol: str, shared_bars_1h: dict[str, list[Bar]] | None = None) -> None:
        self.gold_symbol = gold_symbol
        self.bars_1h: dict[str, list[Bar]] = {}
        self.close_ts_1h: dict[str, list[int]] = {}
        syms = [gold_symbol, "DXY", "US10Y", "EURUSD", "USDJPY", "XAU_EUR", "XAU_JPY", "VIX", "SI_F"]
        if gold_symbol in ("XAUUSD", "EURUSD", "USDJPY") and "GC_F" not in syms:
            syms.append("GC_F")
        syms = list(dict.fromkeys(syms))
        for sym in syms:
            if shared_bars_1h is not None and sym in shared_bars_1h:
                loaded = shared_bars_1h[sym]
            else:
                loaded = store.load_bars(sym, "1h")
                if shared_bars_1h is not None:
                    shared_bars_1h[sym] = loaded
            self.bars_1h[sym] = loaded
            self.close_ts_1h[sym] = [b.ts_utc + 3600 for b in loaded]

        self.dfii = store.load_macro_series("FRED_DFII10")
        self.dfii_dates = [d for d, _ in self.dfii]
        with store.connect() as conn:
            self.calendar = [
                dict(r)
                for r in conn.execute("SELECT * FROM economic_calendar ORDER BY ts_utc ASC").fetchall()
            ]
            self.news = [
                dict(r)
                for r in conn.execute("SELECT * FROM news_items ORDER BY ts_utc ASC").fetchall()
            ]
        self.cal_ts = [int(e["ts_utc"]) for e in self.calendar]
        self.news_ts = [int(n["ts_utc"]) for n in self.news]

    def closed_1h(self, sym: str, as_of_ts: int, limit: int = 160) -> list[Bar]:
        bars = self.bars_1h.get(sym, ())
        closes = self.close_ts_1h.get(sym, ())
        idx = bisect_right(closes, as_of_ts)
        return list(bars[max(0, idx - limit) : idx])

    def dfii_until(self, prev_day_str: str, limit: int = 10) -> list[tuple[str, float]]:
        idx = bisect_right(self.dfii_dates, prev_day_str)
        return self.dfii[max(0, idx - limit) : idx]

    def calendar_window(
        self,
        start_ts: int,
        end_ts: int,
        countries: tuple[str, ...] = ("USD", "All"),
    ) -> list[dict]:
        lo = bisect_right(self.cal_ts, start_ts - 1)
        hi = bisect_right(self.cal_ts, end_ts)
        allowed = set(countries)
        return [e for e in self.calendar[lo:hi] if str(e.get("country") or "") in allowed]

    def recent_news(self, end_ts: int, lookback_sec: int = 86400, limit: int = 8) -> list[dict]:
        lo = bisect_right(self.news_ts, end_ts - lookback_sec - 1)
        hi = bisect_right(self.news_ts, end_ts)
        return list(reversed(self.news[max(lo, hi - limit) : hi]))


def analyze_macro_regime(
    store: MarketStore,
    gold_symbol: str,
    as_of_ts: int,
    cache: CausalMacroCache | None = None,
) -> dict:
    """Causal macro regime, DXY correlation, real yields (DFII10), and XAU/EUR/JPY triangulation."""
    def closed_1h(sym: str, limit: int = 120) -> list[Bar]:
        if cache is not None:
            return cache.closed_1h(sym, as_of_ts, limit)
        return store.load_bars(sym, "1h", end_ts=as_of_ts - 3600, limit=limit)

    spec = get_instrument_spec(gold_symbol)
    primary = closed_1h(gold_symbol, 160)
    xau = primary if spec.asset_class == "GOLD" else closed_1h("GC_F", 160)
    macro_gold_source = gold_symbol
    if gold_symbol == "XAUUSD" and len(xau) < 25:
        xau_proxy = closed_1h("GC_F", 160)
        if xau_proxy:
            xau = xau_proxy
            macro_gold_source = "GC_F_COMEX_PROXY"
    if spec.asset_class == "FOREX" and len(primary) >= 25:
        macro_gold_source = gold_symbol
    dxy = closed_1h("DXY", 160)
    us10y = closed_1h("US10Y", 160)
    eurusd_b = closed_1h("EURUSD", 160)
    usdjpy_b = closed_1h("USDJPY", 160)
    xau_eur = closed_1h("XAU_EUR", 160)
    xau_jpy = closed_1h("XAU_JPY", 160)
    vix = closed_1h("VIX", 80)
    silver = closed_1h("SI_F", 80)

    # Align primary asset & DXY returns on exact matching timestamps for rolling correlation
    target_series = primary if len(primary) >= 25 else xau
    xau_map = {b.ts_utc: b.close for b in target_series}
    dxy_map = {b.ts_utc: b.close for b in dxy}
    common_ts = sorted(set(xau_map) & set(dxy_map))

    corr_xau_dxy = 0.0
    if len(common_ts) >= 25:
        xs = np.array([xau_map[t] for t in common_ts[-48:]], dtype=float)
        ds = np.array([dxy_map[t] for t in common_ts[-48:]], dtype=float)
        rx = np.diff(xs) / xs[:-1]
        rd = np.diff(ds) / ds[:-1]
        if np.std(rx) > 1e-9 and np.std(rd) > 1e-9:
            corr_xau_dxy = float(np.corrcoef(rx, rd)[0, 1])

    xau_24h = _pct_change(xau, 24)
    dxy_24h = _pct_change(dxy, 24)
    eurusd_24h = _pct_change(eurusd_b, 24)
    usdjpy_24h = _pct_change(usdjpy_b, 24)
    eur_gold_24h = _pct_change(xau_eur, 24)
    jpy_gold_24h = _pct_change(xau_jpy, 24)
    us10y_24h = _pct_change(us10y, 24)

    if spec.base_is_usd:
        # USD-base pair (e.g. USDJPY): normally positively correlated with DXY
        if corr_xau_dxy >= 0.25:
            regime = "NORMAL_USD_ALIGNED"
        elif corr_xau_dxy <= -0.25:
            regime = "STRESS_COUPLED"
        else:
            regime = "DECOUPLED_TRANSITION"
    else:
        if corr_xau_dxy <= -0.25:
            regime = "NORMAL_INVERSE"
        elif corr_xau_dxy >= 0.25:
            regime = "STRESS_COUPLED"
        else:
            regime = "DECOUPLED_TRANSITION"

    # Intrinsic Gold strength across USD, EUR, JPY
    if xau_24h > 0.2 and eur_gold_24h > 0.15 and jpy_gold_24h > 0.15:
        intrinsic_gold = "GLOBAL_DEMAND_BULLISH"
    elif xau_24h < -0.2 and eur_gold_24h < -0.15 and jpy_gold_24h < -0.15:
        intrinsic_gold = "GLOBAL_SELLING_BEARISH"
    else:
        intrinsic_gold = "USD_DRIVEN_OR_MIXED"

    # Macro-to-price divergence check
    divergence = "NONE"
    if dxy_24h > 0.35 and us10y_24h > 0.5 and xau_24h >= -0.05:
        divergence = "BULLISH_ABSORPTION_VS_STRONG_DXY_YIELDS"
    elif dxy_24h < -0.35 and us10y_24h < -0.5 and xau_24h <= 0.05:
        divergence = "BEARISH_EXHAUSTION_VS_WEAK_DXY_YIELDS"

    # Causal FRED DFII10 real yield up to previous UTC date (avoid same-day leakage)
    prev_day_str = datetime.fromtimestamp(as_of_ts - 86400, tz=timezone.utc).strftime("%Y-%m-%d")
    dfii = cache.dfii_until(prev_day_str, limit=10) if cache is not None else store.load_macro_series("FRED_DFII10", end_date_utc=prev_day_str, limit=10)
    real_yield_latest = dfii[-1][1] if dfii else None
    real_yield_5d_delta = round(dfii[-1][1] - dfii[-6][1], 3) if len(dfii) >= 6 else None

    gs_ratio = round(xau[-1].close / silver[-1].close, 2) if (xau and silver and silver[-1].close > 0) else None

    return {
        "regime": regime,
        "corr_xau_dxy_48h": round(corr_xau_dxy, 3),
        "intrinsic_gold": intrinsic_gold,
        "macro_divergence": divergence,
        "macro_gold_source": macro_gold_source,
        "changes_24h_pct": {
            "xau_usd": round(xau_24h, 3),
            "eurusd": round(eurusd_24h, 3),
            "usdjpy": round(usdjpy_24h, 3),
            "xau_eur": round(eur_gold_24h, 3),
            "xau_jpy": round(jpy_gold_24h, 3),
            "dxy": round(dxy_24h, 3),
            "us10y": round(us10y_24h, 3),
        },
        "us10y_real_yield_pct": real_yield_latest,
        "us10y_real_yield_5d_delta": real_yield_5d_delta,
        "vix_latest": round(vix[-1].close, 2) if vix else None,
        "gold_silver_ratio": gs_ratio,
    }


_MACRO_KEYWORDS = (
    "gold", "xau", "fed", "fomc", "powell", "yield", "treasury", "inflation",
    "cpi", "pce", "nfp", "payroll", "dxy", "dollar", "rate", "opec", "war",
    "strike", "iran", "houthi", "missile", "sanction", "tariff", "recession",
    "central bank", "ecb", "boj", "silver", "oil", "crude",
)

PAIR_NEWS_PROFILES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "EURUSD": (
        ("USD", "EUR", "All"),
        ("eur/usd", "eurusd", "euro", "ecb", "lagarde", "eurozone", "germany", "fed", "fomc", "powell", "dxy", "cpi", "nfp", "payroll", "pmi", "gdp", "inflation"),
    ),
    "USDCAD": (
        ("USD", "CAD", "All"),
        ("usd/cad", "usdcad", "canadian", "loonie", "cad", "boc", "macklem", "bank of canada", "oil", "wti", "crude", "opec", "fed", "powell", "nfp", "employment"),
    ),
    "USDJPY": (
        ("USD", "JPY", "All"),
        ("usd/jpy", "usdjpy", "yen", "jpy", "boj", "ueda", "bank of japan", "carry", "us10y", "10-year", "treasury", "yield", "fed", "intervention", "tokyo"),
    ),
    "EURGBP": (
        ("EUR", "GBP", "All"),
        ("eur/gbp", "eurgbp", "euro", "ecb", "lagarde", "eurozone", "pound", "gbp", "sterling", "boe", "bailey", "bank of england", "uk ", "britain", "cpi", "pmi"),
    ),
    "GBPUSD": (
        ("USD", "GBP", "All"),
        ("gbp/usd", "gbpusd", "pound", "gbp", "sterling", "boe", "bailey", "uk ", "britain", "fed", "powell", "cpi", "nfp", "dxy"),
    ),
    "AUDUSD": (
        ("USD", "AUD", "CNY", "All"),
        ("aud/usd", "audusd", "aussie", "aud", "rba", "bullock", "australia", "china", "yuan", "iron ore", "commodity", "fed", "dxy"),
    ),
    "USDCHF": (
        ("USD", "CHF", "All"),
        ("usd/chf", "usdchf", "swiss", "franc", "chf", "snb", "schlegel", "safe-haven", "fed", "dxy"),
    ),
    "EURJPY": (
        ("EUR", "JPY", "All"),
        ("eur/jpy", "eurjpy", "euro", "ecb", "lagarde", "yen", "jpy", "boj", "ueda", "carry", "risk"),
    ),
    "GBPJPY": (
        ("GBP", "JPY", "All"),
        ("gbp/jpy", "gbpjpy", "pound", "gbp", "boe", "yen", "jpy", "boj", "ueda", "carry"),
    ),
    "XAUUSD": (("USD", "All"), _MACRO_KEYWORDS),
    "PAXGUSDT": (("USD", "All"), _MACRO_KEYWORDS + ("paxg", "bitcoin", "crypto")),
    "GC_F": (("USD", "All"), _MACRO_KEYWORDS),
    "BTCUSDT": (
        ("USD", "All"),
        ("bitcoin", "btc", "crypto", "etf", "sec", "fed", "fomc", "liquidity", "yield", "dxy", "inflation", "tariff"),
    ),
    "ETHUSDT": (
        ("USD", "All"),
        ("ethereum", "eth", "crypto", "bitcoin", "etf", "sec", "fed", "fomc", "liquidity", "yield", "dxy"),
    ),
}


def get_pair_news_profile(symbol: str | None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(calendar_countries, priority_keywords)` tailored to a specific pair."""
    if not symbol:
        return ("USD", "All"), _MACRO_KEYWORDS
    key = symbol.upper()
    if key in PAIR_NEWS_PROFILES:
        return PAIR_NEWS_PROFILES[key]
    if key.endswith("USDT"):
        base = key[:-4].lower()
        return ("USD", "All"), (base, "crypto", "bitcoin", "fed", "fomc", "cpi", "yield", "dxy", "etf")
    return ("USD", "All"), _MACRO_KEYWORDS


def _headline_relevance(item: dict, symbol: str | None = None) -> tuple[int, int]:
    text = f"{item.get('title', '')} {item.get('summary', '')}".lower()
    src = str(item.get("source") or "")
    if symbol:
        countries, pair_kws = get_pair_news_profile(symbol)
        score = sum(3 for kw in pair_kws if kw in text)
        score += sum(1 for kw in _MACRO_KEYWORDS if kw in text)
        if "EUR" in countries and src == "ecb_press":
            score += 3
        if "USD" in countries and src == "fed_press":
            score += 2
        return (score, int(item.get("ts_utc") or 0))
    score = sum(2 if kw in ("gold", "xau", "fed", "fomc", "cpi", "nfp", "yield", "inflation", "dxy") else 1 for kw in _MACRO_KEYWORDS if kw in text)
    if src == "fed_press":
        score += 2
    return (score, int(item.get("ts_utc") or 0))


def _parse_macro_number(raw: str | None) -> float | None:
    if not raw:
        return None
    s = str(raw).strip().replace(",", "").replace("%", "")
    mult = 1.0
    if s.endswith(("K", "k")):
        mult, s = 1_000.0, s[:-1]
    elif s.endswith(("M", "m")):
        mult, s = 1_000_000.0, s[:-1]
    elif s.endswith(("B", "b")):
        mult, s = 1_000_000_000.0, s[:-1]
    try:
        return float(s) * mult
    except ValueError:
        return None


def evaluate_calendar_surprise(ev: dict) -> dict | None:
    """Compute directional currency impact from actual vs forecast on released calendar events."""
    act = _parse_macro_number(ev.get("actual"))
    fcst = _parse_macro_number(ev.get("forecast"))
    if act is None or fcst is None:
        return None
    diff = act - fcst
    ccy = str(ev.get("country") or "USD").upper()
    if abs(diff) <= 1e-9:
        impact_bias = "INLINE"
    else:
        title_l = str(ev.get("title") or "").lower()
        inverse_ccy = any(k in title_l for k in ("unemployment", "jobless claims", "claimant"))
        ccy_bullish = (diff < 0) if inverse_ccy else (diff > 0)
        if ccy == "USD":
            impact_bias = "USD_BULLISH_GOLD_BEARISH" if ccy_bullish else "USD_BEARISH_GOLD_BULLISH"
        else:
            impact_bias = f"{ccy}_BULLISH" if ccy_bullish else f"{ccy}_BEARISH"
    return {
        "country": ccy,
        "ts_utc": int(ev.get("ts_utc") or 0),
        "title": ev.get("title"),
        "impact": ev.get("impact"),
        "actual": ev.get("actual"),
        "forecast": ev.get("forecast"),
        "previous": ev.get("previous") or "",
        "surprise_bias": impact_bias,
    }


def analyze_news_and_calendar(
    store: MarketStore,
    as_of_ts: int,
    cfg: SystemConfig | None = None,
    cache: CausalMacroCache | None = None,
    symbol: str | None = None,
) -> dict:
    """Check upcoming/recent high-impact calendar events & RSS news filtered specifically for `symbol` <= as_of_ts."""
    cfg = cfg or SystemConfig()
    pair_countries, pair_kws = get_pair_news_profile(symbol)
    events = (
        cache.calendar_window(as_of_ts - 7200, as_of_ts + 7200, countries=pair_countries)
        if cache is not None
        else store.load_calendar_window(as_of_ts - 7200, as_of_ts + 7200, countries=pair_countries)
    )
    high_events = [e for e in events if e.get("impact") in ("High", "Medium")]

    status = "CLEAR"
    nearest = None
    min_abs_min = 10**9
    for ev in high_events:
        diff_min = (int(ev["ts_utc"]) - as_of_ts) / 60.0  # >0 means upcoming, <0 means passed
        if abs(diff_min) < min_abs_min:
            min_abs_min = abs(diff_min)
            nearest = {**ev, "minutes_from_now": round(diff_min, 1)}
        if ev.get("impact") == "High":
            if 0 <= diff_min <= cfg.risk.news_blackout_minutes_before:
                status = "PRE_NEWS_BLACKOUT"
            elif -cfg.risk.news_blackout_minutes_after <= diff_min < 0:
                status = "IN_RELEASE_SPIKE"
            elif -45 <= diff_min < -cfg.risk.news_blackout_minutes_after and status == "CLEAR":
                status = "POST_NEWS_REACTION_WINDOW"

    # 7-day lookahead for scheduled macro catalysts for this pair's currencies
    week_events = (
        cache.calendar_window(as_of_ts, as_of_ts + 604800, countries=pair_countries)
        if cache is not None
        else store.load_calendar_window(as_of_ts, as_of_ts + 604800, countries=pair_countries)
    )
    upcoming_catalysts = [
        {
            "ts_utc": int(e["ts_utc"]),
            "country": e.get("country"),
            "hours_until": round((int(e["ts_utc"]) - as_of_ts) / 3600.0, 1),
            "impact": e.get("impact"),
            "title": e.get("title"),
            "forecast": e.get("forecast") or "",
            "previous": e.get("previous") or "",
        }
        for e in week_events
        if e.get("impact") in ("High", "Medium")
    ][:8]

    # Recent released economic surprises (last 6h where actual & forecast exist)
    recent_rel = (
        cache.calendar_window(as_of_ts - 21600, as_of_ts, countries=pair_countries)
        if cache is not None
        else store.load_calendar_window(as_of_ts - 21600, as_of_ts, countries=pair_countries)
    )
    surprises: list[dict] = []
    for ev in recent_rel:
        if ev.get("impact") in ("High", "Medium"):
            s = evaluate_calendar_surprise(ev)
            if s is not None:
                surprises.append(s)

    # 72h lookback ranked specifically for `symbol`
    raw_news = (
        cache.recent_news(as_of_ts, lookback_sec=259200, limit=50)
        if cache is not None
        else store.load_recent_news(as_of_ts, lookback_sec=259200, limit=50)
    )
    ranked_news = sorted(raw_news, key=lambda item: _headline_relevance(item, symbol=symbol), reverse=True)[:8]

    def _matches_pair(h: dict) -> bool:
        txt = f"{h.get('title', '')} {h.get('summary', '')}".lower()
        return any(kw in txt for kw in pair_kws)

    headlines_out = [
        {
            "ts_utc": h["ts_utc"],
            "source": h["source"],
            "title": h["title"],
            "summary": str(h.get("summary") or "")[:160],
            "pair_match": _matches_pair(h),
        }
        for h in ranked_news
    ]
    pair_recent_12h = [
        h for h in headlines_out
        if h["pair_match"] and (as_of_ts - int(h["ts_utc"])) <= 43200
    ]
    return {
        "symbol": symbol,
        "symbol_countries": list(pair_countries),
        "calendar_status": status,
        "nearest_event": nearest,
        "high_medium_events_4h_window": len(high_events),
        "recent_surprises": surprises,
        "upcoming_high_impact": upcoming_catalysts,
        "recent_headlines": headlines_out,
        "pair_matched_headlines": pair_recent_12h[:5],
    }
