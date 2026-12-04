"""24/7 100-Pair Binance Perpetuals Universe Scanner & Realistic Fee Backtester."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence
import zipfile

import numpy as np
import requests

from ..agent.risk import RiskEnforcer
from ..agent.schemas import TradeProposal
from ..config import SystemConfig, compute_updated_stop_loss
from .store import Bar

FAPI_BASE = "https://fapi.binance.com"
VISION_UM_MONTHLY_BASE = "https://data.binance.vision/data/futures/um/monthly/klines"

_EXCLUDED_STABLES = {
    "USDCUSDT",
    "FDUSDUSDT",
    "TUSDUSDT",
    "USDEUSDT",
    "USD1USDT",
    "RLUSDUSDT",
    "USDPUSDT",
    "BUSDUSDT",
    "DAIUSDT",
    "EURUSDT",
    "AEURUSDT",
    "EURIUSDT",
}


@dataclass(frozen=True)
class UniversePair:
    symbol: str
    last_price: float
    quote_volume_usd: float
    price_change_pct: float
    tick_size: float
    step_size: float


@dataclass
class BacktestTrade247:
    symbol: str
    setup: str
    direction: str
    entry_ts: int
    exit_ts: int
    entry_fill: float
    exit_fill: float
    stop_loss: float
    take_profit: float
    size_units: float
    confidence: float
    leverage: float
    risk_usd: float
    net_pnl_usd: float
    r_multiple: float
    fees_usd: float
    exit_reason: str


def fetch_binance_futures_universe(
    top_n: int = 100,
    min_quote_vol_usd: float = 10_000_000.0,
    crypto_only: bool = True,
    cfg: SystemConfig | None = None,
) -> list[UniversePair]:
    """Fetch top liquid 24/7 Binance USD-M perpetual contracts (zero API key)."""
    cfg = cfg or SystemConfig()
    ex_resp = requests.get(f"{FAPI_BASE}/fapi/v1/exchangeInfo", timeout=cfg.request_timeout_sec)
    ex_resp.raise_for_status()
    ex_data = ex_resp.json()

    valid_meta: dict[str, tuple[float, float]] = {}
    for sym_info in ex_data.get("symbols", []):
        sym = str(sym_info.get("symbol") or "")
        if (
            sym_info.get("contractType") != "PERPETUAL"
            or sym_info.get("status") != "TRADING"
            or sym_info.get("quoteAsset") != "USDT"
            or sym in _EXCLUDED_STABLES
        ):
            continue
        if crypto_only and sym_info.get("underlyingType") not in ("COIN", None):
            continue
        tick_sz = 0.0
        step_sz = 0.0
        for flt in sym_info.get("filters", []):
            if flt.get("filterType") == "PRICE_FILTER":
                tick_sz = float(flt.get("tickSize") or 0.0)
            elif flt.get("filterType") == "LOT_SIZE":
                step_sz = float(flt.get("stepSize") or 0.0)
        valid_meta[sym] = (tick_sz, step_sz)

    tk_resp = requests.get(f"{FAPI_BASE}/fapi/v1/ticker/24hr", timeout=cfg.request_timeout_sec)
    tk_resp.raise_for_status()
    pairs: list[UniversePair] = []
    for row in tk_resp.json():
        sym = str(row.get("symbol") or "")
        if sym not in valid_meta:
            continue
        qvol = float(row.get("quoteVolume") or 0.0)
        px = float(row.get("lastPrice") or 0.0)
        if qvol < min_quote_vol_usd or px <= 0:
            continue
        tick_sz, step_sz = valid_meta[sym]
        pairs.append(
            UniversePair(
                symbol=sym,
                last_price=px,
                quote_volume_usd=qvol,
                price_change_pct=float(row.get("priceChangePercent") or 0.0),
                tick_size=tick_sz,
                step_size=step_sz,
            )
        )

    pairs.sort(key=lambda p: p.quote_volume_usd, reverse=True)
    return pairs[: max(1, int(top_n))]


def fetch_binance_futures_klines(
    symbol: str,
    timeframe: str = "15m",
    limit: int = 1200,
    cfg: SystemConfig | None = None,
) -> list[Bar]:
    """Fetch recent Binance Futures klines (`15m` or `1h`) with pagination up to `limit`."""
    cfg = cfg or SystemConfig()
    tf_sec = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}[timeframe]
    end_ms = int(time.time() * 1000)
    cursor_ms = end_ms - int(limit) * tf_sec * 1000
    bars: list[Bar] = []
    while len(bars) < limit and cursor_ms < end_ms:
        batch = min(1500, limit - len(bars))
        resp = requests.get(
            f"{FAPI_BASE}/fapi/v1/klines",
            params={"symbol": symbol, "interval": timeframe, "startTime": cursor_ms, "endTime": end_ms, "limit": batch},
            timeout=cfg.request_timeout_sec,
        )
        resp.raise_for_status()
        rows = resp.json()
        if not rows:
            break
        for k in rows:
            bars.append(
                Bar(
                    symbol=symbol,
                    timeframe=timeframe,
                    ts_utc=int(k[0]) // 1000,
                    open=float(k[1]),
                    high=float(k[2]),
                    low=float(k[3]),
                    close=float(k[4]),
                    volume=float(k[5]),
                    taker_buy_volume=float(k[9]),
                    trade_count=int(k[8]),
                    source="binance_fapi",
                )
            )
        last_open = int(rows[-1][0])
        if last_open <= cursor_ms or len(rows) < batch:
            break
        cursor_ms = last_open + tf_sec * 1000
        time.sleep(0.03)
    return bars


def _month_strings_back(months: int = 36, now_utc: datetime | None = None) -> list[str]:
    """Return chronological YYYY-MM strings for the last `months` full calendar months."""
    now = now_utc or datetime.now(timezone.utc)
    y, m = now.year, now.month - 1
    if m == 0:
        y -= 1
        m = 12
    out: list[str] = []
    for _ in range(months):
        out.append(f"{y:04d}-{m:02d}")
        m -= 1
        if m == 0:
            y -= 1
            m = 12
    out.reverse()
    return out


def parse_binance_vision_csv(csv_text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse Binance Vision futures klines CSV (handles optional header) into sorted OHLCV+taker arrays."""
    ts_l, o_l, h_l, l_l, c_l, v_l, tb_l = [], [], [], [], [], [], []
    for line in csv_text.splitlines():
        if not line or not line[0].isdigit():
            continue
        parts = line.split(",")
        if len(parts) < 10:
            continue
        ts_l.append(int(parts[0]) // 1000)
        o_l.append(float(parts[1]))
        h_l.append(float(parts[2]))
        l_l.append(float(parts[3]))
        c_l.append(float(parts[4]))
        v_l.append(float(parts[5]))
        tb_l.append(float(parts[9]))
    if not ts_l:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=float)
        return empty_i, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f
    return (
        np.array(ts_l, dtype=np.int64),
        np.array(o_l, dtype=float),
        np.array(h_l, dtype=float),
        np.array(l_l, dtype=float),
        np.array(c_l, dtype=float),
        np.array(v_l, dtype=float),
        np.array(tb_l, dtype=float),
    )


def resample_15m_to_1h_arrays(
    ts15: np.ndarray,
    o15: np.ndarray,
    h15: np.ndarray,
    l15: np.ndarray,
    c15: np.ndarray,
    v15: np.ndarray,
    tb15: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Losslessly resample 15m OHLCV+taker arrays into aligned 1h bars."""
    if len(ts15) == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=float)
        return empty_i, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f
    buckets = (ts15 // 3600) * 3600
    uniq_ts, start_idx = np.unique(buckets, return_index=True)
    n_h = len(uniq_ts)
    oh = np.empty(n_h, dtype=float)
    hh = np.empty(n_h, dtype=float)
    lh = np.empty(n_h, dtype=float)
    ch = np.empty(n_h, dtype=float)
    vh = np.empty(n_h, dtype=float)
    tbh = np.empty(n_h, dtype=float)
    for k in range(n_h):
        s = int(start_idx[k])
        e = int(start_idx[k + 1]) if k + 1 < n_h else len(ts15)
        oh[k] = o15[s]
        hh[k] = float(np.max(h15[s:e]))
        lh[k] = float(np.min(l15[s:e]))
        ch[k] = c15[e - 1]
        vh[k] = float(np.sum(v15[s:e]))
        tbh[k] = float(np.sum(tb15[s:e]))
    return uniq_ts, oh, hh, lh, ch, vh, tbh


def fetch_or_load_3y_arrays(
    symbol: str,
    months: int = 36,
    cache_dir: Path | None = None,
    cfg: SystemConfig | None = None,
    refresh_tail: bool = True,
) -> dict[str, np.ndarray]:
    """Download up to 3 years of 15m bars via Binance Vision ZIPs + latest tail, cached as .npz."""
    cfg = cfg or SystemConfig()
    cdir = cache_dir or (cfg.db_path.parent / "binance_3y_cache")
    cdir.mkdir(parents=True, exist_ok=True)
    npz_path = cdir / f"{symbol}_15m.npz"
    now_s = int(time.time())

    if npz_path.is_file() and (now_s - int(npz_path.stat().st_mtime)) < 21600:
        d = np.load(npz_path)
        return {k: d[k] for k in d.files}

    ym_list = _month_strings_back(months)
    ts_chunks, o_chunks, h_chunks, l_chunks, c_chunks, v_chunks, tb_chunks = [], [], [], [], [], [], []
    sess = requests.Session()
    # Download monthly archives newest-first so we can stop early as soon as a coin wasn't listed yet
    for ym in reversed(ym_list):
        url = f"{VISION_UM_MONTHLY_BASE}/{symbol}/15m/{symbol}-15m-{ym}.zip"
        try:
            resp = sess.get(url, timeout=15)
            if resp.status_code == 404:
                if ts_chunks:
                    break  # Coin not yet listed before this month
                continue
            if resp.status_code != 200:
                continue
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                raw_csv = zf.read(zf.namelist()[0]).decode("utf-8", errors="replace")
            arrs = parse_binance_vision_csv(raw_csv)
            if len(arrs[0]) > 0:
                ts_chunks.append(arrs[0])
                o_chunks.append(arrs[1])
                h_chunks.append(arrs[2])
                l_chunks.append(arrs[3])
                c_chunks.append(arrs[4])
                v_chunks.append(arrs[5])
                tb_chunks.append(arrs[6])
        except Exception:
            continue

    if ts_chunks:
        ts_chunks.reverse()
        o_chunks.reverse()
        h_chunks.reverse()
        l_chunks.reverse()
        c_chunks.reverse()
        v_chunks.reverse()
        tb_chunks.reverse()

    # Fetch current/latest month tail via REST API so data reaches today
    if refresh_tail:
        tail_start_ms = (int(ts_chunks[-1][-1]) + 900) * 1000 if ts_chunks else (now_s - 35 * 86400) * 1000
        end_ms = now_s * 1000
        t_ts, t_o, t_h, t_l, t_c, t_v, t_tb = [], [], [], [], [], [], []
        cur_ms = tail_start_ms
        while cur_ms < end_ms:
            try:
                r = sess.get(
                    f"{FAPI_BASE}/fapi/v1/klines",
                    params={"symbol": symbol, "interval": "15m", "startTime": cur_ms, "endTime": end_ms, "limit": 1500},
                    timeout=10,
                )
                if r.status_code != 200:
                    break
                rows = r.json()
                if not rows:
                    break
                for k in rows:
                    t_ts.append(int(k[0]) // 1000)
                    t_o.append(float(k[1]))
                    t_h.append(float(k[2]))
                    t_l.append(float(k[3]))
                    t_c.append(float(k[4]))
                    t_v.append(float(k[5]))
                    t_tb.append(float(k[9]))
                last_o = int(rows[-1][0])
                if last_o <= cur_ms or len(rows) < 1500:
                    break
                cur_ms = last_o + 900_000
            except Exception:
                break
        if t_ts:
            ts_chunks.append(np.array(t_ts, dtype=np.int64))
            o_chunks.append(np.array(t_o, dtype=float))
            h_chunks.append(np.array(t_h, dtype=float))
            l_chunks.append(np.array(t_l, dtype=float))
            c_chunks.append(np.array(t_c, dtype=float))
            v_chunks.append(np.array(t_v, dtype=float))
            tb_chunks.append(np.array(t_tb, dtype=float))

    if not ts_chunks:
        return {}

    ts_all = np.concatenate(ts_chunks)
    o_all = np.concatenate(o_chunks)
    h_all = np.concatenate(h_chunks)
    l_all = np.concatenate(l_chunks)
    c_all = np.concatenate(c_chunks)
    v_all = np.concatenate(v_chunks)
    tb_all = np.concatenate(tb_chunks)

    # Deduplicate and sort chronologically
    _, uniq_idx = np.unique(ts_all, return_index=True)
    ts_all = ts_all[uniq_idx]
    o_all = o_all[uniq_idx]
    h_all = h_all[uniq_idx]
    l_all = l_all[uniq_idx]
    c_all = c_all[uniq_idx]
    v_all = v_all[uniq_idx]
    tb_all = tb_all[uniq_idx]

    out = {
        "ts": ts_all,
        "open": o_all,
        "high": h_all,
        "low": l_all,
        "close": c_all,
        "volume": v_all,
        "taker_buy": tb_all,
    }
    np.savez_compressed(npz_path, **out)
    return out


def _ema_arr(arr: np.ndarray, period: int) -> np.ndarray:
    out = np.empty_like(arr, dtype=float)
    alpha = 2.0 / (period + 1.0)
    out[0] = float(arr[0])
    for i in range(1, len(arr)):
        out[i] = alpha * float(arr[i]) + (1.0 - alpha) * out[i - 1]
    return out


def _wilder_atr_arr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(closes)
    tr = np.empty(n, dtype=float)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        tr[i] = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
    atr = np.empty(n, dtype=float)
    init = float(np.mean(tr[: min(period, n)]))
    atr[: min(period, n)] = init
    for i in range(period, n):
        atr[i] = ((atr[i - 1] * (period - 1)) + tr[i]) / period
    return atr


def _rsi_arr(closes: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(closes)
    rsi = np.full(n, 50.0, dtype=float)
    if n <= period:
        return rsi
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_g = float(np.mean(gains[:period]))
    avg_l = float(np.mean(losses[:period]))
    for i in range(period, n - 1):
        avg_g = (avg_g * (period - 1) + gains[i]) / period
        avg_l = (avg_l * (period - 1) + losses[i]) / period
        rs = (avg_g / avg_l) if avg_l > 1e-12 else 100.0
        rsi[i + 1] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def backtest_24_7_arrays(
    symbol: str,
    ts15: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    vols: np.ndarray,
    takers: np.ndarray,
    ts1h: np.ndarray,
    c1h: np.ndarray,
    cfg: SystemConfig | None = None,
    round_trip_fee_pct: float = 0.0010,
    one_way_slip_pct: float = 0.0002,
    equity_ref_usd: float = 110.0,
) -> list[BacktestTrade247]:
    """
    Fast O(N) vectorized-indicator + causal bar-by-bar 24/7 backtest with real taker fees & dynamic leverage.
    """
    cfg = cfg or SystemConfig.crypto_24_7_desk(equity_ref_usd)
    n = len(closes)
    if n < 80 or len(c1h) < 55:
        return []

    rf = RiskEnforcer(cfg)
    ema20 = _ema_arr(closes, 20)
    ema50 = _ema_arr(closes, 50)
    atr14 = _wilder_atr_arr(highs, lows, closes, 14)
    rsi14 = _rsi_arr(closes, 14)

    e20_1h = _ema_arr(c1h, 20)
    e50_1h = _ema_arr(c1h, 50)

    # O(N) rolling 20-bar volume SMA and Bollinger bandwidth
    cs_v = np.concatenate([np.zeros(1), np.cumsum(vols, dtype=float)])
    cs_c = np.concatenate([np.zeros(1), np.cumsum(closes, dtype=float)])
    cs_c2 = np.concatenate([np.zeros(1), np.cumsum(closes * closes, dtype=float)])
    vol_sma = np.zeros(n, dtype=float)
    bb_width = np.zeros(n, dtype=float)
    vol_sma[19:] = (cs_v[20:] - cs_v[:-20]) / 20.0
    mean20 = (cs_c[20:] - cs_c[:-20]) / 20.0
    var20 = np.maximum(0.0, (cs_c2[20:] - cs_c2[:-20]) / 20.0 - mean20 * mean20)
    bb_width[19:] = (4.0 * np.sqrt(var20)) / np.maximum(1e-9, ema20[19:])

    trades: list[BacktestTrade247] = []
    i = 55
    h_idx = 0

    while i < n - 3:
        close_15 = int(ts15[i]) + 900
        while h_idx + 1 < len(ts1h) and int(ts1h[h_idx + 1]) + 3600 <= close_15:
            h_idx += 1
        if h_idx < 50 or atr14[i] <= 0 or vol_sma[i] <= 0:
            i += 1
            continue

        h_bull = e20_1h[h_idx] > e50_1h[h_idx] and c1h[h_idx] > e20_1h[h_idx]
        h_bear = e20_1h[h_idx] < e50_1h[h_idx] and c1h[h_idx] < e20_1h[h_idx]
        h_spread_pct = abs(e20_1h[h_idx] - e50_1h[h_idx]) / max(1e-9, e50_1h[h_idx])

        vol_ratio = vols[i] / vol_sma[i]
        taker_ratio = (takers[i] / vols[i]) if vols[i] > 0 else 0.5
        px = closes[i]
        atr = atr14[i]

        setup = ""
        direction = ""
        sl_mult = 1.6
        tp_mult = 2.6

        # Setup 1: 1H Trend + 15m EMA20 Pullback Rejection
        if h_bull and ema20[i] > ema50[i] and lows[i] <= ema20[i] * 1.0015 and px > opens[i] and px > ema20[i]:
            if vol_ratio >= 1.10 and 42.0 <= rsi14[i] <= 68.0:
                setup, direction = "TREND_PB_1H", "LONG"
        elif h_bear and ema20[i] < ema50[i] and highs[i] >= ema20[i] * 0.9985 and px < opens[i] and px < ema20[i]:
            if vol_ratio >= 1.10 and 32.0 <= rsi14[i] <= 58.0:
                setup, direction = "TREND_PB_1H", "SHORT"

        # Setup 2: Volatility Compression Squeeze Breakout aligned with 1H (check breakout first before percentile)
        if not setup and i >= 68 and vol_ratio >= 1.25:
            if h_bull and taker_ratio >= 0.53 and px > float(np.max(highs[i - 16 : i])):
                if bb_width[i - 1] <= float(np.percentile(bb_width[i - 48 : i], 35)):
                    setup, direction, sl_mult, tp_mult = "SQUEEZE_BREAK_15M", "LONG", 1.5, 2.5
            elif h_bear and taker_ratio <= 0.47 and px < float(np.min(lows[i - 16 : i])):
                if bb_width[i - 1] <= float(np.percentile(bb_width[i - 48 : i], 35)):
                    setup, direction, sl_mult, tp_mult = "SQUEEZE_BREAK_15M", "SHORT", 1.5, 2.5

        if not setup:
            i += 1
            continue

        stop_dist = max(sl_mult * atr, px * 0.0045)
        reward_dist = max(tp_mult * stop_dist, px * 0.011)
        if stop_dist > 3.8 * atr:
            i += 1
            continue

        next_open = opens[i + 1]
        entry_fill = next_open * (1.0 + one_way_slip_pct) if direction == "LONG" else next_open * (1.0 - one_way_slip_pct)
        sl_px = (entry_fill - stop_dist) if direction == "LONG" else (entry_fill + stop_dist)
        tp_px = (entry_fill + reward_dist) if direction == "LONG" else (entry_fill - reward_dist)

        conf = 0.65
        if h_spread_pct >= 0.005:
            conf += 0.08
        if vol_ratio >= 1.50:
            conf += 0.07
        if (direction == "LONG" and taker_ratio >= 0.56) or (direction == "SHORT" and taker_ratio <= 0.44):
            conf += 0.07
        if (stop_dist / px) >= 0.006:
            conf += 0.05
        conf = min(0.94, round(conf, 2))

        prop = TradeProposal(
            action=direction,
            entry_price=entry_fill,
            stop_loss=sl_px,
            take_profit=tp_px,
            confidence=conf,
            thesis_summary=setup,
            invalidation_condition="SL",
            regime_signature=setup,
        )
        verdict = rf.validate(
            proposal=prop,
            equity_usd=equity_ref_usd,
            peak_equity_usd=equity_ref_usd,
            daily_pnl_usd=0.0,
            atr_15m=atr,
            current_spread_usd=px * 0.0003,
            calendar_status="CLEAR",
            open_positions=0,
            symbol=symbol,
        )
        if not verdict.approved or verdict.size_oz <= 0:
            i += 1
            continue

        size_u = float(verdict.size_oz)
        cur_sl = sl_px
        rem_size = size_u
        partial_done = False
        partial_pnl = 0.0
        exit_idx = i + 1
        exit_fill = float(closes[i + 1])
        exit_reason = "EOD"

        for j in range(i + 1, min(n, i + 1 + 96)):
            o_j, h_j, l_j, c_j = float(opens[j]), float(highs[j]), float(lows[j]), float(closes[j])
            held = j - i
            if direction == "LONG":
                if l_j <= cur_sl:
                    exit_fill = min(o_j, cur_sl) * (1.0 - one_way_slip_pct)
                    exit_idx, exit_reason = j, ("TRAILING_STOP" if cur_sl > entry_fill else "STOP_LOSS")
                    break
                if h_j >= tp_px:
                    exit_fill = max(o_j, tp_px) * (1.0 - one_way_slip_pct)
                    exit_idx, exit_reason = j, "TAKE_PROFIT"
                    break
                if (not partial_done) and cfg.strategy.partial_tp_r > 0:
                    p_px = entry_fill + cfg.strategy.partial_tp_r * stop_dist
                    if h_j >= p_px:
                        p_sz = rem_size * cfg.strategy.partial_tp_fraction
                        partial_pnl += (p_px * (1.0 - one_way_slip_pct) - entry_fill) * p_sz
                        rem_size -= p_sz
                        partial_done = True
                        cur_sl = max(cur_sl, entry_fill + cfg.strategy.be_after_partial_r * stop_dist)
                cur_sl = compute_updated_stop_loss("LONG", entry_fill, cur_sl, stop_dist, c_j, entry_fill * 0.0005, cfg.trailing)
                unr_r = (c_j - entry_fill) / stop_dist
            else:
                if h_j >= cur_sl:
                    exit_fill = max(o_j, cur_sl) * (1.0 + one_way_slip_pct)
                    exit_idx, exit_reason = j, ("TRAILING_STOP" if cur_sl < entry_fill else "STOP_LOSS")
                    break
                if l_j <= tp_px:
                    exit_fill = min(o_j, tp_px) * (1.0 + one_way_slip_pct)
                    exit_idx, exit_reason = j, "TAKE_PROFIT"
                    break
                if (not partial_done) and cfg.strategy.partial_tp_r > 0:
                    p_px = entry_fill - cfg.strategy.partial_tp_r * stop_dist
                    if l_j <= p_px:
                        p_sz = rem_size * cfg.strategy.partial_tp_fraction
                        partial_pnl += (entry_fill - p_px * (1.0 + one_way_slip_pct)) * p_sz
                        rem_size -= p_sz
                        partial_done = True
                        cur_sl = min(cur_sl, entry_fill - cfg.strategy.be_after_partial_r * stop_dist)
                cur_sl = compute_updated_stop_loss("SHORT", entry_fill, cur_sl, stop_dist, c_j, entry_fill * 0.0005, cfg.trailing)
                unr_r = (entry_fill - c_j) / stop_dist

            if cfg.strategy.time_stop_bars > 0 and held >= cfg.strategy.time_stop_bars and abs(unr_r) <= cfg.strategy.time_stop_band_r:
                exit_fill = c_j * (1.0 - one_way_slip_pct if direction == "LONG" else 1.0 + one_way_slip_pct)
                exit_idx, exit_reason = j, "TIME_STOP"
                break
            exit_idx = j
            exit_fill = c_j

        rem_gross = ((exit_fill - entry_fill) if direction == "LONG" else (entry_fill - exit_fill)) * rem_size
        fees_usd = size_u * entry_fill * round_trip_fee_pct
        net_pnl = partial_pnl + rem_gross - fees_usd
        r_mult = net_pnl / max(1e-9, float(verdict.risk_usd))

        trades.append(
            BacktestTrade247(
                symbol=symbol,
                setup=setup,
                direction=direction,
                entry_ts=int(ts15[i + 1]),
                exit_ts=int(ts15[exit_idx]),
                entry_fill=round(entry_fill, 6),
                exit_fill=round(exit_fill, 6),
                stop_loss=round(sl_px, 6),
                take_profit=round(tp_px, 6),
                size_units=size_u,
                confidence=conf,
                leverage=float(verdict.effective_leverage),
                risk_usd=float(verdict.risk_usd),
                net_pnl_usd=round(net_pnl, 4),
                r_multiple=round(r_mult, 3),
                fees_usd=round(fees_usd, 4),
                exit_reason=exit_reason,
            )
        )
        i = exit_idx + 2
    return trades


def backtest_24_7_pair(
    symbol: str,
    bars_15m: Sequence[Bar],
    bars_1h: Sequence[Bar],
    cfg: SystemConfig | None = None,
    round_trip_fee_pct: float = 0.0010,
    one_way_slip_pct: float = 0.0002,
    equity_ref_usd: float = 110.0,
) -> list[BacktestTrade247]:
    """Causal bar-by-bar 24/7 backtest wrapper for `Bar` sequences."""
    if len(bars_15m) < 80 or len(bars_1h) < 55:
        return []
    return backtest_24_7_arrays(
        symbol=symbol,
        ts15=np.array([b.ts_utc for b in bars_15m], dtype=np.int64),
        opens=np.array([b.open for b in bars_15m], dtype=float),
        highs=np.array([b.high for b in bars_15m], dtype=float),
        lows=np.array([b.low for b in bars_15m], dtype=float),
        closes=np.array([b.close for b in bars_15m], dtype=float),
        vols=np.array([b.volume for b in bars_15m], dtype=float),
        takers=np.array([b.taker_buy_volume for b in bars_15m], dtype=float),
        ts1h=np.array([b.ts_utc for b in bars_1h], dtype=np.int64),
        c1h=np.array([b.close for b in bars_1h], dtype=float),
        cfg=cfg,
        round_trip_fee_pct=round_trip_fee_pct,
        one_way_slip_pct=one_way_slip_pct,
        equity_ref_usd=equity_ref_usd,
    )


def summarize_24_7_trades(
    trades: Sequence[BacktestTrade247],
    initial_equity_usd: float = 110.0,
    span_days: float = 14.0,
) -> dict[str, Any]:
    if not trades:
        return {
            "total_trades": 0,
            "trades_per_day": 0.0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "net_pnl_usd": 0.0,
            "avg_daily_pnl_usd": 0.0,
            "max_drawdown_pct": 0.0,
            "avg_leverage": 0.0,
            "total_fees_usd": 0.0,
        }
    pnls = np.array([t.net_pnl_usd for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    gw = float(np.sum(wins)) if len(wins) else 0.0
    gl = float(abs(np.sum(losses))) if len(losses) else 0.0
    pf = (gw / gl) if gl > 1e-9 else (99.0 if gw > 0 else 0.0)

    eq = initial_equity_usd
    peak = initial_equity_usd
    max_dd = 0.0
    for p in pnls:
        eq += float(p)
        peak = max(peak, eq)
        dd = ((peak - eq) / peak * 100.0) if peak > 0 else 0.0
        max_dd = max(max_dd, dd)

    days = max(1.0, float(span_days))
    return {
        "total_trades": len(trades),
        "trades_per_day": round(len(trades) / days, 2),
        "win_rate_pct": round(len(wins) / len(trades) * 100.0, 2),
        "profit_factor": round(pf, 3),
        "net_pnl_usd": round(float(np.sum(pnls)), 2),
        "avg_daily_pnl_usd": round(float(np.sum(pnls)) / days, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "avg_leverage": round(float(np.mean([t.leverage for t in trades])), 2),
        "total_fees_usd": round(float(sum(t.fees_usd for t in trades)), 2),
    }


def simulate_24_7_portfolio(
    all_trades: Sequence[BacktestTrade247],
    initial_equity_usd: float = 110.0,
    max_open_positions: int = 5,
    span_days: float = 14.0,
    min_confidence: float = 0.65,
    max_same_dir: int = 0,
    daily_loss_stop_pct: float = 0.0,
    compound: bool = True,
    risk_scale: float = 1.0,
) -> dict[str, Any]:
    """Chronological portfolio simulation enforcing concurrency, directional cap, daily killswitch, and compounding."""
    filtered = [t for t in all_trades if t.confidence >= min_confidence]
    ordered = sorted(filtered, key=lambda t: (t.entry_ts, -t.confidence))
    active: list[tuple[int, str, str]] = []  # (exit_ts, symbol, direction)
    equity = float(initial_equity_usd)
    peak = equity
    max_dd = 0.0
    accepted: list[BacktestTrade247] = []

    cur_day = ""
    day_start_eq = equity
    day_realized = 0.0
    monthly_pnl: dict[str, float] = {}

    for tr in ordered:
        dt = datetime.fromtimestamp(tr.entry_ts, tz=timezone.utc)
        day_str = dt.strftime("%Y-%m-%d")
        if day_str != cur_day:
            cur_day = day_str
            day_start_eq = equity
            day_realized = 0.0

        if daily_loss_stop_pct > 0 and day_start_eq > 0 and (-day_realized / day_start_eq) >= daily_loss_stop_pct:
            continue

        active = [(et, sym, d) for et, sym, d in active if et > tr.entry_ts]
        if len(active) >= max_open_positions or any(sym == tr.symbol for _, sym, _ in active):
            continue
        if max_same_dir > 0 and sum(1 for _, _, d in active if d == tr.direction) >= max_same_dir:
            continue

        base_scale = (equity / float(initial_equity_usd)) if compound else 1.0
        scale = max(0.1, base_scale) * float(risk_scale)
        adj_pnl = tr.net_pnl_usd * scale
        adj_fees = tr.fees_usd * scale
        adj_risk = tr.risk_usd * scale
        equity += adj_pnl
        if equity <= 0:
            equity = 0.0
            break
        day_realized += adj_pnl
        peak = max(peak, equity)
        dd = ((peak - equity) / peak * 100.0) if peak > 0 else 0.0
        max_dd = max(max_dd, dd)

        ym_str = datetime.fromtimestamp(tr.exit_ts, tz=timezone.utc).strftime("%Y-%m")
        monthly_pnl[ym_str] = round(monthly_pnl.get(ym_str, 0.0) + adj_pnl, 2)

        active.append((tr.exit_ts, tr.symbol, tr.direction))
        accepted.append(
            BacktestTrade247(
                **{
                    **asdict(tr),
                    "risk_usd": round(adj_risk, 4),
                    "net_pnl_usd": round(adj_pnl, 4),
                    "fees_usd": round(adj_fees, 4),
                }
            )
        )

    summary = summarize_24_7_trades(accepted, initial_equity_usd=initial_equity_usd, span_days=span_days)
    summary["max_drawdown_pct"] = round(max_dd, 2)
    summary["final_equity_usd"] = round(equity, 2)
    if monthly_pnl:
        m_vals = list(monthly_pnl.values())
        summary["months_total"] = len(m_vals)
        summary["months_green"] = sum(1 for v in m_vals if v > 0)
        summary["worst_month_usd"] = round(min(m_vals), 2)
        summary["best_month_usd"] = round(max(m_vals), 2)
    return {"summary": summary, "trades": accepted, "monthly_pnl": monthly_pnl}


def scan_and_backtest_universe(
    top_n: int = 100,
    days: int = 14,
    max_workers: int = 10,
    cfg: SystemConfig | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Fetch top `top_n` 24/7 Binance perpetual pairs, backtest with real fees, and report IS vs OOS."""
    cfg = cfg or SystemConfig.crypto_24_7_desk()
    pairs = fetch_binance_futures_universe(top_n=top_n, cfg=cfg)
    lim_15m = min(1500, max(300, int(days * 96)))
    lim_1h = min(1000, max(120, int(days * 24) + 60))

    bars_map: dict[str, tuple[list[Bar], list[Bar]]] = {}

    def _load_one(sym: str) -> tuple[str, list[Bar], list[Bar]]:
        b15 = fetch_binance_futures_klines(sym, "15m", limit=lim_15m, cfg=cfg)
        b1h = fetch_binance_futures_klines(sym, "1h", limit=lim_1h, cfg=cfg)
        return sym, b15, b1h

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_load_one, p.symbol) for p in pairs]
        for fut in as_completed(futs):
            try:
                sym, b15, b1h = fut.result()
                if len(b15) >= 80 and len(b1h) >= 55:
                    bars_map[sym] = (b15, b1h)
            except Exception:
                continue

    all_trades: list[BacktestTrade247] = []
    pair_stats: list[dict[str, Any]] = []
    min_ts = min((b[0][0].ts_utc for b in bars_map.values()), default=0)
    max_ts = max((b[0][-1].ts_utc for b in bars_map.values()), default=0)
    span_days = max(1.0, (max_ts - min_ts) / 86400.0) if max_ts > min_ts else float(days)
    split_ts = int(min_ts + (max_ts - min_ts) * 0.5) if max_ts > min_ts else 0

    for p in pairs:
        if p.symbol not in bars_map:
            continue
        b15, b1h = bars_map[p.symbol]
        tr_list = backtest_24_7_pair(p.symbol, b15, b1h, cfg=cfg, equity_ref_usd=cfg.initial_equity_usd)
        all_trades.extend(tr_list)
        st = summarize_24_7_trades(tr_list, initial_equity_usd=cfg.initial_equity_usd, span_days=span_days)
        st["symbol"] = p.symbol
        st["quote_volume_m_usd"] = round(p.quote_volume_usd / 1e6, 1)
        is_tr = [t for t in tr_list if t.entry_ts < split_ts]
        oos_tr = [t for t in tr_list if t.entry_ts >= split_ts]
        st["is_pnl_usd"] = round(sum(t.net_pnl_usd for t in is_tr), 2)
        st["oos_pnl_usd"] = round(sum(t.net_pnl_usd for t in oos_tr), 2)
        st["oos_trades"] = len(oos_tr)
        pair_stats.append(st)

    pair_stats.sort(key=lambda r: (r["net_pnl_usd"], r["profit_factor"]), reverse=True)

    # Full universe portfolio (no cherry-picking) vs IS-selected OOS portfolio (causal walk-forward)
    full_port = simulate_24_7_portfolio(all_trades, initial_equity_usd=cfg.initial_equity_usd, max_open_positions=cfg.risk.max_open_positions, span_days=span_days)
    is_winners = {r["symbol"] for r in pair_stats if r["is_pnl_usd"] > 0}
    oos_all = [t for t in all_trades if t.entry_ts >= split_ts]
    oos_sel = [t for t in oos_all if t.symbol in is_winners]
    oos_full_port = simulate_24_7_portfolio(oos_all, initial_equity_usd=cfg.initial_equity_usd, max_open_positions=cfg.risk.max_open_positions, span_days=span_days * 0.5)
    oos_sel_port = simulate_24_7_portfolio(oos_sel, initial_equity_usd=cfg.initial_equity_usd, max_open_positions=cfg.risk.max_open_positions, span_days=span_days * 0.5)

    report = {
        "scanned_at_utc": int(time.time()),
        "requested_top_n": top_n,
        "loaded_pairs": len(bars_map),
        "span_days": round(span_days, 2),
        "initial_equity_usd": cfg.initial_equity_usd,
        "max_leverage": cfg.risk.max_leverage,
        "dynamic_leverage_enabled": cfg.risk.dynamic_leverage_enabled,
        "full_universe_portfolio": full_port["summary"],
        "oos_full_universe": oos_full_port["summary"],
        "oos_is_selected_winners": {
            "selected_pair_count": len(is_winners),
            **oos_sel_port["summary"],
        },
        "top_15_pairs": pair_stats[:15],
        "bottom_5_pairs": pair_stats[-5:] if len(pair_stats) >= 5 else [],
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_3y_universe_benchmark(
    top_n: int = 100,
    months: int = 36,
    max_workers: int = 8,
    cfg: SystemConfig | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Download up to 3 years (36m Vision ZIPs + tail) across top `top_n` pairs and run full + Year-3 OOS backtests."""
    cfg = cfg or SystemConfig.crypto_24_7_desk()
    pairs = fetch_binance_futures_universe(top_n=top_n, cfg=cfg)
    arr_map: dict[str, dict[str, np.ndarray]] = {}

    def _load_one(sym: str) -> tuple[str, dict[str, np.ndarray]]:
        return sym, fetch_or_load_3y_arrays(sym, months=months, cfg=cfg)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_load_one, p.symbol) for p in pairs]
        for fut in as_completed(futs):
            try:
                sym, arrs = fut.result()
                if arrs and len(arrs["ts"]) >= 300:
                    arr_map[sym] = arrs
            except Exception:
                continue

    all_trades: list[BacktestTrade247] = []
    pair_stats: list[dict[str, Any]] = []
    min_ts = min((int(a["ts"][0]) for a in arr_map.values()), default=0)
    max_ts = max((int(a["ts"][-1]) for a in arr_map.values()), default=0)
    span_days = max(1.0, (max_ts - min_ts) / 86400.0) if max_ts > min_ts else float(months * 30)
    # Strict chronological Walk-Forward: Year 1-2 In-Sample (~66.7%), Year 3 Out-of-Sample (~33.3%)
    split_ts = int(min_ts + (max_ts - min_ts) * (2.0 / 3.0)) if max_ts > min_ts else 0
    oos_days = max(1.0, (max_ts - split_ts) / 86400.0) if max_ts > split_ts else span_days / 3.0

    for p in pairs:
        arrs = arr_map.get(p.symbol)
        if not arrs:
            continue
        ts15 = arrs["ts"]
        ts1h, _, _, _, c1h, _, _ = resample_15m_to_1h_arrays(
            ts15, arrs["open"], arrs["high"], arrs["low"], arrs["close"], arrs["volume"], arrs["taker_buy"]
        )
        tr_list = backtest_24_7_arrays(
            p.symbol,
            ts15,
            arrs["open"],
            arrs["high"],
            arrs["low"],
            arrs["close"],
            arrs["volume"],
            arrs["taker_buy"],
            ts1h,
            c1h,
            cfg=cfg,
            equity_ref_usd=cfg.initial_equity_usd,
        )
        all_trades.extend(tr_list)
        pair_days = max(1.0, (int(ts15[-1]) - int(ts15[0])) / 86400.0)
        st = summarize_24_7_trades(tr_list, initial_equity_usd=cfg.initial_equity_usd, span_days=pair_days)
        st["symbol"] = p.symbol
        st["years_history"] = round(pair_days / 365.0, 2)
        st["quote_volume_m_usd"] = round(p.quote_volume_usd / 1e6, 1)
        is_tr = [t for t in tr_list if t.entry_ts < split_ts]
        oos_tr = [t for t in tr_list if t.entry_ts >= split_ts]
        st["is_trades"] = len(is_tr)
        st["is_pnl_usd"] = round(sum(t.net_pnl_usd for t in is_tr), 2)
        st["oos_trades"] = len(oos_tr)
        st["oos_pnl_usd"] = round(sum(t.net_pnl_usd for t in oos_tr), 2)
        pair_stats.append(st)

    mature_pairs = [r for r in pair_stats if r["years_history"] >= 2.5]
    mature_syms = {r["symbol"] for r in mature_pairs}
    is_winners = {r["symbol"] for r in pair_stats if r["is_trades"] >= 40 and r["is_pnl_usd"] > 0}
    mature_is_winners = is_winners & mature_syms

    pair_stats.sort(key=lambda r: (r["net_pnl_usd"], r["profit_factor"]), reverse=True)
    oos_all = [t for t in all_trades if t.entry_ts >= split_ts]
    oos_mature = [t for t in oos_all if t.symbol in mature_syms]
    oos_is_win = [t for t in oos_all if t.symbol in is_winners]

    configs = {
        "3Y_FULL_ALL_100_COMPOUND": simulate_24_7_portfolio(
            all_trades, cfg.initial_equity_usd, max_open_positions=5, span_days=span_days, compound=True
        )["summary"],
        "3Y_FULL_ALL_100_FIXED110": simulate_24_7_portfolio(
            all_trades, cfg.initial_equity_usd, max_open_positions=5, span_days=span_days, compound=False
        )["summary"],
        "3Y_SELECTIVE_CONF72_DIR2_FIXED110": simulate_24_7_portfolio(
            all_trades, cfg.initial_equity_usd, max_open_positions=4, span_days=span_days,
            min_confidence=0.72, max_same_dir=2, daily_loss_stop_pct=0.06, compound=False, risk_scale=0.75,
        )["summary"],
        "3Y_SELECTIVE_CONF72_DIR2_COMPOUND": simulate_24_7_portfolio(
            all_trades, cfg.initial_equity_usd, max_open_positions=4, span_days=span_days,
            min_confidence=0.72, max_same_dir=2, daily_loss_stop_pct=0.06, compound=True, risk_scale=0.75,
        )["summary"],
        "YEAR3_OOS_ALL_FIXED110": simulate_24_7_portfolio(
            oos_all, cfg.initial_equity_usd, max_open_positions=4, span_days=oos_days,
            min_confidence=0.72, max_same_dir=2, daily_loss_stop_pct=0.06, compound=False, risk_scale=0.75,
        )["summary"],
        "YEAR3_OOS_IS_WINNERS_FIXED110": simulate_24_7_portfolio(
            oos_is_win, cfg.initial_equity_usd, max_open_positions=4, span_days=oos_days,
            min_confidence=0.72, max_same_dir=2, daily_loss_stop_pct=0.06, compound=False, risk_scale=0.75,
        )["summary"],
        "YEAR3_OOS_MATURE_ONLY_FIXED110": simulate_24_7_portfolio(
            oos_mature, cfg.initial_equity_usd, max_open_positions=4, span_days=oos_days,
            min_confidence=0.72, max_same_dir=2, daily_loss_stop_pct=0.06, compound=False, risk_scale=0.75,
        )["summary"],
    }

    report = {
        "scanned_at_utc": int(time.time()),
        "requested_top_n": top_n,
        "loaded_pairs": len(arr_map),
        "mature_2_5y_plus_pairs": len(mature_pairs),
        "is_winner_pairs_count": len(is_winners),
        "mature_is_winner_pairs_count": len(mature_is_winners),
        "span_days": round(span_days, 2),
        "span_years": round(span_days / 365.0, 2),
        "oos_days": round(oos_days, 2),
        "initial_equity_usd": cfg.initial_equity_usd,
        "max_leverage": cfg.risk.max_leverage,
        "dynamic_leverage_enabled": cfg.risk.dynamic_leverage_enabled,
        "portfolio_benchmarks": configs,
        "top_15_mature_3y_pairs": [r for r in pair_stats if r["years_history"] >= 2.5][:15],
        "top_15_overall_pairs": pair_stats[:15],
        "bottom_5_pairs": pair_stats[-5:] if len(pair_stats) >= 5 else [],
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Scan and backtest top 100 24/7 Binance USDT perpetual pairs")
    p.add_argument("--top", type=int, default=100)
    p.add_argument("--days", type=int, default=14)
    p.add_argument("--years", type=int, default=0, help="If >0 (e.g. 3), download full multi-year Vision ZIPs & run Walk-Forward")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--equity", type=float, default=110.0)
    p.add_argument("--max-leverage", type=float, default=15.0)
    args = p.parse_args()

    cfg = SystemConfig.crypto_24_7_desk(initial_equity_usd=args.equity, max_leverage=args.max_leverage)
    if args.years > 0:
        out = cfg.db_path.parent / f"universe_{args.years}y_report.json"
        rep = run_3y_universe_benchmark(top_n=args.top, months=args.years * 12, max_workers=args.workers, cfg=cfg, out_path=out)
    else:
        out = cfg.db_path.parent / "universe_24_7_report.json"
        rep = scan_and_backtest_universe(top_n=args.top, days=args.days, max_workers=args.workers, cfg=cfg, out_path=out)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
