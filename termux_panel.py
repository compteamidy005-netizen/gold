"""Responsive Real-Time Rich + WebSocket Termux TUI for Gold AI Trader."""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import io
import json
import os
import select
import shutil
import sys
import termios
import time
import tty
from typing import Any

import aiohttp
import requests
from rich import box
from rich.console import Console, RenderableType
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
import websockets

from .agent.catchup import run_offline_catchup_and_briefing
from .agent.compounding import RatchetCapitalManager, RatchetCompoundingConfig
from .agent.memory import CausalMemoryStore, make_regime_signature
from .agent.orchestrator import (
    ASSET_PROFILES,
    GoldAITraderAgent,
    apply_playbook_rules,
    evaluate_portfolio_signal,
    route_decision_mode,
    score_trade_candidate,
)
from .agent.paper_broker import PaperBroker
from .agent.period_state import PeriodStateStore
from .agent.risk import (
    AdaptivePeriodGuard,
    RiskEnforcer,
    check_dynamic_pair_correlation,
    classify_entry_execution,
    is_triple_swap_blocked,
)
from .agent.schemas import TradeProposal
from .config import SystemConfig, compute_price_pnl_usd, get_instrument_spec, price_decimals, resolve_partial_tp_tiers
from .data.binance_ingestor import fetch_and_store_depth
from .data.macro_ingestor import sync_economic_calendar, sync_macro_news
from .data.store import Bar, MarketStore
from .data.sync import sync_all
from .data.xauusd_ingestor import (
    SWISSQUOTE_URLS,
    SWISSQUOTE_XAUUSD_URL,
    SpotCandleBuilder,
    fetch_forex_bbo,
    fetch_xauusd_bbo,
    is_forex_weekend_closed,
    load_mtf_inputs_for_symbol,
    next_forex_open_info,
    parse_swissquote_bbo,
)
from .engine.mtf import CausalMTFBuilder
from .engine.quant_tools import (
    analyze_macro_regime,
    analyze_news_and_calendar,
    analyze_structure_mtf,
    compute_atr,
    get_pair_news_profile,
)
from .utils.termux_notifier import TermuxNotifier

SYMBOLS = ["EURUSD", "USDCAD", "USDJPY", "EURGBP", "EURJPY", "GBPUSD"]
ALL_FX_SYMBOLS = ["EURUSD", "USDCAD", "USDJPY", "EURGBP", "EURJPY", "GBPUSD", "AUDUSD", "USDCHF", "GBPJPY"]
ALL_SUPPORTED_SYMBOLS = ["EURUSD", "USDCAD", "USDJPY", "EURGBP", "AUDUSD", "USDCHF", "GBPUSD", "EURJPY", "GBPJPY", "XAUUSD", "PAXGUSDT", "GC_F"]
TIMEFRAMES = ["5m", "15m", "1h", "4h", "1d"]
BINANCE_WS_BASE = "wss://stream.binance.com:9443/stream?streams="


def _is_spot_bbo(symbol: str) -> bool:
    return symbol.upper() in SWISSQUOTE_URLS


def _fmt_px(symbol: str, val: float | None, with_currency: bool = True) -> str:
    if val is None:
        return "--"
    spec = get_instrument_spec(symbol)
    v = float(val)
    if spec.asset_class == "FOREX":
        return f"{v:.{spec.price_decimals}f}"
    prefix = "$" if with_currency else ""
    return f"{prefix}{v:.{spec.price_decimals}f}"


def _fmt_spr(symbol: str, spr: float | None) -> str:
    if spr is None:
        return "--"
    spec = get_instrument_spec(symbol)
    v = float(spr)
    if spec.asset_class == "FOREX":
        return f"{v / spec.pip_size:.1f}p"
    return f"${v:.2f}"


def _fmt_size(symbol: str, qty: float) -> str:
    spec = get_instrument_spec(symbol)
    if spec.asset_class == "FOREX":
        return f"{int(round(qty))}u"
    return f"{qty:g}oz"


def _fmt_ts(ts: int | None) -> str:
    if not ts:
        return "--"
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%m-%d %H:%M")


def _fmt_hms(ts_ms: int | float | None) -> str:
    if not ts_ms:
        return "--:--:--"
    return datetime.fromtimestamp(ts_ms / 1000.0).strftime("%H:%M:%S")


def _bias_style(label: str) -> str:
    if label in ("BULLISH", "LONG", "ACTIVE", "GOOD_PROCESS_WIN", "GLOBAL_DEMAND_BULLISH", "CLEAR", "BUY"):
        return "bold #16c784"
    if label in (
        "BEARISH",
        "SHORT",
        "REVOKED",
        "STOP_LOSS",
        "GLOBAL_SELLING_BEARISH",
        "PRE_NEWS_BLACKOUT",
        "IN_RELEASE_SPIKE",
        "SELL",
    ):
        return "bold #ea3943"
    return "bold #f59e0b"


@dataclass
class PairState:
    """Real-time quote, MTF analytics, and AI state for a single traded pair."""

    symbol: str
    last_price: float = 0.0
    prev_price: float = 0.0
    price_dir: int = 0
    open_24h_ref: float = 0.0
    last_tick_ms: int = 0
    best_bid: float = 0.0
    best_ask: float = 0.0
    spread: float = 0.0
    bids: list[tuple[float, float]] = field(default_factory=list)
    asks: list[tuple[float, float]] = field(default_factory=list)
    trades: deque[tuple[int, float, float, bool]] = field(default_factory=lambda: deque(maxlen=40))
    trade_timestamps_ms: deque[int] = field(default_factory=lambda: deque(maxlen=600))
    cvd_session: float = 0.0
    live_bar: Bar | None = None
    kline_close_ms: int = 0

    ws_connected: bool = False
    ws_status: str = "CONNEXION..."
    ws_msgs: int = 0

    bars_by_tf: dict[str, list[Bar]] = field(default_factory=dict)
    struct: dict[str, Any] = field(default_factory=dict)
    episodes: list[dict[str, Any]] = field(default_factory=list)
    as_of_ts: int = 0
    spot_meta: dict[str, Any] = field(default_factory=dict)
    spot_profiles: list[dict[str, Any]] = field(default_factory=list)

    brain_running: bool = False
    brain_status: str = "PRÊT"
    brain_last_ts: float = 0.0
    brain_last_price: float = 0.0
    brain_last_action: str = ""
    brain_last_confidence: float = 0.0
    brain_last_thesis: str = ""
    pending_brain_reason: str = ""


@dataclass
class LiveMarketState:
    """Shared real-time multi-pair market + DB state mutated by async streams and read by Rich Live."""

    symbol: str = "EURUSD"
    chart_tf: str = "15m"
    view_mode: str = "auto"  # auto | live | book | mtf | ai

    # Focused-pair live quote / stream fields (kept mirrored with state.pairs[state.symbol])
    last_price: float = 0.0
    prev_price: float = 0.0
    price_dir: int = 0
    open_24h_ref: float = 0.0
    last_tick_ms: int = 0
    best_bid: float = 0.0
    best_ask: float = 0.0
    spread: float = 0.0
    bids: list[tuple[float, float]] = field(default_factory=list)
    asks: list[tuple[float, float]] = field(default_factory=list)
    trades: deque[tuple[int, float, float, bool]] = field(default_factory=lambda: deque(maxlen=40))
    trade_timestamps_ms: deque[int] = field(default_factory=lambda: deque(maxlen=600))
    cvd_session: float = 0.0
    live_bar: Bar | None = None
    kline_close_ms: int = 0

    ws_connected: bool = False
    ws_status: str = "CONNEXION..."
    ws_msgs: int = 0
    sync_status: str = ""
    stream_generation: int = 0

    # Antigravity live analytical brain state (agy -p)
    brain_auto: bool = True
    brain_running: bool = False
    brain_status: str = "PRÊT"
    brain_last_ts: float = 0.0
    brain_last_price: float = 0.0
    brain_last_action: str = ""
    brain_last_confidence: float = 0.0
    brain_last_thesis: str = ""
    brain_conv_id: str = ""
    pending_brain_reason: str = ""
    last_full_sync_ts: float = 0.0
    use_agy: bool = False

    # Cached SQLite + quant analytics (updated asynchronously in background)
    bars_by_tf: dict[str, list[Bar]] = field(default_factory=dict)
    struct: dict[str, Any] = field(default_factory=dict)
    macro: dict[str, Any] = field(default_factory=dict)
    news_cal: dict[str, Any] = field(default_factory=dict)
    acct: dict[str, Any] = field(default_factory=dict)
    open_pos: list[dict[str, Any]] = field(default_factory=list)
    pending_pos: list[dict[str, Any]] = field(default_factory=list)
    closed_pos: list[dict[str, Any]] = field(default_factory=list)
    episodes: list[dict[str, Any]] = field(default_factory=list)
    rules: list[dict[str, Any]] = field(default_factory=list)
    readiness: dict[str, Any] = field(default_factory=dict)
    as_of_ts: int = 0
    last_db_refresh: float = 0.0
    spot_meta: dict[str, Any] = field(default_factory=dict)
    spot_profiles: list[dict[str, Any]] = field(default_factory=list)

    # Simultaneous per-pair states across the whole desk
    pairs: dict[str, PairState] = field(default_factory=dict)
    custom_symbols: list[str] = field(default_factory=list)
    funnel_log: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=40))


def _append_funnel_event(
    cfg: SystemConfig,
    state: LiveMarketState | None,
    symbol: str,
    stage: str,
    status: str,
    reason: str,
    detail: str = "",
) -> dict[str, Any]:
    """Record structured decision-funnel telemetry (`night.log` style: no trade or skip without reason)."""
    ev = {
        "ts_utc": int(time.time()),
        "symbol": str(symbol).upper(),
        "stage": stage,
        "status": status,
        "reason": str(reason),
        "detail": str(detail)[:90],
    }
    if state is not None:
        state.funnel_log.appendleft(ev)
    try:
        fpath = cfg.db_path.parent / "funnel.jsonl"
        fpath.parent.mkdir(parents=True, exist_ok=True)
        with fpath.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    except Exception:
        pass
    return ev


def _load_recent_funnel_events(cfg: SystemConfig, limit: int = 12) -> list[dict[str, Any]]:
    fpath = cfg.db_path.parent / "funnel.jsonl"
    if not fpath.is_file():
        return []
    try:
        lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]
        out: list[dict[str, Any]] = []
        for ln in reversed(lines):
            if ln.strip():
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    out.append(obj)
        return out
    except Exception:
        return []


def _active_symbols(state: LiveMarketState) -> list[str]:
    """Return all pairs shown/monitored simultaneously (6 calibrated Forex pairs + custom/focused symbol)."""
    base = list(state.custom_symbols) if state.custom_symbols else list(SYMBOLS)
    if state.symbol in base:
        return base
    return [state.symbol, *base]


def _ensure_pair(state: LiveMarketState, symbol: str) -> PairState:
    ps = state.pairs.get(symbol)
    if ps is None:
        ps = PairState(symbol=symbol)
        state.pairs[symbol] = ps
    return ps


def _sync_pair_to_focused_state(state: LiveMarketState, symbol: str | None = None) -> None:
    """Mirror the focused PairState onto top-level LiveMarketState fields for compatibility."""
    sym = symbol or state.symbol
    if sym != state.symbol:
        return
    ps = state.pairs.get(sym)
    if ps is None:
        return
    state.last_price = ps.last_price
    state.prev_price = ps.prev_price
    state.price_dir = ps.price_dir
    state.open_24h_ref = ps.open_24h_ref
    state.last_tick_ms = ps.last_tick_ms
    state.best_bid = ps.best_bid
    state.best_ask = ps.best_ask
    state.spread = ps.spread
    state.bids = ps.bids
    state.asks = ps.asks
    state.trades = ps.trades
    state.trade_timestamps_ms = ps.trade_timestamps_ms
    state.cvd_session = ps.cvd_session
    state.live_bar = ps.live_bar
    state.kline_close_ms = ps.kline_close_ms
    state.ws_connected = ps.ws_connected
    state.ws_status = ps.ws_status
    state.bars_by_tf = ps.bars_by_tf
    state.struct = ps.struct
    state.as_of_ts = ps.as_of_ts
    state.spot_meta = ps.spot_meta
    state.spot_profiles = ps.spot_profiles
    state.brain_running = any(p.brain_running for p in state.pairs.values()) or state.brain_running
    state.brain_status = ps.brain_status
    state.brain_last_ts = ps.brain_last_ts
    state.brain_last_price = ps.brain_last_price
    state.brain_last_action = ps.brain_last_action
    state.brain_last_confidence = ps.brain_last_confidence
    state.brain_last_thesis = ps.brain_last_thesis


def _pair_price(state: LiveMarketState, symbol: str) -> float:
    """Return latest live or cached close price for any pair."""
    ps = state.pairs.get(symbol)
    if ps is not None:
        if ps.last_price > 0:
            return ps.last_price
        c = float(ps.struct.get("liquidity_and_session", {}).get("current_price") or 0.0)
        if c > 0:
            return c
        b15 = ps.bars_by_tf.get("15m") or []
        if b15:
            return float(b15[-1].close)
    if symbol == state.symbol:
        return state.last_price or float(state.struct.get("liquidity_and_session", {}).get("current_price") or 0.0)
    return 0.0


def _live_quote_usd_rate(state: LiveMarketState, symbol: str) -> float | None:
    """Compute live USD conversion rate for cross-currency pairs (e.g. EURGBP via GBPUSD)."""
    clean = symbol.replace("/", "").replace("_", "").upper()
    if clean.endswith("GBP"):
        gbp_px = _pair_price(state, "GBPUSD")
        return gbp_px if gbp_px > 0 else None
    if clean.endswith("JPY"):
        jpy_px = _pair_price(state, "USDJPY")
        return (1.0 / jpy_px) if jpy_px > 0 else None
    return None


def _load_pair_snapshot_sync(symbol: str, cfg: SystemConfig, store: MarketStore) -> dict[str, Any]:
    """Load MTF structure and latest episodes for a single symbol."""
    bundle = load_mtf_inputs_for_symbol(store, symbol, limit_intraday=350, limit_daily=150)
    mb = bundle["mtf_bars"]
    cb = bundle["chart_bars"]
    b15 = mb["15m"]
    b1h = mb["1h"]
    if not b15 and not b1h:
        return {"empty": True, "symbol": symbol}

    mtf = CausalMTFBuilder(symbol, b15, mb["5m"], b1h, mb["1d"])
    as_of = (b15[-1].ts_utc + 900) if b15 else (b1h[-1].ts_utc + 3600)
    snap = mtf.snapshot(as_of, lookback=120)
    struct = analyze_structure_mtf(snap, cfg)

    with store.connect() as conn:
        ep_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM episodes WHERE symbol = ? ORDER BY ts_utc DESC LIMIT 4",
                (symbol,),
            ).fetchall()
        ]

    bars_by_tf = (
        {"5m": cb["5m"], "15m": cb["15m"], "1h": cb["1h"], "4h": [], "1d": cb["1d"]}
        if symbol == "XAUUSD"
        else {"5m": snap.bars_5m, "15m": snap.bars_15m, "1h": snap.bars_1h, "4h": snap.bars_4h, "1d": snap.bars_1d}
    )
    return {
        "empty": False,
        "symbol": symbol,
        "bars_by_tf": bars_by_tf,
        "struct": struct,
        "episodes": ep_rows,
        "as_of_ts": as_of,
        "spot_meta": {
            "spot_counts": bundle["spot_counts"],
            "mtf_proxy_used": bundle["mtf_proxy_used"],
            "mtf_source": bundle["mtf_source"],
            "gc_last_price": bundle["gc_last_price"],
            "paxg_last_price": bundle["paxg_last_price"],
        },
    }


def _load_shared_context_sync(
    cfg: SystemConfig, store: MarketStore, ref_symbol: str, as_of: int
) -> dict[str, Any]:
    """Load shared macro, news calendar, account, positions, rules, and portfolio episodes."""
    broker = PaperBroker(cfg.db_path, cfg)
    macro = analyze_macro_regime(store, ref_symbol, as_of)
    news_cal = analyze_news_and_calendar(store, as_of, cfg, symbol=ref_symbol)
    acct = broker.get_account_state(as_of)
    readiness = CausalMemoryStore(cfg.db_path).get_forward_readiness()

    with store.connect() as conn:
        open_pos = [
            dict(r)
            for r in conn.execute("SELECT * FROM paper_positions WHERE status = 'OPEN' ORDER BY entry_ts DESC").fetchall()
        ]
        pending_pos = [
            dict(r)
            for r in conn.execute("SELECT * FROM paper_positions WHERE status = 'PENDING' ORDER BY entry_ts DESC").fetchall()
        ]
        closed_pos = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM paper_positions WHERE status = 'CLOSED' ORDER BY exit_ts DESC LIMIT 6"
            ).fetchall()
        ]
        ep_rows = [
            dict(r)
            for r in conn.execute("SELECT * FROM episodes ORDER BY ts_utc DESC LIMIT 10").fetchall()
        ]
        rule_rows = [dict(r) for r in conn.execute("SELECT * FROM semantic_rules ORDER BY created_ts DESC LIMIT 4").fetchall()]

    return {
        "macro": macro,
        "news_cal": news_cal,
        "acct": acct,
        "open_pos": open_pos,
        "pending_pos": pending_pos,
        "closed_pos": closed_pos,
        "all_episodes": ep_rows,
        "rules": rule_rows,
        "readiness": readiness,
        "funnel_log": _load_recent_funnel_events(cfg, limit=12),
    }


def _load_db_snapshot_sync(symbol: str, cfg: SystemConfig) -> dict[str, Any]:
    """Load real SQLite bars, MTF, Macro, News, PaperBroker and Episodes synchronously (single-symbol compat)."""
    store = MarketStore(cfg.db_path)
    pair_data = _load_pair_snapshot_sync(symbol, cfg, store)
    if pair_data.get("empty"):
        return {"empty": True}
    shared = _load_shared_context_sync(cfg, store, symbol, int(pair_data["as_of_ts"]))
    return {**pair_data, **shared}


def _load_multi_db_snapshot_sync(symbols: list[str], focused_symbol: str, cfg: SystemConfig) -> dict[str, Any]:
    """Load real SQLite MTF snapshots for all traded pairs simultaneously plus shared desk context."""
    store = MarketStore(cfg.db_path)
    pairs_data: dict[str, dict[str, Any]] = {}
    max_as_of = 0
    for sym in symbols:
        pdata = _load_pair_snapshot_sync(sym, cfg, store)
        if not pdata.get("empty"):
            pairs_data[sym] = pdata
            max_as_of = max(max_as_of, int(pdata["as_of_ts"]))
    if not pairs_data:
        return {"empty": True}
    ref_sym = focused_symbol if focused_symbol in pairs_data else next(iter(pairs_data))
    shared = _load_shared_context_sync(cfg, store, ref_sym, max_as_of or int(time.time()))
    return {
        "empty": False,
        "focused_symbol": ref_sym,
        "pairs": pairs_data,
        "as_of_ts": max_as_of,
        **shared,
    }


def _apply_pair_data(ps: PairState, pdata: dict[str, Any]) -> None:
    if pdata.get("empty"):
        return
    ps.bars_by_tf = pdata["bars_by_tf"]
    ps.struct = pdata["struct"]
    ps.episodes = pdata.get("episodes", [])
    ps.as_of_ts = int(pdata["as_of_ts"])
    ps.spot_meta = pdata.get("spot_meta", {})

    if ps.last_price <= 0 and not _is_spot_bbo(ps.symbol):
        px = float(ps.struct.get("liquidity_and_session", {}).get("current_price") or 0.0)
        ps.last_price = px
        ps.prev_price = px
    if ps.open_24h_ref <= 0:
        b15 = ps.bars_by_tf.get("15m") or []
        if len(b15) >= 96:
            ps.open_24h_ref = b15[-96].close
        elif b15:
            ps.open_24h_ref = b15[0].open
    if ps.episodes and not ps.brain_last_action:
        latest = ps.episodes[0]
        ps.brain_last_action = str(latest.get("action") or "WAIT")
        ps.brain_last_confidence = float(latest.get("confidence") or 0.0)
        try:
            ps.brain_last_thesis = str(json.loads(latest["proposal_json"]).get("thesis_summary") or "")
        except Exception:
            pass
        if not ps.brain_running:
            ps.brain_status = f"{ps.brain_last_action} {int(ps.brain_last_confidence * 100)}%"
    elif not ps.episodes and not ps.brain_running:
        ps.brain_last_action = ""
        ps.brain_last_confidence = 0.0
        ps.brain_last_thesis = ""
        ps.brain_status = "PRÊT"


def _apply_snapshot_to_state(state: LiveMarketState, data: dict[str, Any]) -> None:
    if data.get("empty"):
        return
    state.macro = data["macro"]
    state.news_cal = data["news_cal"]
    state.acct = data["acct"]
    state.open_pos = data["open_pos"]
    state.pending_pos = data.get("pending_pos", [])
    state.closed_pos = data["closed_pos"]
    state.rules = data["rules"]
    state.readiness = data.get("readiness", {})
    if not state.funnel_log and data.get("funnel_log"):
        for fev in data["funnel_log"]:
            state.funnel_log.append(fev)
    state.last_db_refresh = time.time()

    if "pairs" in data:
        for sym, pdata in data["pairs"].items():
            ps = _ensure_pair(state, sym)
            _apply_pair_data(ps, pdata)
        state.episodes = data.get("all_episodes") or []
        _sync_pair_to_focused_state(state, state.symbol)
        state.as_of_ts = int(data.get("as_of_ts") or state.as_of_ts)
    else:
        sym = str(data.get("symbol") or state.symbol)
        ps = _ensure_pair(state, sym)
        _apply_pair_data(ps, data)
        state.episodes = data.get("all_episodes") or data.get("episodes") or []
        _sync_pair_to_focused_state(state, sym)


def _total_unrealized_pnl(state: LiveMarketState) -> float:
    unreal = 0.0
    for p in state.open_pos:
        psym = str(p["symbol"])
        px = _pair_price(state, psym)
        if px > 0:
            unreal += compute_price_pnl_usd(
                psym,
                str(p["direction"]),
                float(p["entry_fill"]),
                px,
                float(p["size_oz"]),
                quote_usd_rate=_live_quote_usd_rate(state, psym),
            )
    return unreal


def _pair_pct_24h(ps: PairState | None, px: float, open_ref: float = 0.0) -> float:
    ref = (ps.open_24h_ref if ps is not None else 0.0) or open_ref
    return ((px - ref) / ref * 100.0) if ref > 0 and px > 0 else 0.0


def _tf_bias_glyph(bias: str) -> Text:
    b = str(bias or "NEUTRAL").upper()
    if b == "BULLISH":
        return Text("▲", style="bold #16c784")
    if b == "BEARISH":
        return Text("▼", style="bold #ea3943")
    return Text("•", style="bold #f59e0b")


def _tf_bias_short(bias: str) -> str:
    b = str(bias or "NEUTRAL").upper()
    return {"BULLISH": "BULL", "BEARISH": "BEAR", "NEUTRAL": "NEUT"}.get(b, b[:4])


def _render_header(state: LiveMarketState, cols: int, compact_rows: bool = False) -> Panel:
    syms = _active_symbols(state)
    acct = state.acct
    liq = state.struct.get("liquidity_and_session", {})
    px = _pair_price(state, state.symbol)
    live_cnt = sum(1 for s in syms if (state.pairs.get(s) and state.pairs[s].ws_connected))

    if live_cnt > 0:
        status_badge = f"[bold #16c784]● {live_cnt}/{len(syms)} LIVE[/]"
    elif state.ws_connected:
        status_badge = "[bold #16c784]● LIVE[/]"
    elif state.ws_status:
        st_lbl = f"SPOT {state.ws_status}" if (_is_spot_bbo(state.symbol) and "SPOT" not in state.ws_status) else state.ws_status
        status_badge = f"[bold #f59e0b]● {st_lbl}[/]"
    else:
        status_badge = "[bold #f59e0b]● SPOT CACHE[/]" if _is_spot_bbo(state.symbol) else "[bold #f59e0b]● CACHE[/]"

    tf_sec_map = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
    tf_s = tf_sec_map.get(state.chart_tf, 900)
    close_ms = state.kline_close_ms or (int(time.time() // tf_s + 1) * tf_s * 1000)
    rem_s = max(0, int((close_ms - time.time() * 1000) // 1000))
    rem_str = f"{rem_s // 60:02d}:{rem_s % 60:02d}" if rem_s < 3600 else f"{rem_s // 3600}h{(rem_s % 3600) // 60:02d}"

    unreal = _total_unrealized_pnl(state)
    eq = float(acct.get("current_equity_usd") or 10.0) + unreal
    day_pnl = float(acct.get("daily_pnl_usd") or 0.0) + unreal
    sess = liq.get("session", "--")
    short_sess = sess.replace("_KILLZONE", "").replace("LONDON_OPEN", "LDN")
    cal_st = str((state.news_cal or {}).get("calendar_status") or "CLEAR")

    brain_prefix = "AGY" if state.use_agy else "IA"
    running_syms = [s for s in syms if (state.pairs.get(s) and state.pairs[s].brain_running)]
    if running_syms:
        brain_badge = f"[bold #f59e0b]{brain_prefix}:{running_syms[0]}...[/]"
    elif state.brain_running:
        brain_badge = f"[bold #f59e0b]{brain_prefix}:ANALYSE...[/]"
    else:
        brain_badge = f"[{_bias_style(state.brain_last_action or 'NEUTRAL')}]{brain_prefix}:{state.brain_status}[/]"

    txt = Text()
    if cols < 140:
        if cols < 84:
            if live_cnt > 0:
                short_badge = f"[bold #16c784]●{live_cnt}/{len(syms)} LIVE[/]" if cols >= 60 else f"[bold #16c784]●{live_cnt}/{len(syms)}[/]"
            elif state.ws_connected:
                short_badge = "[bold #16c784]●LIVE[/]"
            else:
                raw_st = state.ws_status or ("SPOT CACHE" if _is_spot_bbo(state.symbol) else "CACHE")
                short_st = (
                    raw_st.replace("CONNEXION...", "SYNC")
                    .replace("WEEKEND FERMÉ", "WKND")
                    .replace("RECONNEXION...", "RETRY")
                )
                if _is_spot_bbo(state.symbol) and "SPOT" not in short_st:
                    short_st = f"SPOT {short_st}"
                short_badge = f"[bold #f59e0b]●{short_st[:10]}[/]"
            eq_tag = f" [bold #f5b942]${eq:.2f}[/]" if compact_rows else ""
            l1 = Text.from_markup(
                f"[bold #f5b942]DESK {len(syms)}P[/] {short_badge} {brain_badge if cols >= 62 else ''}{eq_tag}"
            )
            if cols >= 62:
                l2 = Text.from_markup(
                    f"[bold]{state.symbol}[/] {_fmt_px(state.symbol, px, False)} · [#38bdf8]{short_sess}[/] · Cal [{_bias_style(cal_st)}]{cal_st}[/] · ⏱{rem_str}"
                )
            else:
                l2 = Text.from_markup(
                    f"[bold]{state.symbol}[/] {_fmt_px(state.symbol, px, False)} · {brain_badge} · ⏱{rem_str}"
                )
        else:
            eq_tag = f" · Capital [bold #f5b942]${eq:.2f}[/]" if compact_rows else ""
            l1 = Text.from_markup(
                f"[bold #f5b942]◈ MULTI-DESK · {len(syms)} PAIRES ({state.chart_tf})[/]  {status_badge}  {brain_badge}  [dim]⏱ {rem_str}[/]{eq_tag}"
            )
            l2 = Text.from_markup(
                f"Focus [bold #f5b942]{state.symbol}[/] {_fmt_px(state.symbol, px)} · Session [#38bdf8]{short_sess}[/] · Cal [{_bias_style(cal_st)}]{cal_st}[/] · MAJ {_fmt_ts(state.as_of_ts)}"
            )
        txt.append(l1)
        txt.append("\n")
        txt.append(l2)
        if not compact_rows:
            l3 = Text.from_markup(
                f"Capital [bold #f5b942]${eq:.2f}[/] (Jour [bold]{day_pnl:+.2f}$[/]) · Pos [bold]{len(state.open_pos)}[/]/4 · Ordres {len(state.pending_pos)}"
            )
            txt.append("\n")
            txt.append(l3)
    else:
        grid = Table.grid(expand=True)
        grid.add_column(ratio=1)
        grid.add_column(ratio=1)
        grid.add_row(
            f"[bold #f5b942]◈ TRADER AI · DESK SIMULTANÉ {len(syms)} PAIRES ({state.chart_tf})[/]  {status_badge}  {brain_badge}  [dim]⏱ {rem_str}[/]",
            f"[right]Focus: [bold #f5b942]{state.symbol}[/] {_fmt_px(state.symbol, px)} · MAJ {_fmt_ts(state.as_of_ts)}[/right]",
        )
        grid.add_row(
            f"Session: [bold #38bdf8]{sess}[/] · Cal: [{_bias_style(cal_st)}]{cal_st}[/] · Mode: [{'Auto ON' if state.brain_auto else 'Manuel'}]",
            f"[right]Capital: [bold #f5b942]${eq:.2f}[/] (Jour {day_pnl:+.2f}$, Pos {len(state.open_pos)}/4, Ord {len(state.pending_pos)})[/right]",
        )
        return Panel(grid, box=box.ROUNDED, border_style="#f5b942", padding=(0, 1))

    return Panel(txt, box=box.ROUNDED, border_style="#f5b942", padding=(0, 1))


def _compute_live_pair_edge(sym: str, struct: dict[str, Any], spread: float, conf: float) -> int:
    """Compute real-time deterministic 0..100 Edge Rank score from MTF alignment, Sweep/Regime, spread & confidence."""
    if not struct:
        return 0
    tfs = struct.get("timeframes", {})
    b1d = str(tfs.get("1d", {}).get("bias") or "NEUTRAL").upper()
    b4h = str(tfs.get("4h", {}).get("bias") or "NEUTRAL").upper()
    b1h = str(tfs.get("1h", {}).get("bias") or "NEUTRAL").upper()
    b15 = str(tfs.get("15m", {}).get("bias") or "NEUTRAL").upper()
    htf = [b for b in (b1d, b4h, b1h) if b in ("BULL", "BULLISH", "BEAR", "BEARISH")]
    bull_n = sum(1 for b in htf if b.startswith("BULL"))
    bear_n = sum(1 for b in htf if b.startswith("BEAR"))
    top_n = max(bull_n, bear_n)

    score = 10
    if top_n == 3:
        score += 32
    elif top_n == 2:
        score += 18
    elif top_n == 1:
        score += 8

    sig = str(struct.get("sweep_mss", {}).get("signal") or "NONE")
    reg = str(struct.get("market_regime", {}).get("regime") or "")
    if sig != "NONE":
        score += 30
    elif reg == "COMPRESSION":
        score += 16
    elif reg == "RANGING" and sym == "USDJPY":
        score += 16
    elif reg == "TRENDING":
        score += 10

    if b15 in ("BULL", "BULLISH", "BEAR", "BEARISH") and b15[:4] == b1h[:4]:
        score += 10

    spec = get_instrument_spec(sym)
    if spread > 0:
        if spread <= 0.5 * spec.max_allowed_spread:
            score += 10
        elif spread <= spec.max_allowed_spread:
            score += 5
        else:
            score = max(0, score - 15)

    score += int(round(max(0.0, min(1.0, float(conf or 0.0))) * 8.0))
    return max(0, min(100, int(score)))


def _format_position_tp_roadmap(pos: dict[str, Any], cfg: SystemConfig | None = None, compact: bool = False) -> Text | None:
    """Render exact TP1 / TP2 / TP3 target prices and stage checkmarks for an active or pending position."""
    sym = str(pos.get("symbol") or "")
    direction = str(pos.get("direction") or "")
    entry = float(pos.get("entry_fill") or 0.0)
    sl = float(pos.get("stop_loss") or 0.0)
    init_sl = float(pos.get("initial_stop_loss") or sl)
    tp3 = float(pos.get("take_profit") or 0.0)
    if not sym or entry <= 0 or tp3 <= 0 or direction not in ("LONG", "SHORT"):
        return None
    init_risk = abs(entry - init_sl)
    if init_risk <= 1e-9:
        return None
    eff_cfg = cfg or SystemConfig.forex_desk()
    tiers = resolve_partial_tp_tiers(eff_cfg.strategy)
    if not tiers:
        return None
    stg_done = int(pos.get("partial_done") or 0)
    is_long = direction == "LONG"
    parts: list[str] = []
    rem_pct = 1.0
    for idx, (trg_r, frac, _) in enumerate(tiers):
        px_t = (entry + trg_r * init_risk) if is_long else (entry - trg_r * init_risk)
        rem_pct -= frac
        pct_i = int(round(frac * 100))
        mark = "[bold #16c784]✓[/]" if stg_done > idx else f"[dim]({pct_i}%)[/]"
        parts.append(f"TP{idx + 1} [bold]{_fmt_px(sym, px_t, False)}[/]{mark}")
    rem_i = max(0, int(round(rem_pct * 100)))
    parts.append(f"TP{len(tiers) + 1} [bold #16c784]{_fmt_px(sym, tp3, False)}[/][dim]({rem_i}%)[/]")
    prefix = f"[dim]{sym}:[/] " if compact else f"[dim]↳ {sym}[/] "
    return Text.from_markup(prefix + " · ".join(parts))


def _render_pairs_matrix_panel(state: LiveMarketState, panel_w: int, panel_h: int | None = None) -> Panel:
    """Render simultaneous live status matrix for ALL traded pairs (no chart)."""
    syms = _active_symbols(state)
    compact = panel_w < 64
    mid_compact = 64 <= panel_w < 84
    medium = 84 <= panel_w < 104

    open_by_sym: dict[str, dict[str, Any]] = {str(p["symbol"]): p for p in state.open_pos}
    pend_by_sym: dict[str, dict[str, Any]] = {str(p["symbol"]): p for p in state.pending_pos}

    tbl = Table(
        box=box.SIMPLE if (compact or mid_compact or len(syms) >= 5) else box.SIMPLE_HEAVY,
        expand=True,
        pad_edge=False if len(syms) >= 5 else True,
        padding=(0, 0) if compact else (0, 1),
    )
    if compact:
        tbl.add_column("Paire", no_wrap=True)
        tbl.add_column("Prix", justify="right", no_wrap=True)
        tbl.add_column("Spr", justify="right", no_wrap=True)
        tbl.add_column("D415", justify="center", no_wrap=True)
        tbl.add_column("IA", justify="right", no_wrap=True)
    elif mid_compact:
        tbl.add_column("Paire", no_wrap=True)
        tbl.add_column("Prix", justify="right", no_wrap=True)
        tbl.add_column("Spr", justify="right", no_wrap=True)
        tbl.add_column("D415", justify="center", no_wrap=True)
        tbl.add_column("Rég", no_wrap=True)
        tbl.add_column("IA / État", justify="right", no_wrap=True)
    elif medium:
        tbl.add_column("Paire", no_wrap=True)
        tbl.add_column("Prix", justify="right", no_wrap=True)
        tbl.add_column("24h", justify="right", no_wrap=True)
        tbl.add_column("Spr", justify="right", no_wrap=True)
        tbl.add_column("1D/4H/1H/15", justify="center", no_wrap=True)
        tbl.add_column("Rég·Edge", no_wrap=True)
        tbl.add_column("IA / État", justify="right", no_wrap=True)
    else:
        tbl.add_column("Paire", no_wrap=True)
        tbl.add_column("Bid / Ask", justify="right", no_wrap=True)
        tbl.add_column("Spr", justify="right", no_wrap=True)
        tbl.add_column("24h", justify="right", no_wrap=True)
        tbl.add_column("1W", justify="center", no_wrap=True)
        tbl.add_column("1D", justify="center", no_wrap=True)
        tbl.add_column("4H", justify="center", no_wrap=True)
        tbl.add_column("1H", justify="center", no_wrap=True)
        tbl.add_column("15m", justify="center", no_wrap=True)
        tbl.add_column("Rég · Edge", no_wrap=True)
        tbl.add_column("IA / Position", justify="right", no_wrap=True)

    best_sym = ""
    best_edge = -1
    for sym in syms:
        ps = state.pairs.get(sym)
        if ps is None and sym == state.symbol:
            struct = state.struct
            px = state.last_price or float(struct.get("liquidity_and_session", {}).get("current_price") or 0.0)
            pdir = state.price_dir
            bid, ask, spr = state.best_bid, state.best_ask, state.spread
            pct_24 = _pair_pct_24h(None, px, state.open_24h_ref)
            b_run = state.brain_running
            b_act = state.brain_last_action or "WAIT"
            b_conf = state.brain_last_confidence
        else:
            struct = ps.struct if ps else {}
            px = _pair_price(state, sym)
            pdir = ps.price_dir if ps else 0
            bid = ps.best_bid if ps else 0.0
            ask = ps.best_ask if ps else 0.0
            spr = ps.spread if ps else 0.0
            pct_24 = _pair_pct_24h(ps, px)
            b_run = ps.brain_running if ps else False
            b_act = (ps.brain_last_action or "WAIT") if ps else "WAIT"
            b_conf = ps.brain_last_confidence if ps else 0.0

        tfs = struct.get("timeframes", {})
        reg = str(struct.get("market_regime", {}).get("regime") or "--")
        sig = str(struct.get("sweep_mss", {}).get("signal") or "NONE")
        edge_val = _compute_live_pair_edge(sym, struct, spr, b_conf)
        if edge_val > best_edge:
            best_edge = edge_val
            best_sym = sym
        edge_col = "#16c784" if edge_val >= 75 else ("#f5b942" if edge_val >= 50 else "#38bdf8")
        is_focus = sym == state.symbol

        arrow = "▲" if pdir > 0 else ("▼" if pdir < 0 else "·")
        px_col = "#16c784" if pdir > 0 else ("#ea3943" if pdir < 0 else "#f5b942")
        pct_col = "#16c784" if pct_24 >= 0 else "#ea3943"

        sym_cell = Text()
        sym_cell.append("▶" if is_focus else " ", style="bold #f5b942")
        sym_cell.append(sym, style="bold #f5b942" if is_focus else "bold")

        mtf_glyphs = Text()
        for tfk in ("1d", "4h", "1h", "15m"):
            mtf_glyphs.append(_tf_bias_glyph(tfs.get(tfk, {}).get("bias", "NEUTRAL")))

        if sym in open_by_sym:
            op = open_by_sym[sym]
            unr = (
                compute_price_pnl_usd(
                    sym,
                    str(op["direction"]),
                    float(op["entry_fill"]),
                    px,
                    float(op["size_oz"]),
                    quote_usd_rate=_live_quote_usd_rate(state, sym),
                )
                if px > 0
                else 0.0
            )
            ia_compact = Text(f"O:{unr:+.1f}", style="bold #16c784" if unr >= 0 else "bold #ea3943")
            ia_full = Text(f"OPEN {str(op['direction'])[:1]} {unr:+.2f}$", style="bold #16c784" if unr >= 0 else "bold #ea3943")
        elif sym in pend_by_sym:
            pp = pend_by_sym[sym]
            ia_compact = Text("PEND", style="bold #f59e0b")
            ia_full = Text(f"PEND {pp['direction']} @ {_fmt_px(sym, pp['entry_fill'], False)}", style="bold #f59e0b")
        elif b_run:
            ia_compact = Text("SCAN", style="bold #f59e0b")
            ia_full = Text("ANALYSE...", style="bold #f59e0b")
        else:
            short_act = {"LONG": "LONG", "SHORT": "SHRT", "WAIT": "WAIT"}.get(b_act, b_act[:4])
            ia_compact = Text(short_act, style=_bias_style(b_act))
            ia_full = Text(f"{b_act} {int(b_conf * 100)}%", style=_bias_style(b_act))

        px_str = _fmt_px(sym, px, with_currency=False)
        spr_str = _fmt_spr(sym, spr) if bid > 0 else "--"

        if compact:
            tbl.add_row(
                sym_cell,
                Text(f"{px_str}{arrow}", style=px_col),
                Text(spr_str, style="#f5b942" if bid > 0 else "dim"),
                mtf_glyphs,
                ia_compact,
            )
        elif mid_compact:
            reg_short = {"TRENDING": "TREND", "RANGING": "RANGE", "COMPRESSION": "COMP"}.get(reg, reg[:5])
            tbl.add_row(
                sym_cell,
                Text(f"{px_str}{arrow}", style=px_col),
                Text(spr_str, style="#f5b942" if bid > 0 else "dim"),
                mtf_glyphs,
                Text(reg_short, style="#38bdf8"),
                ia_full,
            )
        elif medium:
            reg_short = {"TRENDING": "TRN", "RANGING": "RNG", "COMPRESSION": "CMP"}.get(reg, reg[:3])
            tbl.add_row(
                sym_cell,
                Text(f"{px_str}{arrow}", style=px_col),
                Text(f"{pct_24:+.2f}%", style=pct_col),
                Text(spr_str, style="#f5b942" if bid > 0 else "dim"),
                mtf_glyphs,
                Text(f"{reg_short} E{edge_val}", style=edge_col),
                ia_full,
            )
        else:
            ba_txt = (
                f"{_fmt_px(sym, bid, False)}/{_fmt_px(sym, ask, False)}"
                if bid > 0
                else f"{px_str}{arrow}"
            )
            sig_s = {"BULLISH_SWEEP_MSS": "SW+", "BEARISH_SWEEP_MSS": "SW-", "NONE": ""}.get(sig, sig[:3])
            reg_s = {"TRENDING": "TRN", "RANGING": "RNG", "COMPRESSION": "CMP"}.get(reg, reg[:3])
            re_txt = f"{sig_s or reg_s} E{edge_val}"
            tbl.add_row(
                sym_cell,
                Text(ba_txt, style=px_col),
                Text(spr_str, style="#f5b942" if bid > 0 else "dim"),
                Text(f"{pct_24:+.2f}%", style=pct_col),
                Text(_tf_bias_short(tfs.get("1w", {}).get("bias", "NEUTRAL")), style=_bias_style(tfs.get("1w", {}).get("bias", "NEUTRAL"))),
                Text(_tf_bias_short(tfs.get("1d", {}).get("bias", "NEUTRAL")), style=_bias_style(tfs.get("1d", {}).get("bias", "NEUTRAL"))),
                Text(_tf_bias_short(tfs.get("4h", {}).get("bias", "NEUTRAL")), style=_bias_style(tfs.get("4h", {}).get("bias", "NEUTRAL"))),
                Text(_tf_bias_short(tfs.get("1h", {}).get("bias", "NEUTRAL")), style=_bias_style(tfs.get("1h", {}).get("bias", "NEUTRAL"))),
                Text(_tf_bias_short(tfs.get("15m", {}).get("bias", "NEUTRAL")), style=_bias_style(tfs.get("15m", {}).get("bias", "NEUTRAL"))),
                Text(re_txt, style=edge_col),
                ia_full,
            )

    live_cnt = sum(1 for s in syms if (state.pairs.get(s) and state.pairs[s].ws_connected))
    top_tag = f" · Top {best_sym} E{best_edge}" if (best_sym and best_edge > 0 and not mid_compact) else ""
    title = (
        f"[bold]PAIRES SIMULTANÉES ({len(syms)})[/]"
        if compact
        else f"[bold]MATRICE SIMULTANÉE · TOUTES LES PAIRES ({len(syms)})[/] · [dim]{live_cnt}/{len(syms)} flux live{top_tag}[/]"
    )
    return Panel(tbl, title=title, box=box.ROUNDED, border_style="#2c3a57", padding=(0, 1))


def _render_imbalance_bar(state: LiveMarketState, inner_w: int) -> Text:
    bid_vol = sum(q for _, q in state.bids[:8])
    ask_vol = sum(q for _, q in state.asks[:8])
    tot = bid_vol + ask_vol
    bid_pct = (bid_vol / tot) if tot > 0 else 0.5
    bar_w = max(8, min(28, inner_w - 22))
    filled = int(round(bid_pct * bar_w))
    t = Text()
    t.append(f"BID {bid_pct*100:4.0f}% ", style="bold #16c784")
    t.append("█" * filled, style="#16c784")
    t.append("█" * (bar_w - filled), style="#ea3943")
    t.append(f" {(1-bid_pct)*100:2.0f}% ASK", style="bold #ea3943")
    return t


def _render_orderbook_panel(state: LiveMarketState, panel_w: int, panel_h: int) -> Panel:
    inner_w = max(20, panel_w - 4)
    max_lvl = max(2, min(6, (panel_h - 5) // 2))
    t = Text()
    if _is_spot_bbo(state.symbol):
        # Multi-pair BBO overview + focused Swissquote broker profiles
        for sym in _active_symbols(state):
            ps = state.pairs.get(sym)
            bid = ps.best_bid if ps else (state.best_bid if sym == state.symbol else 0.0)
            ask = ps.best_ask if ps else (state.best_ask if sym == state.symbol else 0.0)
            spr = ps.spread if ps else (state.spread if sym == state.symbol else 0.0)
            dec = price_decimals(sym)
            mark = "▶" if sym == state.symbol else " "
            if bid > 0:
                t.append_text(
                    Text.from_markup(
                        f"[bold]{mark}{sym:6}[/] [#16c784]{bid:.{dec}f}[/]/[#ea3943]{ask:.{dec}f}[/] [#f5b942]{_fmt_spr(sym, spr)}[/]\n"
                    )
                )
            else:
                px = _pair_price(state, sym)
                t.append_text(Text.from_markup(f"[dim]{mark}{sym:6} {_fmt_px(sym, px, False)} (cache)[/]\n"))
        if state.spot_profiles:
            dec = price_decimals(state.symbol)
            t.append(f"── Brokers {state.symbol} ──\n", style="dim")
            for p in state.spot_profiles[:max(2, panel_h - len(_active_symbols(state)) - 4)]:
                t.append_text(
                    Text.from_markup(
                        f"[dim]{str(p.get('server','SQ'))[:6]}:{str(p.get('profile','std'))[:7]:7}[/] "
                        f"[#16c784]{float(p['bid']):.{dec}f}[/]/[#ea3943]{float(p['ask']):.{dec}f}[/] "
                        f"[#f5b942]{_fmt_spr(state.symbol, float(p['spread']))}[/]\n"
                    )
                )
        return Panel(t, title=f"[bold]COTATIONS SPOT BBO (MULTI-PAIRES)[/]", box=box.ROUNDED, border_style="#2c3a57", padding=(0, 1))

    if not state.bids and not state.asks:
        msg = "Marché Futures Yahoo (pas de carnet L2)." if state.symbol == "GC_F" else "En attente du carnet L2 Binance..."
        t.append(msg, style="dim")
        return Panel(t, title="[bold]CARNET L2 LIVE[/]", box=box.ROUNDED, border_style="#2c3a57", padding=(0, 1))

    t.append(_render_imbalance_bar(state, inner_w))
    t.append("\n")

    asks_show = list(reversed(state.asks[:max_lvl]))
    bids_show = state.bids[:max_lvl]
    max_q = max([q for _, q in asks_show + bids_show] + [0.001])
    bar_max = max(4, inner_w - 22)

    for p, q in asks_show:
        bw = max(1, int(round((q / max_q) * bar_max)))
        t.append(f"{p:8.2f} ", style="#ea3943")
        t.append(f"{q:6.2f} ", style="dim")
        t.append("▓" * bw + "\n", style="#ea3943")

    t.append(f"── Spread ${state.spread:.2f} ──\n", style="bold #f5b942")

    for p, q in bids_show:
        bw = max(1, int(round((q / max_q) * bar_max)))
        t.append(f"{p:8.2f} ", style="#16c784")
        t.append(f"{q:6.2f} ", style="dim")
        t.append("▓" * bw + "\n", style="#16c784")

    return Panel(t, title="[bold]CARNET L2 (100ms)[/]", box=box.ROUNDED, border_style="#2c3a57", padding=(0, 1))


def _render_tape_panel(state: LiveMarketState, panel_w: int, panel_h: int) -> Panel:
    now_ms = int(time.time() * 1000)
    recent_1m = sum(1 for ts in state.trade_timestamps_ms if now_ms - ts <= 60_000)
    cvd_col = "#16c784" if state.cvd_session >= 0 else "#ea3943"

    t = Text()
    t.append_text(Text.from_markup(f"CVD: [{cvd_col}]{state.cvd_session:+.2f} oz[/] · [dim]{recent_1m} tr/min[/]\n"))
    max_rows = max(2, panel_h - 4)
    if not state.trades:
        wait_msg = (
            f"En attente des ticks Spot {state.symbol} (Swissquote)..."
            if _is_spot_bbo(state.symbol)
            else "En attente des ticks aggTrade..."
        )
        t.append(wait_msg, style="dim")
    else:
        dec = price_decimals(state.symbol)
        for ts_ms, px, qty, is_maker in list(state.trades)[:max_rows]:
            if _is_spot_bbo(state.symbol):
                side = "ASK▼" if is_maker else "BID▲"
                col = "#ea3943" if is_maker else "#16c784"
                if panel_w < 48:
                    t.append(f"{_fmt_hms(ts_ms)} {px:.{dec}f} {_fmt_spr(state.symbol, qty)}\n", style=col)
                else:
                    t.append(f"{_fmt_hms(ts_ms)}  ", style="dim")
                    t.append(f"{side} ", style=f"bold {col}")
                    t.append(f"{_fmt_px(state.symbol, px)}  spr {_fmt_spr(state.symbol, qty)}\n", style=col)
            else:
                side = "SELL" if is_maker else "BUY "
                col = "#ea3943" if is_maker else "#16c784"
                if panel_w < 48:
                    t.append(f"{_fmt_hms(ts_ms)} {px:7.2f} {qty:5.2f} ", style=col)
                    t.append("▼\n" if is_maker else "▲\n", style=f"bold {col}")
                else:
                    t.append(f"{_fmt_hms(ts_ms)}  ", style="dim")
                    t.append(f"{side} ", style=f"bold {col}")
                    t.append(f"${px:8.2f}  {qty:6.3f} oz\n", style=col)
    return Panel(t, title="[bold]FLUX TICKS SPOT[/]" if _is_spot_bbo(state.symbol) else "[bold]FLUX TRADES LIVE[/]", box=box.ROUNDED, border_style="#2c3a57", padding=(0, 1))


def _render_mtf_panel(state: LiveMarketState, panel_w: int) -> Panel:
    liq = state.struct.get("liquidity_and_session", {})
    tfs = state.struct.get("timeframes", {})
    compact = panel_w < 64

    tbl = Table(box=box.SIMPLE if compact else box.SIMPLE_HEAVY, expand=True, padding=(0, 1))
    tbl.add_column("TF")
    tbl.add_column("Biais")
    tbl.add_column("Close", justify="right")
    if not compact:
        tbl.add_column("EMA20", justify="right")
    tbl.add_column("ATR", justify="right")

    for k in ("1w", "1d", "4h", "1h", "15m"):
        t = tfs.get(k, {})
        b = t.get("bias", "NEUTRAL")
        b_short = {"BULLISH": "BULL", "BEARISH": "BEAR", "NEUTRAL": "NEUT"}.get(b, b) if compact else b
        row = [
            f"[bold]{k.upper()}[/]",
            f"[{_bias_style(b)}]{b_short}[/]",
            f"{t.get('close', '--')}",
        ]
        if not compact:
            row.append(f"{t.get('ema20', '--')}")
        row.append(f"{t.get('atr', '--')}")
        tbl.add_row(*row)

    liq_txt = (
        f"[dim]PDH/L[/] {liq.get('pdh','--')}/{liq.get('pdl','--')} · "
        f"[dim]Asia[/] {liq.get('asia_high','--')}/{liq.get('asia_low','--')}"
    )
    grp = Table.grid(expand=True)
    grp.add_row(tbl)
    grp.add_row(Text.from_markup(liq_txt))
    proxy_tag = " [dim](Réf GC_F)[/]" if state.spot_meta.get("mtf_proxy_used") else ""
    spot_tag = " SPOT" if _is_spot_bbo(state.symbol) else ""
    return Panel(grp, title=f"[bold]STRUCTURE MTF · {state.symbol}{spot_tag}[/]{proxy_tag}", box=box.ROUNDED, border_style="#2c3a57", padding=(0, 1))


def _render_macro_panel(state: LiveMarketState, panel_w: int) -> Panel:
    macro = state.macro
    news_cal = state.news_cal
    if not macro:
        return Panel("Chargement macro...", title="[bold]MACRO[/]", box=box.ROUNDED)

    ch = macro.get("changes_24h_pct", {})
    upcoming = news_cal.get("upcoming_high_impact") or []
    next_ev = news_cal.get("nearest_event") or (upcoming[0] if upcoming else None)
    if next_ev:
        cty = f"[{next_ev['country']}] " if next_ev.get("country") else ""
        fc = f" ({next_ev.get('forecast')}/{next_ev.get('previous')})" if (next_ev.get("forecast") or next_ev.get("previous")) else ""
        hr = f" J+{round(float(next_ev['hours_until'])/24.0,1)}" if "hours_until" in next_ev else ""
        cal_near = f"{cty}{next_ev['title'][:20]}{fc}{hr}"
    else:
        cal_near = "aucun"
    pair_news = news_cal.get("pair_matched_headlines") or []
    top_news = str(pair_news[0].get("title", "")).strip() if pair_news else ""
    ccy_tag = "/".join(news_cal.get("symbol_countries") or [])
    txt = Text()
    if panel_w < 96:
        news_line = f"\nNews {state.symbol}: {top_news[:max(16, panel_w - 18)]}" if top_news else ""
        txt.append_text(
            Text.from_markup(
                f"Régime: [{_bias_style(macro['regime'])}]{macro['regime']}[/] ({macro['corr_xau_dxy_48h']})\n"
                f"24h: EUR {ch.get('eurusd',0):+.2f}% · JPY {ch.get('usdjpy',0):+.2f}% · XAU {ch.get('xau_usd',0):+.2f}%\n"
                f"DXY {ch.get('dxy',0):+.2f}% · US10Y {ch.get('us10y',0):+.2f}% · Réel {macro['us10y_real_yield_pct']}%\n"
                f"VIX {macro['vix_latest']} · Cal [{_bias_style(news_cal['calendar_status'])}]{news_cal['calendar_status']}[/]{news_line}"
            )
        )
    else:
        mac_tbl = Table.grid(expand=True, padding=(0, 1))
        mac_tbl.add_column(ratio=1)
        mac_tbl.add_column(ratio=1)
        mac_tbl.add_row(
            f"Régime: [{_bias_style(macro['regime'])}]{macro['regime']}[/] (corr 48h {macro['corr_xau_dxy_48h']})",
            f"Or/Demande: [{_bias_style(macro['intrinsic_gold'])}]{macro['intrinsic_gold']}[/]",
        )
        mac_tbl.add_row(
            f"24h: EURUSD [bold]{ch.get('eurusd',0):+.2f}%[/] · USDJPY [bold]{ch.get('usdjpy',0):+.2f}%[/] · XAU [bold]{ch.get('xau_usd',0):+.2f}%[/]",
            f"DXY {ch.get('dxy',0):+.2f}% · US10Y {ch.get('us10y',0):+.2f}% · Div: {macro['macro_divergence']}",
        )
        mac_tbl.add_row(
            f"Taux Réel 10Y: [bold]{macro['us10y_real_yield_pct']}%[/] (5j {macro['us10y_real_yield_5d_delta']}) · VIX {macro['vix_latest']} · Au/Ag {macro['gold_silver_ratio']}",
            f"Calendrier ({ccy_tag or 'USD'}): [{_bias_style(news_cal['calendar_status'])}]{news_cal['calendar_status']}[/] ({cal_near})",
        )
        if top_news:
            mac_tbl.add_row(
                f"News {state.symbol}: [cyan]{top_news[:58]}[/]",
                f"Catalyseurs récents: {len(pair_news)} news · {len(news_cal.get('recent_surprises') or [])} surprises",
            )
        return Panel(mac_tbl, title="[bold]COCKPIT MACRO & TRIANGULATION[/]", box=box.ROUNDED, border_style="#2c3a57", padding=(0, 1))
    return Panel(txt, title="[bold]MACRO & TRIANGULATION[/]", box=box.ROUNDED, border_style="#2c3a57", padding=(0, 1))


def _render_ai_panel(state: LiveMarketState, panel_w: int, max_episodes: int = 3) -> Panel:
    compact = panel_w < 64
    out = Table.grid(expand=True)

    if state.open_pos or state.pending_pos or state.closed_pos:
        pos_tbl = Table(box=box.SIMPLE, expand=True, padding=(0, 1))
        pos_tbl.add_column("Paire", no_wrap=True)
        pos_tbl.add_column("Sens", no_wrap=True)
        pos_tbl.add_column("Entrée/SL/TP" if not compact else "Niveaux")
        pos_tbl.add_column("PnL", justify="right", no_wrap=True)
        for p in state.open_pos:
            psym = str(p["symbol"])
            p_px = _pair_price(state, psym)
            unr = (
                compute_price_pnl_usd(
                    psym,
                    str(p["direction"]),
                    float(p["entry_fill"]),
                    p_px,
                    float(p["size_oz"]),
                    quote_usd_rate=_live_quote_usd_rate(state, psym),
                )
                if p_px > 0
                else 0.0
            )
            stg_done = int(p.get("partial_done") or 0)
            part_usd = float(p.get("partial_pnl_usd") or 0.0)
            tot_pnl = unr + part_usd
            stg_tag = f" [dim]TP{stg_done}/3[/]" if stg_done > 0 else ""
            pos_tbl.add_row(
                f"[bold #16c784]{psym}[/]",
                f"[{_bias_style(p['direction'])}]{p['direction']}[/]{stg_tag}",
                f"{_fmt_px(psym, p['entry_fill'], False)}/{_fmt_px(psym, p['stop_loss'], False)}/{_fmt_px(psym, p['take_profit'], False)}",
                f"[bold]{tot_pnl:+.2f}$[/]",
            )
        for p in state.pending_pos[:3]:
            psym = str(p["symbol"])
            pip_sz = get_instrument_spec(psym).pip_size
            tp_pips = int(round(abs(float(p["take_profit"]) - float(p["entry_fill"])) / pip_sz))
            pos_tbl.add_row(
                f"[bold #f59e0b]{psym}[/]",
                f"[{_bias_style(p['direction'])}]P:{str(p['direction'])[:1]}[/]",
                f"{_fmt_px(psym, p['entry_fill'], False)}/{_fmt_px(psym, p['stop_loss'], False)}/{_fmt_px(psym, p['take_profit'], False)}",
                f"[#f59e0b]+{tp_pips}p[/]",
            )
        for p in state.closed_pos[:2]:
            psym = str(p["symbol"])
            pos_tbl.add_row(
                f"[dim]{psym}[/]",
                f"[{_bias_style(p['direction'])}]C:{str(p['direction'])[:1]}[/]",
                f"{_fmt_px(psym, p['entry_fill'], False)}->{_fmt_px(psym, p['exit_fill'], False)}",
                f"${p['net_pnl_usd']:+.2f}",
            )
        out.add_row(pos_tbl)
        for p in [*state.open_pos, *state.pending_pos[:2]]:
            tp_line = _format_position_tp_roadmap(p, compact=compact)
            if tp_line is not None:
                out.add_row(tp_line)

    if not state.episodes:
        out.add_row(Text("Aucun épisode IA enregistré.", style="dim"))
    else:
        for r in state.episodes[:max_episodes]:
            prop = json.loads(r["proposal_json"])
            rv = json.loads(r["risk_verdict_json"])
            act = r["action"]
            verdict_str = (
                f"[bold #16c784]OK {_fmt_size(r['symbol'], float(rv['size_oz']))}[/]"
                if rv.get("approved")
                else f"[dim]{','.join(rv.get('rejection_reasons') or ['WAIT'])}[/]"
            )
            thesis = (prop.get("thesis_summary") or "").replace("\n", " ")
            lim = 110 if compact else 200
            short_t = thesis[:lim] + ("..." if len(thesis) > lim else "")
            line = Text.from_markup(
                f"[dim]{_fmt_ts(r['ts_utc'])}[/] [{_bias_style(act)}]{act} ({r['confidence']:.2f})[/] "
                f"[bold]{r['symbol']}[/] @ {_fmt_px(r['symbol'], prop.get('entry_price', 0))} · {verdict_str}\n{short_t}"
            )
            out.add_row(line)

    if state.funnel_log:
        lim_f = max(24, panel_w - 6)
        for fev in list(state.funnel_log)[:2]:
            st_col = (
                "#16c784"
                if fev.get("status") in ("SELECTED", "APPROVED", "PASS")
                else ("#ea3943" if fev.get("status") in ("REJECTED", "CLOSED") else "#f59e0b")
            )
            ftext = (
                f"{_fmt_ts(int(fev.get('ts_utc') or 0))[-5:]} "
                f"{fev.get('symbol','')} {fev.get('stage','')}:{fev.get('reason','')}"
            )
            if fev.get("detail") and not compact:
                ftext += f" ({fev['detail']})"
            out.add_row(Text(ftext[:lim_f], style=st_col))

    rd = state.readiness or {}
    n_fwd = int(rd.get("closed_forward_trades", 0))
    req_fwd = int(rd.get("min_trades_required", 25))
    rd_tag = (
        f"[bold #16c784]LIVE READY ({n_fwd}/{req_fwd})[/]"
        if rd.get("ready_for_real_capital")
        else f"[dim]Fwd {n_fwd}/{req_fwd}[/]" + (f" · PF {rd.get('profit_factor', 0)}" if n_fwd > 0 else "")
    )
    return Panel(out, title=f"[bold]DÉCISIONS IA & POSITIONS[/] · {rd_tag}", box=box.ROUNDED, border_style="#f5b942", padding=(0, 1))


def build_responsive_layout(state: LiveMarketState, cols: int, rows: int) -> RenderableType:
    """Build flicker-free Rich Layout displaying ALL pairs simultaneously without charts."""
    if not state.struct and not state.pairs:
        return Panel(f"Chargement des données réelles du desk ({len(SYMBOLS)} paires)...", style="bold #f5b942")

    view = state.view_mode
    if view == "auto":
        if cols < 66:
            view = "live"
        elif cols < 102:
            view = "medium"
        else:
            view = "wide"

    sync_note = f"·{state.sync_status}" if state.sync_status else ""
    auto_tag = "ON" if state.brain_auto else "OFF"
    brain_key_lbl = "AGY" if state.use_agy else "IA"
    if cols < 66:
        foot_str = f"^V Vue · ^A {brain_key_lbl} · ^O {auto_tag} · ^P Focus · ^Q Quit{sync_note}"
    else:
        foot_str = (
            f"^V Vue({state.view_mode}) · ^A {brain_key_lbl} · ^O Auto:{auto_tag} · "
            f"^T TF({state.chart_tf}) · ^P Focus({state.symbol}) · ^S Sync · ^Q Quit{sync_note}"
        )
    footer = Text(foot_str[: max(10, cols - 1)], style="dim #94a3b8")

    layout = Layout()
    compact_rows = rows <= 22 and cols < 140
    hdr_h = 4 if (compact_rows or cols >= 140) else 5
    foot_h = 1

    if view in ("live", "book", "mtf", "ai") and cols < 102:
        body_h = max(5, rows - hdr_h - foot_h)
        layout.split_column(
            Layout(_render_header(state, cols, compact_rows=compact_rows), name="header", size=hdr_h),
            Layout(name="body", size=body_h),
            Layout(footer, name="footer", size=foot_h),
        )
        if view == "live":
            mat_h = min(body_h, max(9, len(_active_symbols(state)) + 4))
            if body_h >= mat_h + 6:
                ai_h = body_h - mat_h
                sub = Layout()
                sub.split_column(
                    Layout(_render_pairs_matrix_panel(state, cols, mat_h), size=mat_h),
                    Layout(_render_ai_panel(state, cols, max_episodes=2), size=ai_h),
                )
                layout["body"].update(sub)
            else:
                layout["body"].update(_render_pairs_matrix_panel(state, cols, body_h))
        elif view == "book":
            book_h = max(8, body_h // 2 + 1)
            tape_h = max(5, body_h - book_h)
            sub = Layout()
            sub.split_column(
                Layout(_render_orderbook_panel(state, cols, book_h), size=book_h),
                Layout(_render_tape_panel(state, cols, tape_h), size=tape_h),
            )
            layout["body"].update(sub)
        elif view == "mtf":
            sub = Layout()
            mtf_h = max(10, body_h // 2 + 1)
            mac_h = max(6, body_h - mtf_h)
            sub.split_column(
                Layout(_render_mtf_panel(state, cols), size=mtf_h),
                Layout(_render_macro_panel(state, cols), size=mac_h),
            )
            layout["body"].update(sub)
        else:  # ai
            layout["body"].update(_render_ai_panel(state, cols, max_episodes=3))
        return layout

    if view == "medium" or (cols >= 66 and cols < 102):
        body_h = max(10, rows - hdr_h - foot_h)
        top_h = min(max(9, body_h - 5), max(9, len(_active_symbols(state)) + 5))
        bot_h = max(5, body_h - top_h)

        left_w = int(cols * 0.50)
        right_w = cols - left_w

        layout.split_column(
            Layout(_render_header(state, cols, compact_rows=compact_rows), size=hdr_h),
            Layout(_render_pairs_matrix_panel(state, cols, top_h), name="mid", size=top_h),
            Layout(name="bot", size=bot_h),
            Layout(footer, size=foot_h),
        )
        layout["bot"].split_row(
            Layout(_render_mtf_panel(state, left_w), ratio=1),
            Layout(_render_ai_panel(state, right_w, max_episodes=2), ratio=1),
        )
        return layout

    # Wide pro desk layout (cols >= 102): Full-width Simultaneous Matrix + 3 analytical columns below
    body_h = max(14, rows - hdr_h - foot_h)
    top_h = min(max(9, body_h - 8), max(9, len(_active_symbols(state)) + 5))
    bot_h = max(8, body_h - top_h)

    layout.split_column(
        Layout(_render_header(state, cols), size=hdr_h),
        Layout(_render_pairs_matrix_panel(state, cols, top_h), name="mid", size=top_h),
        Layout(name="bot", size=bot_h),
        Layout(footer, size=foot_h),
    )
    layout["bot"].split_row(
        Layout(_render_mtf_panel(state, int(cols * 0.34)), ratio=2),
        Layout(_render_macro_panel(state, int(cols * 0.33)), ratio=2),
        Layout(_render_ai_panel(state, int(cols * 0.33), max_episodes=3), ratio=2),
    )
    return layout


def _fetch_live_quote_sync(sym: str, cfg: SystemConfig) -> tuple[str, dict[str, Any]]:
    try:
        if _is_spot_bbo(sym):
            q = fetch_forex_bbo(sym, cfg=cfg)
            return sym, {
                "best_bid": q.bid,
                "best_ask": q.ask,
                "spread": q.spread,
                "last_price": q.mid,
                "spot_profiles": [
                    {"server": p.server, "profile": p.profile, "bid": p.bid, "ask": p.ask, "spread": p.spread}
                    for p in q.profiles[:5]
                ],
                "ws_status": "SPOT LIVE" if q.is_market_open else "WEEKEND FERMÉ",
                "ws_connected": q.is_market_open,
            }
        if sym == "PAXGUSDT":
            d = fetch_and_store_depth(MarketStore(cfg.db_path), "PAXGUSDT", limit=10, cfg=cfg)
            bid = float(d["best_bid"])
            ask = float(d["best_ask"])
            return sym, {
                "best_bid": bid,
                "best_ask": ask,
                "spread": round(float(d["spread"]), 2),
                "last_price": round((bid + ask) / 2.0, 2),
                "ws_status": "SNAPSHOT LIVE",
                "ws_connected": True,
            }
        r = requests.get(
            "https://query1.finance.yahoo.com/v8/finance/chart/GC=F?range=1d&interval=5m",
            headers={"User-Agent": cfg.yahoo_user_agent},
            timeout=5,
        )
        r.raise_for_status()
        px = float(r.json()["chart"]["result"][0]["meta"].get("regularMarketPrice") or 0.0)
        return sym, {"last_price": round(px, 2), "ws_status": "YAHOO LIVE", "ws_connected": px > 0}
    except Exception:
        return sym, {"ws_status": "CACHED", "ws_connected": False}


def render_termux_panel(
    symbol: str = "EURUSD",
    chart_tf: str = "15m",
    cfg: SystemConfig | None = None,
    with_live_quote: bool = True,
    use_color: bool = True,
    width: int | None = None,
    symbols: list[str] | None = None,
) -> str:
    """Render simultaneous multi-pair dashboard snapshot without chart (fits narrow mobile Termux width)."""
    cfg = cfg or SystemConfig()
    state = LiveMarketState(symbol=symbol, chart_tf=chart_tf, custom_symbols=list(symbols or []))
    syms = _active_symbols(state)
    data = _load_multi_db_snapshot_sync(syms, symbol, cfg)
    _apply_snapshot_to_state(state, data)

    if with_live_quote:
        with ThreadPoolExecutor(max_workers=min(6, len(syms))) as ex:
            for sym_res, qdata in ex.map(lambda s: _fetch_live_quote_sync(s, cfg), syms):
                ps = _ensure_pair(state, sym_res)
                for k, v in qdata.items():
                    setattr(ps, k, v)
                if sym_res == state.symbol:
                    _sync_pair_to_focused_state(state, sym_res)
    else:
        for s in syms:
            _ensure_pair(state, s).ws_status = "CACHED"
        state.ws_status = "CACHED"

    detected_cols = shutil.get_terminal_size((52, 24)).columns
    cols = width if width is not None else min(110, max(40, detected_cols))

    grid = Table.grid(expand=True)
    grid.add_row(_render_header(state, cols))
    grid.add_row(_render_pairs_matrix_panel(state, cols))
    grid.add_row(_render_mtf_panel(state, cols))
    grid.add_row(_render_macro_panel(state, cols))
    grid.add_row(_render_ai_panel(state, cols, max_episodes=3))

    buf = io.StringIO()
    console = Console(
        file=buf,
        force_terminal=use_color,
        no_color=not use_color,
        color_system="truecolor" if use_color else None,
        width=cols,
    )
    console.print(grid)
    return buf.getvalue().rstrip()


async def _poll_single_spot_bbo(
    sess: aiohttp.ClientSession,
    sym: str,
    state: LiveMarketState,
    cbuilder: SpotCandleBuilder,
    store_sq: MarketStore,
    last_seen: dict[str, tuple[float, int]],
    cfg: SystemConfig,
) -> float:
    """Poll one Swissquote Forex/XAU Spot BBO pair and update its PairState concurrently."""
    ps = _ensure_pair(state, sym)
    sq_url = SWISSQUOTE_URLS[sym.upper()]
    sq_dec = price_decimals(sym)
    poll_wait = 5.0
    try:
        async with sess.get(sq_url, timeout=aiohttp.ClientTimeout(total=5)) as resp:
            if resp.status == 200:
                js = await resp.json()
                now_ms = int(time.time() * 1000)
                q = parse_swissquote_bbo(js, now_ms=now_ms, decimals=sq_dec)
                ps.best_bid = q.bid
                ps.best_ask = q.ask
                ps.spread = q.spread
                ps.spot_profiles = [
                    {"server": p.server, "profile": p.profile, "bid": p.bid, "ask": p.ask, "spread": p.spread}
                    for p in q.profiles[:5]
                ]
                ps.bids = [(q.bid, 1.0)]
                ps.asks = [(q.ask, 1.0)]
                if ps.last_price > 0 and q.mid != ps.last_price:
                    ps.price_dir = 1 if q.mid > ps.last_price else -1
                ps.prev_price = ps.last_price
                ps.last_price = q.mid
                ps.last_tick_ms = now_ms
                ps.ws_msgs += 1
                state.ws_msgs += 1
                ps.ws_connected = q.is_market_open
                ps.ws_status = "SPOT LIVE" if q.is_market_open else "WEEKEND FERMÉ"
                poll_wait = 1.5 if q.is_market_open else 5.0

                prev_mid, prev_ts = last_seen.get(sym, (0.0, 0))
                if q.is_market_open and (q.mid != prev_mid or q.ts_ms != prev_ts):
                    is_down = prev_mid > 0 and q.mid < prev_mid
                    last_seen[sym] = (q.mid, q.ts_ms)
                    ps.trades.appendleft((now_ms, q.mid, q.spread, is_down))
                    ps.trade_timestamps_ms.append(now_ms)
                    active_bars, closed_bars = cbuilder.update(q.mid, now_ms // 1000)
                    trigger_tf = "15m" if sym == "USDJPY" else "1h"
                    show_tf = "1h" if state.chart_tf == "4h" else state.chart_tf
                    if show_tf in active_bars:
                        ps.live_bar = active_bars[show_tf]
                    if closed_bars:
                        try:
                            await asyncio.to_thread(store_sq.upsert_bars, closed_bars)
                        except Exception:
                            pass
                        for cb_bar in closed_bars:
                            if cb_bar.timeframe == trigger_tf and state.brain_auto and not ps.brain_running:
                                ps.pending_brain_reason = f"{sym} Clôture {trigger_tf}"
                _sync_pair_to_focused_state(state, sym)
    except Exception:
        ps.ws_connected = False
        ps.ws_status = "SPOT RETRY..."
        _sync_pair_to_focused_state(state, sym)
    return poll_wait


async def _stream_paxg_ws(state: LiveMarketState, cfg: SystemConfig, stop_evt: asyncio.Event) -> None:
    ps = _ensure_pair(state, "PAXGUSDT")
    while not stop_evt.is_set():
        cur_tf = state.chart_tf
        streams = f"paxgusdt@aggTrade/paxgusdt@depth10@100ms/paxgusdt@kline_{cur_tf}"
        uri = BINANCE_WS_BASE + streams
        try:
            ps.ws_connected = False
            ps.ws_status = "WS CONNEXION..."
            _sync_pair_to_focused_state(state, "PAXGUSDT")
            async with websockets.connect(uri, ping_interval=15, ping_timeout=10, open_timeout=10) as ws:
                ps.ws_connected = True
                ps.ws_status = "LIVE"
                _sync_pair_to_focused_state(state, "PAXGUSDT")
                while not stop_evt.is_set() and state.chart_tf == cur_tf:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    except asyncio.TimeoutError:
                        continue
                    msg = json.loads(raw)
                    stream = msg.get("stream", "")
                    d = msg.get("data", {})
                    ps.ws_msgs += 1
                    state.ws_msgs += 1
                    if stream.endswith("@aggTrade"):
                        px, qty, ts_ms, is_maker = float(d["p"]), float(d["q"]), int(d["T"]), bool(d["m"])
                        if ps.last_price > 0 and px != ps.last_price:
                            ps.price_dir = 1 if px > ps.last_price else -1
                        ps.prev_price = ps.last_price
                        ps.last_price = px
                        ps.last_tick_ms = ts_ms
                        ps.trades.appendleft((ts_ms, px, qty, is_maker))
                        ps.trade_timestamps_ms.append(ts_ms)
                        ps.cvd_session += (-qty if is_maker else qty)
                    elif "@depth" in stream:
                        bids = [(float(p), float(q)) for p, q in d.get("bids", [])]
                        asks = [(float(p), float(q)) for p, q in d.get("asks", [])]
                        ps.bids, ps.asks = bids, asks
                        if bids and asks:
                            ps.best_bid, ps.best_ask = bids[0][0], asks[0][0]
                            ps.spread = round(max(0.0, ps.best_ask - ps.best_bid), 2)
                    elif "@kline_" in stream:
                        k = d.get("k", {})
                        tf_s = str(k.get("i") or cur_tf)
                        ps.kline_close_ms = int(k.get("T") or 0)
                        ps.live_bar = Bar(
                            symbol="PAXGUSDT", timeframe=tf_s, ts_utc=int(k["t"]) // 1000,
                            open=float(k["o"]), high=float(k["h"]), low=float(k["l"]), close=float(k["c"]),
                            volume=float(k["v"]), taker_buy_volume=float(k.get("V") or 0.0),
                            trade_count=int(k.get("n") or 0), source="binance_ws",
                        )
                        if bool(k.get("x")):
                            try:
                                await asyncio.to_thread(MarketStore(cfg.db_path).upsert_bars, [ps.live_bar])
                            except Exception:
                                pass
                            if state.brain_auto and not ps.brain_running:
                                ps.pending_brain_reason = f"PAXGUSDT Clôture {tf_s}"
                    _sync_pair_to_focused_state(state, "PAXGUSDT")
        except Exception:
            ps.ws_connected = False
            ps.ws_status = "RECONNEXION..."
            _sync_pair_to_focused_state(state, "PAXGUSDT")
            await asyncio.sleep(1.5)


async def _stream_spot_all(state: LiveMarketState, cfg: SystemConfig, stop_evt: asyncio.Event) -> None:
    """Simultaneous real-time Swissquote BBO poller for all Spot pairs on the desk."""
    store_sq = MarketStore(cfg.db_path)
    builders: dict[str, SpotCandleBuilder] = {}
    last_seen: dict[str, tuple[float, int]] = {}
    while not stop_evt.is_set():
        spot_syms = [s for s in _active_symbols(state) if _is_spot_bbo(s)]
        for s in spot_syms:
            if s not in builders:
                seed: dict[str, Bar] = {}
                for k_tf in ("5m", "15m", "1h", "1d"):
                    existing = store_sq.load_bars(s, k_tf, limit=1)
                    if existing:
                        seed[k_tf] = existing[-1]
                builders[s] = SpotCandleBuilder(s, seed_bars=seed)
        try:
            async with aiohttp.ClientSession(headers={"User-Agent": cfg.yahoo_user_agent}) as sess:
                while not stop_evt.is_set():
                    cur_spot = [s for s in _active_symbols(state) if _is_spot_bbo(s)]
                    for s in cur_spot:
                        if s not in builders:
                            builders[s] = SpotCandleBuilder(s)
                    waits = await asyncio.gather(
                        *[_poll_single_spot_bbo(sess, s, state, builders[s], store_sq, last_seen, cfg) for s in cur_spot],
                        return_exceptions=True,
                    )
                    numeric_waits = [w for w in waits if isinstance(w, (int, float))]
                    await asyncio.sleep(min(numeric_waits) if numeric_waits else 2.0)
        except Exception:
            await asyncio.sleep(2.5)


async def _stream_market_data(state: LiveMarketState, cfg: SystemConfig, stop_evt: asyncio.Event) -> None:
    """Stream ALL traded pairs simultaneously (Swissquote multi-pair Spot + optional Binance/Yahoo)."""
    tasks = [asyncio.create_task(_stream_spot_all(state, cfg, stop_evt))]
    if "PAXGUSDT" in _active_symbols(state):
        tasks.append(asyncio.create_task(_stream_paxg_ws(state, cfg, stop_evt)))
    try:
        await asyncio.gather(*tasks)
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _background_db_refresher(state: LiveMarketState, cfg: SystemConfig, stop_evt: asyncio.Event) -> None:
    """Refresh MTF/Macro/SQLite state across ALL traded pairs, check pending fills, and catchup after Wi-Fi drops."""
    last_sym = ""
    last_online_ts = 0.0
    while not stop_evt.is_set():
        now = time.time()
        any_live = any(ps.ws_connected for ps in state.pairs.values()) or state.ws_connected
        if any_live:
            if last_online_ts > 0.0 and (now - last_online_ts) >= 2700.0 and not is_forex_weekend_closed(int(now)):
                last_online_ts = now
                try:
                    state.sync_status = "RATTRAPAGE..."
                    rep = await asyncio.to_thread(
                        run_offline_catchup_and_briefing,
                        cfg,
                        _active_symbols(state),
                        None,
                        True,
                        True,
                    )
                    n_m = len(rep.get("missed_trades") or [])
                    n_c = len(rep.get("existing_trades_closed") or [])
                    _append_funnel_event(
                        cfg,
                        state,
                        state.symbol,
                        "CATCHUP",
                        "PASS",
                        f"+{n_m} sig / {n_c} clos",
                        rep.get("window", {}).get("end_iso", ""),
                    )
                    state.last_db_refresh = 0.0
                    state.sync_status = "CATCHUP OK"
                except Exception:
                    state.sync_status = "CATCHUP ERR"
            else:
                last_online_ts = now
        if state.pending_pos:
            broker = PaperBroker(cfg.db_path, cfg)
            pending_syms = list({str(p["symbol"]) for p in state.pending_pos})
            for psym in pending_syms:
                ps = state.pairs.get(psym)
                bid = ps.best_bid if ps else (state.best_bid if psym == state.symbol else 0.0)
                ask = ps.best_ask if ps else (state.best_ask if psym == state.symbol else 0.0)
                if bid > 0 and ask > 0:
                    try:
                        filled = await asyncio.to_thread(broker.check_live_pending_fills, psym, bid, ask, int(now))
                        if filled:
                            state.last_db_refresh = 0.0
                    except Exception:
                        pass
        if state.open_pos:
            broker = PaperBroker(cfg.db_path, cfg)
            store = MarketStore(cfg.db_path)
            mem = CausalMemoryStore(cfg.db_path)
            open_syms = list({str(p["symbol"]) for p in state.open_pos})
            for osym in open_syms:
                ps = state.pairs.get(osym)
                px_o = _pair_price(state, osym)
                spr_o = (ps.spread if ps else 0.0) or (state.spread if osym == state.symbol else 0.0)
                if px_o > 0:
                    try:
                        p_ccys, _ = get_pair_news_profile(osym)
                        all_surp = (state.news_cal or {}).get("recent_surprises") or []
                        pair_surp = [s for s in all_surp if str(s.get("country") or "").upper() in p_ccys]
                        evts = await asyncio.to_thread(
                            broker.apply_live_protection,
                            store,
                            osym,
                            px_o,
                            spr_o,
                            str((state.news_cal or {}).get("calendar_status") or "CLEAR"),
                            pair_surp,
                            int(now),
                        )
                        if evts:
                            for ev in evts:
                                _append_funnel_event(
                                    cfg,
                                    state,
                                    osym,
                                    "EXIT" if ev.get("action") == "CLOSE_NOW" else "PROTECT",
                                    "CLOSED" if ev.get("action") == "CLOSE_NOW" else "PASS",
                                    str(ev.get("reason") or "PROTECT"),
                                    str(ev.get("detail") or ""),
                                )
                                if ev.get("action") == "CLOSE_NOW":
                                    await asyncio.to_thread(_process_broker_events, store, mem, cfg, osym, {"closed_trades": [ev]})
                            state.last_db_refresh = 0.0
                    except Exception:
                        pass
        interval = 2.0 if (state.pending_pos or state.open_pos) else 12.0
        if state.symbol != last_sym or (now - state.last_db_refresh) >= interval:
            last_sym = state.symbol
            try:
                syms = _active_symbols(state)
                data = await asyncio.to_thread(_load_multi_db_snapshot_sync, syms, state.symbol, cfg)
                _apply_snapshot_to_state(state, data)
            except Exception:
                pass
        await asyncio.sleep(0.5)


async def _background_macro_news_refresher(state: LiveMarketState, cfg: SystemConfig, stop_evt: asyncio.Event) -> None:
    """Auto-refresh economic calendar actuals & macro RSS news (180s normal, 30s near High-impact releases)."""
    last_run = 0.0
    last_sym = ""
    last_surprise_titles: set[str] = set()
    while not stop_evt.is_set():
        cal_stat = str((state.news_cal or {}).get("calendar_status", "CLEAR"))
        interval = 30.0 if cal_stat in ("PRE_NEWS_BLACKOUT", "IN_RELEASE_SPIKE", "POST_NEWS_REACTION_WINDOW") else 180.0
        now = time.time()
        due = (now - last_run) >= interval
        sym_changed = state.symbol != last_sym
        if due or sym_changed:
            cur_sym = state.symbol
            last_sym = cur_sym
            if due:
                last_run = now
            try:
                store = MarketStore(cfg.db_path)
                if due:
                    await asyncio.to_thread(sync_economic_calendar, store, cfg)
                    await asyncio.to_thread(sync_macro_news, store, cfg)
                nc = await asyncio.to_thread(analyze_news_and_calendar, store, int(time.time()), cfg, None, cur_sym)
                state.news_cal = nc
                for s in nc.get("recent_surprises", []):
                    key = f"{s.get('country')}:{s.get('title')}:{s.get('actual')}"
                    if s.get("impact") == "High" and key not in last_surprise_titles:
                        last_surprise_titles.add(key)
                        if state.brain_auto and not state.brain_running and not state.pending_brain_reason:
                            state.pending_brain_reason = f"Surprise {s.get('country') or ''} {str(s.get('title'))[:12]}".strip()
            except Exception:
                pass
        await asyncio.sleep(2.0)


async def _run_sync_background(state: LiveMarketState, cfg: SystemConfig, notifier: TermuxNotifier | None = None) -> None:
    state.sync_status = "SYNC EN COURS..."
    try:
        await asyncio.to_thread(sync_all, cfg, 30)
        store = MarketStore(cfg.db_path)
        mem = CausalMemoryStore(cfg.db_path)
        broker = PaperBroker(cfg.db_path, cfg)
        check_syms = list(dict.fromkeys([state.symbol, *SYMBOLS]))
        for csym in check_syms:
            closures = await asyncio.to_thread(broker.check_closures_and_waits, store, csym)
            await asyncio.to_thread(_process_broker_events, store, mem, cfg, csym, closures, notifier)
        data = await asyncio.to_thread(_load_multi_db_snapshot_sync, _active_symbols(state), state.symbol, cfg)
        _apply_snapshot_to_state(state, data)
        state.sync_status = "SYNC OK"
    except Exception as exc:
        state.sync_status = f"ERR: {exc}"[:24]


_BRAIN_DECISION_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["LONG", "SHORT", "WAIT"]},
            "entry_price": {"type": "number"},
            "stop_loss": {"type": "number"},
            "take_profit": {"type": "number"},
            "confidence": {"type": "number"},
            "thesis_summary": {"type": "string"},
            "invalidation_condition": {"type": "string"},
            "rules_applied": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "action",
            "entry_price",
            "stop_loss",
            "take_profit",
            "confidence",
            "thesis_summary",
            "invalidation_condition",
            "rules_applied",
        ],
    }
)


def _extract_first_json_dict(text: str, preferred_key: str | None = None) -> dict[str, Any]:
    """Extract a JSON object from raw text, tolerating markdown fences and trailing 'Extra data'."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2 and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    dec = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    idx = 0
    while idx < len(cleaned):
        pos = cleaned.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end_pos = dec.raw_decode(cleaned, pos)
            if isinstance(obj, dict):
                if preferred_key is None or preferred_key in obj:
                    return obj
                candidates.append(obj)
            idx = max(end_pos, pos + 1)
        except json.JSONDecodeError:
            idx = pos + 1

    if candidates:
        return candidates[0]
    raise ValueError(f"JSON invalide ({text[:60]})")


def _build_autonomous_decision(sym: str, prep: dict[str, Any], reason: str) -> dict[str, Any]:
    """Build a 100% self-contained quantitative + macro/news causal decision without external `agy` CLI."""
    qsig = dict(prep.get("quant_signal") or {})
    ctx = prep.get("context") or {}
    macro = ctx.get("macro") or {}
    news_cal = ctx.get("news_calendar") or {}
    struct = ctx.get("structure") or {}
    tfs = struct.get("timeframes") or {}
    regime = str((struct.get("market_regime") or {}).get("regime") or "RANGING")
    cal_status = str(news_cal.get("calendar_status") or "CLEAR")
    surprises = news_cal.get("recent_surprises") or []
    pair_news = news_cal.get("pair_matched_headlines") or []
    changes = macro.get("changes_24h_pct") or {}
    dxy_chg = float(changes.get("dxy") or 0.0)
    us10y_chg = float(changes.get("us10y") or 0.0)

    b1d = str((tfs.get("1d") or {}).get("bias") or "NEUTRAL")
    b4h = str((tfs.get("4h") or {}).get("bias") or "NEUTRAL")
    b1h = str((tfs.get("1h") or {}).get("bias") or "NEUTRAL")
    cause_bits: list[str] = []
    if surprises:
        s0 = surprises[0]
        cause_bits.append(f"Surprise {s0.get('country', '')} {s0.get('title', '')}".strip())
    elif pair_news:
        cause_bits.append(f"News: {str(pair_news[0].get('title') or '')[:70]}")
    cause_txt = " | ".join(cause_bits) if cause_bits else f"Cal={cal_status}, DXY {dxy_chg:+.2f}%, US10Y {us10y_chg:+.2f}%"

    action = str(qsig.get("action") or "WAIT").upper()
    if action in ("LONG", "SHORT") and cal_status in ("PRE_NEWS_BLACKOUT", "IN_RELEASE_SPIKE"):
        px = float((prep.get("live_telemetry") or {}).get("live_price") or qsig.get("entry_price") or 0.0)
        return {
            "action": "WAIT",
            "entry_price": px,
            "stop_loss": px,
            "take_profit": px,
            "confidence": 0.0,
            "thesis_summary": f"Veto macro autonome ({cal_status}) sur {sym} [{reason}] · {cause_txt}",
            "invalidation_condition": "Fin de fenêtre d'annonce High-Impact",
            "rules_applied": [*list(qsig.get("rules_applied") or []), "AUTONOMOUS_NEWS_VETO"],
            "reasoning_source": "autonomous_quant_engine",
        }

    if action in ("LONG", "SHORT"):
        base_thesis = str(qsig.get("thesis_summary") or f"{action} quant {sym}")
        qsig["thesis_summary"] = f"{base_thesis} | Déclencheur: {reason} | MTF {b1d}/{b4h}/{b1h} | {cause_txt}"
        qsig["reasoning_source"] = "autonomous_quant_engine"
        return qsig

    route_mode = str(prep.get("route_mode") or "REJECT_FAST")
    src = "hybrid_fast_reject" if (route_mode == "REJECT_FAST" and cal_status == "CLEAR" and not surprises) else "autonomous_quant_engine"
    px = float((prep.get("live_telemetry") or {}).get("live_price") or qsig.get("entry_price") or 0.0)
    base_wait = str(qsig.get("thesis_summary") or "Aucun setup 3Y valide")
    return {
        "action": "WAIT",
        "entry_price": px,
        "stop_loss": px,
        "take_profit": px,
        "confidence": float(qsig.get("confidence") or 0.0),
        "thesis_summary": f"{base_wait} · {sym} {regime} (1D:{b1d}/4H:{b4h}/1H:{b1h}) · {cause_txt}",
        "invalidation_condition": str(qsig.get("invalidation_condition") or "Attente setup 3Y aligné"),
        "rules_applied": list(qsig.get("rules_applied") or []),
        "reasoning_source": src,
    }


def _parse_agy_brain_output(raw_out: str) -> tuple[str, dict[str, Any]]:
    """Parse `agy -p --output-format json` envelope and inner trading decision robustly."""
    if not raw_out.strip():
        raise ValueError("Réponse agy vide")
    envelope = _extract_first_json_dict(raw_out, preferred_key="response")
    conv_id = str(envelope.get("conversation_id") or "")
    resp_val = envelope.get("response", "")
    if isinstance(resp_val, dict):
        return conv_id, resp_val
    if not isinstance(resp_val, str) or not resp_val.strip():
        raise ValueError("Champ response agy vide")
    return conv_id, _extract_first_json_dict(resp_val, preferred_key="action")


def _process_broker_events(
    store: MarketStore,
    mem: CausalMemoryStore,
    cfg: SystemConfig,
    symbol: str,
    broker_result: dict[str, Any],
    notifier: TermuxNotifier | None = None,
) -> None:
    """Finalize closed trades and matured WAIT episodes into CausalMemoryStore so Fwd readiness advances."""
    closed_trades = broker_result.get("closed_trades") or []
    matured_waits = broker_result.get("matured_waits") or []
    if not closed_trades and not matured_waits:
        return
    agent = GoldAITraderAgent(store, mem, llm=None, cfg=cfg, symbol=symbol)
    pstore = PeriodStateStore(cfg.db_path.parent / "period_state.json")
    guard = AdaptivePeriodGuard(cfg.profit_lock, cfg.loss_breathing)
    for ct in closed_trades:
        try:
            pnl = float(ct.get("net_pnl_usd") or 0.0)
            agent.run_causal_post_mortem(
                episode_id=str(ct["episode_id"]),
                r_multiple=float(ct.get("r_multiple") or 0.0),
                mae_atr=float(ct.get("mae_atr") or 0.0),
                mfe_atr=float(ct.get("mfe_atr") or 0.0),
                net_pnl_usd=pnl,
            )
            now_dt = datetime.now(timezone.utc)
            acct_now = PaperBroker(cfg.db_path, cfg).get_account_state(int(now_dt.timestamp()))
            eq_now = float(acct_now["current_equity_usd"])
            pstate = pstore.load_or_rollover(eq_now, now_utc=now_dt)
            consec_after = (pstate.consecutive_losses_today + 1) if pnl < 0 else 0
            cd_until = guard.on_trade_closed(pnl, consec_after, now_dt)
            ratchet_tier = None
            ratchet_wins = None
            if cfg.strategy.use_ratchet_compounding:
                ratchet = RatchetCapitalManager(
                    RatchetCompoundingConfig(initial_tier_usd=cfg.initial_equity_usd),
                    current_tier_usd=(pstate.ratchet_tier_usd if pstate.ratchet_tier_usd > 0 else cfg.initial_equity_usd),
                    wins_above_next_tier=pstate.ratchet_wins_above,
                )
                ratchet_tier = ratchet.update_on_trade_close(eq_now, pnl)
                ratchet_wins = ratchet.wins_above_next_tier
            pstore.record_trade_close(
                pnl, eq_now, now_utc=now_dt, cooldown_until=cd_until, ratchet_tier_usd=ratchet_tier, ratchet_wins_above=ratchet_wins
            )
            if notifier is not None:
                notifier.send(
                    f"{symbol} {ct['exit_reason']}",
                    f"{ct['direction']} {ct['r_multiple']:+.2f}R (${pnl:+.2f})",
                    level="TRADE",
                )
        except Exception:
            pass
    for mw in matured_waits:
        try:
            agent.audit_wait_episode(mw)
        except Exception:
            pass


def _prepare_and_commit_brain_sync(
    symbol: str,
    cfg: SystemConfig,
    live_telemetry: dict[str, Any],
    decision: dict[str, Any] | None = None,
    notifier: TermuxNotifier | None = None,
    skip_sync: bool = False,
) -> dict[str, Any]:
    """Sync latest bars if preparing, gather causal context, or commit Antigravity decision."""
    store = MarketStore(cfg.db_path)
    mem = CausalMemoryStore(cfg.db_path)
    broker = PaperBroker(cfg.db_path, cfg)

    if decision is None:
        if not skip_sync:
            sync_all(cfg, binance_days_15m=7)
        for csym in list(dict.fromkeys([symbol, *SYMBOLS])):
            closures = broker.check_closures_and_waits(store, csym)
            _process_broker_events(store, mem, cfg, csym, closures, notifier=notifier)

    bundle = load_mtf_inputs_for_symbol(store, symbol, limit_intraday=350, limit_daily=150)
    mb = bundle["mtf_bars"]
    b15 = mb["15m"]
    b5 = mb["5m"]
    b1h = mb["1h"]
    b1d = mb["1d"]
    mtf = CausalMTFBuilder(symbol, b15, b5, b1h, b1d)
    mtf_1h = CausalMTFBuilder(symbol, b1h, [], b1h, b1d)
    as_of = max(
        int(time.time()) if _is_spot_bbo(symbol) and live_telemetry.get("live_price") else 0,
        (b15[-1].ts_utc + 900) if b15 else (b1h[-1].ts_utc + 3600),
    )
    agent = GoldAITraderAgent(store, mem, llm=None, cfg=cfg, symbol=symbol)
    ctx = agent.gather_context(mtf, as_of)
    ctx["symbol_meta"] = {
        "spot_counts": bundle["spot_counts"],
        "mtf_proxy_used": bundle["mtf_proxy_used"],
        "mtf_source": bundle["mtf_source"],
        "gc_last_price": bundle["gc_last_price"],
    }
    acct = broker.get_account_state(as_of)
    atr_1h = compute_atr(b1h[-25:], 14) if len(b1h) >= 2 else 0.0
    ctx["atr_1h"] = atr_1h

    if decision is None:
        q_prop, cal_st = evaluate_portfolio_signal(mtf, mtf_1h, store, symbol, as_of, cfg)
        has_news = (
            cal_st != "CLEAR"
            or bool(ctx["news_calendar"].get("recent_surprises"))
            or bool(ctx["news_calendar"].get("pair_matched_headlines"))
        )
        route_mode = route_decision_mode(q_prop.confidence, has_news)
        spec_q = get_instrument_spec(symbol)
        spread_q = float(live_telemetry.get("spread_usd") or (spec_q.base_half_spread * 2.0))
        cand_score = score_trade_candidate(
            q_prop,
            atr=float(atr_1h or (20.0 * spec_q.pip_size)),
            spread=spread_q,
            cal_status=cal_st,
            has_pair_news=bool(ctx["news_calendar"].get("pair_matched_headlines") or ctx["news_calendar"].get("recent_surprises")),
        )
        return {
            "context": ctx,
            "account": acct,
            "live_telemetry": live_telemetry,
            "as_of_ts": as_of,
            "quant_signal": q_prop.to_dict(),
            "candidate_score": cand_score,
            "route_mode": route_mode,
        }

    spec = get_instrument_spec(symbol)
    liq = ctx["structure"]["liquidity_and_session"]
    price = float(live_telemetry.get("live_price") or liq["current_price"])
    prop_raw_rules = list(decision.get("rules_applied", []))
    atr_15 = float(atr_1h if ("TF_1H" in prop_raw_rules and atr_1h > 0) else (ctx["structure"]["sweep_mss"].get("atr_15m") or (20.0 * spec.pip_size)))
    reg_sig = make_regime_signature(ctx["macro"], ctx["structure"])
    prop = TradeProposal(
        action=str(decision.get("action", "WAIT")).upper(),
        entry_price=float(decision.get("entry_price") or price),
        stop_loss=float(decision.get("stop_loss") or price),
        take_profit=float(decision.get("take_profit") or price),
        confidence=float(decision.get("confidence", 0.0)),
        thesis_summary=str(decision.get("thesis_summary", "")),
        invalidation_condition=str(decision.get("invalidation_condition", "")),
        regime_signature=reg_sig,
        rules_applied=prop_raw_rules,
        reasoning_source=str(decision.get("reasoning_source") or "antigravity_live_brain"),
    )

    # 1. Deterministic Playbook Rule Enforcement (never rely only on LLM prompt compliance)
    prop = apply_playbook_rules(prop, ctx["structure"], ctx["active_playbook_rules"])

    # 2. Entry price drift anti-hallucination guard & MARKET vs PENDING routing
    exec_mode = "WAIT"
    drift_note = ""
    if prop.action in ("LONG", "SHORT"):
        ok_drift, exec_mode, drift_note = classify_entry_execution(prop.entry_price, price, atr_15)
        if any("LIMIT" in r for r in prop.rules_applied):
            exec_mode = "PENDING"
        if not ok_drift:
            prop = TradeProposal(
                action="WAIT",
                entry_price=price,
                stop_loss=price,
                take_profit=price,
                confidence=0.0,
                thesis_summary=f"Bloqué ({drift_note}): {prop.thesis_summary}",
                invalidation_condition=prop.invalidation_condition,
                regime_signature=reg_sig,
                rules_applied=[*prop.rules_applied, "ENTRY_DRIFT_REJECTED"],
                reasoning_source=prop.reasoning_source,
            )

    spread_usd = float(live_telemetry.get("spread_usd") or (spec.base_half_spread * 2.0))
    q_usd = None
    if (not spec.quote_in_usd) and (not spec.base_is_usd):
        clean_s = symbol.replace("/", "").replace("_", "").upper()
        if clean_s.endswith("GBP"):
            gbp_b = store.load_bars("GBPUSD", "15m", limit=1) or store.load_bars("GBPUSD", "1h", limit=1)
            if gbp_b and gbp_b[-1].close > 0:
                q_usd = float(gbp_b[-1].close)
        elif clean_s.endswith("JPY"):
            jpy_b = store.load_bars("USDJPY", "15m", limit=1) or store.load_bars("USDJPY", "1h", limit=1)
            if jpy_b and jpy_b[-1].close > 0:
                q_usd = 1.0 / float(jpy_b[-1].close)

    # Evaluate Weekly/Daily AdaptivePeriodGuard + Ratchet + Pearson 20d + Triple-Swap
    pstore = PeriodStateStore(cfg.db_path.parent / "period_state.json")
    now_dt = datetime.fromtimestamp(as_of, tz=timezone.utc)
    pstate = pstore.load_or_rollover(float(acct["current_equity_usd"]), now_utc=now_dt)
    guard = AdaptivePeriodGuard(cfg.profit_lock, cfg.loss_breathing)
    guard.peak_weekly_pnl_usd = float(pstate.peak_weekly_pnl_usd)
    if pstate.cooldown_until_iso:
        try:
            guard.cooldown_until = datetime.fromisoformat(pstate.cooldown_until_iso)
        except ValueError:
            guard.cooldown_until = None
    gdec = guard.evaluate(
        now_utc=now_dt,
        equity_start_of_day=float(pstate.equity_start_of_day),
        equity_start_of_week=float(pstate.equity_start_of_week),
        daily_realized_pnl_usd=float(pstate.daily_realized_pnl_usd),
        weekly_realized_pnl_usd=float(pstate.weekly_realized_pnl_usd),
        unrealized_pnl_usd=0.0,
        trades_today=int(pstate.trades_today),
    )
    corr_mult = 1.0
    if prop.action in ("LONG", "SHORT"):
        with broker.connect() as conn:
            open_pairs = [
                (str(r["symbol"]), str(r["direction"]))
                for r in conn.execute("SELECT symbol, direction FROM paper_positions WHERE status = 'OPEN'").fetchall()
            ]
            active_same_sym = any(r[0] == symbol for r in open_pairs) or bool(
                conn.execute("SELECT 1 FROM paper_positions WHERE status = 'PENDING' AND symbol = ? LIMIT 1", (symbol,)).fetchone()
            )
        if active_same_sym:
            ccy_ok, ccy_reason = False, f"SAME_PAIR_ALREADY_ACTIVE ({symbol})"
        elif cfg.strategy.use_pearson_correlation and open_pairs:
            def _h1_rets(sym_r: str) -> list[float]:
                hb = store.load_bars(sym_r, "1h", limit=485)
                return [(hb[i].close - hb[i - 1].close) / hb[i - 1].close for i in range(1, len(hb)) if hb[i - 1].close > 0]

            ccy_ok, corr_mult, ccy_reason = check_dynamic_pair_correlation(
                symbol, prop.action, _h1_rets(symbol), [(osym, oside, _h1_rets(osym)) for osym, oside in open_pairs]
            )
        else:
            ccy_ok, ccy_reason = guard.check_currency_exposure(symbol, prop.action, open_pairs)

        sd_p = abs(prop.entry_price - prop.stop_loss)
        rr_p = (abs(prop.take_profit - prop.entry_price) / sd_p) if sd_p > 1e-9 else 0.0
        swap_blk, swap_reason = (
            is_triple_swap_blocked(symbol, prop.action, now_dt, rr_p)
            if cfg.loss_breathing.enable_anti_triple_swap
            else (False, "OK")
        )
        block_reason = None
        if not gdec.can_open_new_trade:
            block_reason = gdec.reason
        elif gdec.min_confidence_override is not None and prop.confidence < gdec.min_confidence_override:
            block_reason = f"A_PLUS_FILTER ({prop.confidence:.2f} < {gdec.min_confidence_override:.2f})"
        elif swap_blk:
            block_reason = swap_reason
        elif not ccy_ok:
            block_reason = ccy_reason
        if block_reason:
            prop = TradeProposal(
                action="WAIT",
                entry_price=price,
                stop_loss=price,
                take_profit=price,
                confidence=0.0,
                thesis_summary=f"Garde période ({block_reason}): {prop.thesis_summary}",
                invalidation_condition=prop.invalidation_condition,
                regime_signature=reg_sig,
                rules_applied=[*prop.rules_applied, "ADAPTIVE_PERIOD_GUARD"],
                reasoning_source=prop.reasoning_source,
            )

    tier_usd = (
        (pstate.ratchet_tier_usd if pstate.ratchet_tier_usd > 0 else float(acct["current_equity_usd"]))
        if cfg.strategy.use_ratchet_compounding
        else None
    )
    verdict = RiskEnforcer(cfg).validate(
        proposal=prop,
        equity_usd=float(acct["current_equity_usd"]),
        peak_equity_usd=float(acct["peak_equity_usd"]),
        daily_pnl_usd=float(acct["daily_pnl_usd"]),
        atr_15m=atr_15,
        current_spread_usd=spread_usd,
        calendar_status=ctx["news_calendar"]["calendar_status"],
        open_positions=int(acct["open_positions"]),
        symbol=symbol,
        quote_usd_rate=q_usd,
        risk_multiplier=gdec.risk_multiplier * corr_mult,
        equity_tier_usd=tier_usd,
    )
    ep_id = hashlib.sha256(f"{symbol}:{as_of}:{prop.action}:{prop.entry_price}:{time.time():.0f}".encode()).hexdigest()[:20]
    mem.record_episode(ep_id, as_of, symbol, ctx, prop, verdict)
    opened = None
    if verdict.approved and prop.action in ("LONG", "SHORT"):
        if exec_mode == "PENDING":
            ttl_s = (4 * 3600) if ("TF_1H" in prop.rules_applied) else 3600
            opened = broker.place_pending_order(
                episode_id=ep_id,
                symbol=symbol,
                direction=prop.action,
                created_ts=as_of,
                limit_price=prop.entry_price,
                stop_loss=prop.stop_loss,
                take_profit=prop.take_profit,
                size_oz=verdict.size_oz,
                atr_at_entry=atr_15,
                ttl_sec=ttl_s,
            )
        else:
            opened = broker.open_position(
                episode_id=ep_id,
                symbol=symbol,
                direction=prop.action,
                entry_ts=as_of,
                mid_price=price,
                stop_loss=prop.stop_loss,
                take_profit=prop.take_profit,
                size_oz=verdict.size_oz,
                atr_at_entry=atr_15,
                spread_usd=spread_usd,
            )
        if opened:
            pstore.record_trade_open(float(acct["current_equity_usd"]), now_utc=now_dt)
        if notifier is not None and opened:
            notifier.send(
                f"{symbol} {prop.action} ({exec_mode})",
                f"Entrée {_fmt_px(symbol, prop.entry_price)} SL {_fmt_px(symbol, prop.stop_loss)} TP {_fmt_px(symbol, prop.take_profit)} ({_fmt_size(symbol, verdict.size_oz)})",
                level="TRADE",
            )
    return {"episode_id": ep_id, "proposal": prop.to_dict(), "risk_verdict": verdict.to_dict(), "opened_position": opened, "exec_mode": exec_mode}


async def _run_antigravity_brain_cycle(
    state: LiveMarketState,
    cfg: SystemConfig,
    reason: str = "Manuel",
    symbol_lock: asyncio.Lock | None = None,
    notifier: TermuxNotifier | None = None,
    target_symbol: str | None = None,
) -> None:
    """Invoke headless Antigravity analytical brain (`agy -p`) asynchronously on any active pair."""
    sym = target_symbol or state.symbol
    ps = _ensure_pair(state, sym)
    if state.brain_running or ps.brain_running:
        return
    state.brain_running = True
    ps.brain_running = True
    ps.brain_status = "SYNC+ANALYSE..."
    ps.pending_brain_reason = ""
    if sym == state.symbol:
        state.brain_status = ps.brain_status
        state.pending_brain_reason = ""
    spec = get_instrument_spec(sym)
    active_cfg = SystemConfig.forex_desk() if spec.asset_class == "FOREX" else cfg

    cur_bids = ps.bids or (state.bids if sym == state.symbol else [])
    cur_asks = ps.asks or (state.asks if sym == state.symbol else [])
    cur_px = ps.last_price or (state.last_price if sym == state.symbol else 0.0)
    cur_bid = ps.best_bid or (state.best_bid if sym == state.symbol else 0.0)
    cur_ask = ps.best_ask or (state.best_ask if sym == state.symbol else 0.0)
    cur_spr = ps.spread or (state.spread if sym == state.symbol else 0.0)
    cur_bar = ps.live_bar or (state.live_bar if sym == state.symbol else None)
    bid_v = sum(q for _, q in cur_bids[:8])
    ask_v = sum(q for _, q in cur_asks[:8])
    imb_pct = round(bid_v / (bid_v + ask_v) * 100.0, 1) if (bid_v + ask_v) > 0 else 50.0
    telemetry = {
        "trigger_reason": reason,
        "live_price": cur_px,
        "best_bid": cur_bid,
        "best_ask": cur_ask,
        "spread_usd": cur_spr or (spec.base_half_spread * 2.0),
        "bid_imbalance_pct": imb_pct,
        "cvd_session_oz": round(ps.cvd_session, 4),
        "live_candle": (
            {
                "tf": cur_bar.timeframe,
                "o": cur_bar.open,
                "h": cur_bar.high,
                "l": cur_bar.low,
                "c": cur_bar.close,
                "v": cur_bar.volume,
            }
            if cur_bar
            else None
        ),
    }

    try:
        now_sync = time.time()
        sync_ttl = 60.0 if reason.startswith("Manuel") else 300.0
        do_full_sync = (now_sync - state.last_full_sync_ts) >= sync_ttl
        prep = await asyncio.to_thread(
            _prepare_and_commit_brain_sync, sym, active_cfg, telemetry, None, None, not do_full_sync
        )
        if do_full_sync:
            state.last_full_sync_ts = time.time()
        latest_px = ps.last_price or (state.last_price if sym == state.symbol else 0.0)
        if latest_px > 0:
            telemetry["live_price"] = latest_px
            telemetry["best_bid"] = ps.best_bid or cur_bid
            telemetry["best_ask"] = ps.best_ask or cur_ask
            telemetry["spread_usd"] = ps.spread or telemetry["spread_usd"]
            telemetry["cvd_session_oz"] = round(ps.cvd_session, 4)
            prep["live_telemetry"] = telemetry
        route_mode = str(prep.get("route_mode") or "RUN_LLM_COUNCIL")
        qsig = prep.get("quant_signal") or {}
        news_cal = prep.get("context", {}).get("news_calendar", {})
        cal_status_now = str(news_cal.get("calendar_status") or "CLEAR")
        # Only bypass REJECT_FAST on genuine economic surprises or active high-impact calendar windows (not stale 12h RSS headlines)
        has_active_macro_catalyst = bool(news_cal.get("recent_surprises")) or cal_status_now != "CLEAR"
        is_fluct_with_news = (
            any(reason.startswith(p) for p in ("Move ", "Sweep+MSS", "AsiaBreak", "Break ", "Surprise"))
            or ("Clôture" in reason)
        ) and has_active_macro_catalyst
        if not reason.startswith("Manuel") and not is_fluct_with_news and spec.asset_class == "FOREX" and route_mode == "REJECT_FAST" and qsig.get("action") == "WAIT":
            dec = {**qsig, "reasoning_source": "hybrid_fast_reject"}
        elif not reason.startswith("Manuel") and spec.asset_class == "FOREX" and route_mode == "EXECUTE_FAST" and qsig.get("action") in ("LONG", "SHORT"):
            dec = {**qsig, "reasoning_source": "hybrid_fast_track"}
        elif not state.use_agy:
            ps.brain_status = "MOTEUR IA..."
            if sym == state.symbol:
                state.brain_status = ps.brain_status
            dec = _build_autonomous_decision(sym, prep, reason)
        else:
            ps.brain_status = "CERVEAU AGY..."
            if sym == state.symbol:
                state.brain_status = ps.brain_status
            min_tp_txt = f"{spec.min_tp_pips:.0f} pips" if spec.asset_class == "FOREX" else "$10.00 (100+ pips)"
            pair_name, pair_drivers = ASSET_PROFILES.get(sym, (sym, "macro & liquidité"))
            pair_ccys = "/".join(news_cal.get("symbol_countries") or [])
            prompt = (
                f"Tu es le cerveau d'analyse institutionnel de Trader AI ({sym} · {pair_name} · drivers: {pair_drivers} · devises calendrier: {pair_ccys}, desk 6 paires EURUSD/USDCAD/USDJPY/EURGBP/EURJPY/GBPUSD, capital initial $110 + Ratchet, objectif 2 à 5 $/jour, sans USDT). "
                "INTERDICTION d'appeler des outils ou lire des fichiers. Analyse UNIQUEMENT le JSON ci-dessous "
                "(structure MTF 1W/1D/4H/1H/15m, liquidités, macro DXY/DFII10/US10Y/EURUSD/USDJPY/XAU/VIX, catalyseurs économiques `upcoming_high_impact`, `recent_surprises`, news filtrées pour cette paire `pair_matched_headlines` & `recent_headlines`, règles playbook, "
                "signal quant préparatoire `quant_signal`, positions paper et télémétrie Spot live) et retourne STRICTEMENT la décision JSON conforme au schéma. "
                f"ATTRIBUTION CAUSALE OBLIGATOIRE POUR {sym} : face au déclencheur '{reason}', vérifie `pair_matched_headlines` et `recent_surprises` pour identifier quelle news ou publication macro ({pair_ccys}) a engendré la fluctuation actuelle de {sym}, évalue si c'est un spike spéculatif passager ou un vrai flux fondamental, et cite cette cause exacte dans `thesis_summary` (même si décision = WAIT). "
                "Exploite les fondamentaux (taux réels, DXY, Fed/ECB/BoJ/BoC/BoE, NFP/ISM/JOLTS à venir) pour valider ou opposer un veto contextuel. "
                "Règles validées sur 3 ans HistData 2024-2026 (desk 6 paires : PF 1.91, WR 64.1%, DD 23.8%, ~4.80 $/j) : "
                "1) Spécialisation par paire : "
                "- EURUSD (clôture 1H, tag `TF_1H`, stop >= 22p) : `COMP_BREAK` (1D==4H==1H) et `SWEEP_MSS` (Runner 8R). "
                "- USDCAD (clôture 1H, tag `TF_1H`, stop >= 1.1*ATR) : `NY_OVERLAP_PB` (13h-16h30 UTC en TRENDING) ou `SWEEP_MSS` avec entrée `LIMIT38` (retracement 38.2%). "
                "- USDJPY (15m) : `RANGING_MEAN_REVERSION` uniquement (`regime == RANGING`, rejet borne PDH/PDL ou Asia H/L, RSI extreme) ; interdiction des breakouts/sweeps USDJPY 15m. "
                "- EURGBP (clôture 1H, tag `TF_1H`, stop >= 1.1*ATR) : `SWEEP_MSS` avec entrée `LIMIT50` (retracement 50%, TP 6R). "
                "- EURJPY (clôture 1H, tag `TF_1H`, stop >= 1.1*ATR) : `SWEEP_MSS` avec entrée `LIMIT50` (retracement 50%, TP 6R, PF 3.05 sur 3 ans). "
                "- GBPUSD (clôture 1H, tag `TF_1H`, stop >= 1.1*ATR) : `SWEEP_MSS` avec entrée `LIMIT50` (retracement 50%, TP 6R, PF 1.89 sur 3 ans). "
                "2) Gestion active des sorties 3 TP : TP1 33% à +1.5R (+ BE +0.1R), TP2 33% à +3.0R (+ SL +1.5R), TP3 Runner 34% jusqu'à +6R/+8R (ou Time-Stop à 20 bougies si stagnant ±0.4R avant TP1). "
                "3) Protection, Corrélation & Gains non plafonnés : max 4 positions simultanées, corrélation glissante Pearson 20j sur 1H, anti-triple-swap mercredi soir, seuils % dynamiques + Ratchet + sizing pondéré par conviction + aucun plafond de gain journalier (laisser courir les setups A+, objectif semaine $18.00+). "
                f"Cible >= {min_tp_txt}, confiance >= 0.65 (réserver >= 0.85 uniquement si alignement HTF + Killzone clair). "
                "Rédige thesis_summary et invalidation_condition en français clair et précis avec les niveaux exacts.\n"
                f"Données:\n{json.dumps(prep, separators=(',', ':'))}"
            )

            try:
                proc = await asyncio.create_subprocess_exec(
                    "agy",
                    "-p",
                    prompt,
                    "--dangerously-skip-permissions",
                    "--output-format",
                    "json",
                    "--json-schema",
                    _BRAIN_DECISION_SCHEMA,
                    "--disable-slash-commands",
                    "--effort",
                    "medium",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=90.0)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                    raise TimeoutError("Timeout agy (90s)")
                raw_out = stdout_b.decode("utf-8", errors="replace").strip()
                conv_id, dec = _parse_agy_brain_output(raw_out)
                state.brain_conv_id = conv_id
            except FileNotFoundError:
                # Fallback seamlessly to autonomous engine if `agy` is absent (e.g. headless VPS)
                dec = _build_autonomous_decision(sym, prep, reason)

        if symbol_lock is not None:
            async with symbol_lock:
                committed = await asyncio.to_thread(_prepare_and_commit_brain_sync, sym, active_cfg, telemetry, dec, notifier)
        else:
            committed = await asyncio.to_thread(_prepare_and_commit_brain_sync, sym, active_cfg, telemetry, dec, notifier)
        prop = committed["proposal"]
        rv = committed["risk_verdict"]

        ps.brain_last_ts = time.time()
        ps.brain_last_price = float(ps.last_price or prop["entry_price"])
        ps.brain_last_action = prop["action"]
        ps.brain_last_confidence = float(prop["confidence"])
        ps.brain_last_thesis = prop["thesis_summary"]
        tag = f"{prop['action']} {int(prop['confidence']*100)}%"
        if rv.get("approved"):
            tag += f" ({_fmt_size(sym, float(rv['size_oz']))})"
        ps.brain_status = tag
        if rv.get("approved"):
            _append_funnel_event(
                cfg,
                state,
                sym,
                "EXEC",
                "APPROVED",
                f"{prop['action']} {int(prop['confidence']*100)}%",
                f"{_fmt_size(sym, float(rv['size_oz']))}",
            )
        elif prop.get("action") in ("LONG", "SHORT"):
            _append_funnel_event(
                cfg,
                state,
                sym,
                "EXEC",
                "REJECTED",
                ",".join(rv.get("rejection_reasons") or ["RISK"]),
                f"{prop['action']} {int(prop['confidence']*100)}%",
            )
        else:
            _append_funnel_event(
                cfg,
                state,
                sym,
                "EXEC",
                "FILTERED",
                "WAIT",
                str(prop.get("thesis_summary") or reason)[:60],
            )

        data = await asyncio.to_thread(_load_multi_db_snapshot_sync, _active_symbols(state), state.symbol, cfg)
        _apply_snapshot_to_state(state, data)
    except Exception as exc:
        ps.brain_status = f"ERR:{str(exc)[:10]}"
        ps.brain_last_ts = time.time()
        if (ps.last_price or cur_px) > 0:
            ps.brain_last_price = float(ps.last_price or cur_px)
    finally:
        ps.brain_running = False
        state.brain_running = any(p.brain_running for p in state.pairs.values())
        _sync_pair_to_focused_state(state, sym)


def _detect_pair_trigger_reason(
    sym: str,
    last_price: float,
    brain_last_ts: float,
    brain_last_price: float,
    pending_reason: str,
    struct: dict[str, Any],
    as_of_ts: int,
    episodes: list[dict[str, Any]],
    last_sweep_keys: dict[str, tuple[int, str]],
    init_triggered_syms: set[str],
    last_asia_breaks: dict[tuple[str, str], float] | None = None,
) -> str:
    if pending_reason:
        return pending_reason
    now = time.time()
    cooldown_ok = (now - brain_last_ts) >= 180.0
    if not cooldown_ok:
        return ""
    if last_price > 0 and brain_last_price > 0:
        move_pct = abs(last_price - brain_last_price) / brain_last_price * 100.0
        if move_pct >= 0.15:
            return f"Move {move_pct:.2f}%"
    if struct:
        liq = struct.get("liquidity_and_session", {})
        sweep_sig = str(struct.get("sweep_mss", {}).get("signal", "NONE"))
        brk_sig = str(struct.get("asia_breakout", {}).get("signal", "NONE"))
        active_sig = sweep_sig if sweep_sig != "NONE" else brk_sig
        sweep_key = (int(as_of_ts or 0), active_sig)
        if (
            active_sig in ("BULLISH_SWEEP_MSS", "BEARISH_SWEEP_MSS", "BULLISH_ASIA_BREAK", "BEARISH_ASIA_BREAK", "BULLISH", "BEARISH")
            and sweep_key != last_sweep_keys.get(sym)
        ):
            already_logged = any(
                int(ep.get("ts_utc") or 0) == int(as_of_ts or 0)
                and ep.get("reasoning_source") == "antigravity_live_brain"
                for ep in (episodes or [])
            )
            last_sweep_keys[sym] = sweep_key
            if not already_logged:
                prefix = "Sweep+MSS" if sweep_sig != "NONE" else "AsiaBreak"
                return f"{prefix} {active_sig}"
        if last_price > 0:
            asia_hi = float(liq.get("asia_high") or 0.0)
            asia_lo = float(liq.get("asia_low") or 0.0)
            if asia_hi > 0 and last_price >= asia_hi and brain_last_price < asia_hi:
                if last_asia_breaks is None or last_asia_breaks.get((sym, "HIGH")) != round(asia_hi, 6):
                    return "Break AsiaHigh"
            if asia_lo > 0 and last_price <= asia_lo and brain_last_price > asia_lo:
                if last_asia_breaks is None or last_asia_breaks.get((sym, "LOW")) != round(asia_lo, 6):
                    return "Break AsiaLow"
    if not episodes and brain_last_ts == 0 and sym not in init_triggered_syms:
        return f"Analyse initiale {sym}"
    return ""


def _score_trigger_priority(
    reason: str,
    struct: dict[str, Any],
    last_conf: float,
    has_open_pos: bool,
    is_focus: bool,
) -> float:
    """Rank simultaneous brain triggers across watched pairs so highest-edge setups run first."""
    base = 50.0
    if reason.startswith("Manuel"):
        base = 500.0
    elif reason.startswith("Surprise"):
        base = 350.0
    elif reason.startswith(("Sweep+MSS", "AsiaBreak", "Break ")):
        base = 240.0
    elif reason.startswith("Move "):
        base = 190.0
    elif reason.startswith("Clôture"):
        base = 160.0
    sig = str((struct or {}).get("sweep_mss", {}).get("signal") or "NONE")
    if sig != "NONE":
        base += 45.0
    if has_open_pos:
        base += 25.0
    if is_focus:
        base += 5.0
    base += max(0.0, min(1.0, float(last_conf or 0.0))) * 30.0
    return base


async def _brain_watchdog_loop(
    state: LiveMarketState,
    cfg: SystemConfig,
    stop_evt: asyncio.Event,
    symbol_lock: asyncio.Lock | None = None,
    notifier: TermuxNotifier | None = None,
) -> None:
    """Monitor ALL traded pairs simultaneously, rank colliding triggers, and respect daily profit target lock."""
    brain_task: asyncio.Task | None = None
    last_sweep_keys: dict[str, tuple[int, str]] = {}
    last_asia_breaks: dict[tuple[str, str], float] = {}
    init_triggered_syms: set[str] = set()
    last_filter_log_ts: dict[str, float] = {}
    while not stop_evt.is_set():
        await asyncio.sleep(1.0)
        if stop_evt.is_set():
            break
        if not state.brain_auto or state.brain_running or (brain_task and not brain_task.done()):
            continue

        acct_eq = float((state.acct or {}).get("current_equity_usd") or cfg.initial_equity_usd)
        daily_realized = float((state.acct or {}).get("daily_pnl_usd") or 0.0)
        daily_target = (
            max(cfg.profit_lock.daily_soft_target_usd, acct_eq * cfg.profit_lock.daily_soft_target_pct)
            if cfg.profit_lock.use_dynamic_pct_limits
            else cfg.profit_lock.daily_soft_target_usd
        )
        daily_locked = daily_target > 0 and daily_realized >= daily_target and not state.open_pos
        open_syms = {str(p.get("symbol")) for p in (state.open_pos or [])}
        now_w = time.time()

        def _throttled_funnel(key: str, sym_f: str, stage: str, status: str, rsn: str, det: str = "") -> None:
            if (now_w - last_filter_log_ts.get(key, 0.0)) >= 180.0:
                last_filter_log_ts[key] = now_w
                _append_funnel_event(cfg, state, sym_f, stage, status, rsn, det)

        target_sym = ""
        reason = ""
        if not state.pairs:
            # Single-pair standalone fallback (unit test compatibility)
            cand_reason = _detect_pair_trigger_reason(
                state.symbol,
                state.last_price,
                state.brain_last_ts,
                state.brain_last_price,
                state.pending_brain_reason,
                state.struct,
                state.as_of_ts,
                state.episodes,
                last_sweep_keys,
                init_triggered_syms,
                last_asia_breaks,
            )
            if cand_reason and (not daily_locked or cand_reason.startswith("Manuel")):
                reason = cand_reason
                target_sym = state.symbol
            elif cand_reason and daily_locked:
                _throttled_funnel(f"lock:{state.symbol}", state.symbol, "GATE", "FILTERED", "DAILY_LOCK", f"${daily_realized:+.2f}")
        else:
            ranked: list[tuple[float, str, str]] = []
            for sym in _active_symbols(state):
                ps = state.pairs.get(sym)
                if ps is None or ps.brain_running:
                    continue
                cand_reason = _detect_pair_trigger_reason(
                    sym,
                    ps.last_price,
                    ps.brain_last_ts,
                    ps.brain_last_price,
                    ps.pending_brain_reason,
                    ps.struct,
                    ps.as_of_ts,
                    ps.episodes,
                    last_sweep_keys,
                    init_triggered_syms,
                    last_asia_breaks,
                )
                if not cand_reason:
                    continue
                if daily_locked and not cand_reason.startswith(("Manuel", "Surprise")):
                    _throttled_funnel(f"lock:{sym}", sym, "GATE", "FILTERED", "DAILY_LOCK", f"${daily_realized:+.2f}")
                    continue
                spec_s = get_instrument_spec(sym)
                if not cand_reason.startswith("Manuel") and ps.spread > 0 and ps.spread >= spec_s.max_allowed_spread:
                    _throttled_funnel(f"spr:{sym}", sym, "GATE", "FILTERED", "SPREAD_HIGH", f"{ps.spread:.{spec_s.price_decimals}f}")
                    continue
                prio = _score_trigger_priority(
                    cand_reason, ps.struct, ps.brain_last_confidence, sym in open_syms, sym == state.symbol
                )
                ranked.append((prio, sym, cand_reason))
            if ranked:
                ranked.sort(key=lambda item: item[0], reverse=True)
                _, target_sym, reason = ranked[0]
                if len(ranked) > 1:
                    _append_funnel_event(cfg, state, target_sym, "RANK", "SELECTED", reason[:30], f"#1/{len(ranked)}")
                    for idx_r, (_, r_sym, r_rsn) in enumerate(ranked[1:], start=2):
                        _throttled_funnel(f"rk:{r_sym}", r_sym, "RANK", "FILTERED", f"RANK_{idx_r}", f"<{target_sym}")

        if reason and target_sym:
            init_triggered_syms.add(target_sym)
            if reason in ("Break AsiaHigh", "Break AsiaLow"):
                t_struct = state.pairs[target_sym].struct if target_sym in state.pairs else state.struct
                t_liq = (t_struct or {}).get("liquidity_and_session", {})
                if reason == "Break AsiaHigh" and t_liq.get("asia_high"):
                    last_asia_breaks[(target_sym, "HIGH")] = round(float(t_liq["asia_high"]), 6)
                elif reason == "Break AsiaLow" and t_liq.get("asia_low"):
                    last_asia_breaks[(target_sym, "LOW")] = round(float(t_liq["asia_low"]), 6)
            brain_task = asyncio.create_task(
                _run_antigravity_brain_cycle(
                    state,
                    cfg,
                    reason,
                    symbol_lock=symbol_lock,
                    notifier=notifier,
                    target_symbol=target_sym,
                )
            )


_VIEW_MODES = ["auto", "live", "book", "mtf", "ai"]


def _dispatch_ctrl_hotkey(ch: str, state: LiveMarketState) -> str | None:
    """Handle Ctrl+key hotkeys only; ignore all plain letters/digits to prevent accidental typing triggers."""
    if ch in ("\x11", "\x18"):  # Ctrl+Q or Ctrl+X -> Quit
        return "QUIT"
    if ch == "\x16":  # Ctrl+V -> Cycle view mode
        idx = (_VIEW_MODES.index(state.view_mode) + 1) % len(_VIEW_MODES) if state.view_mode in _VIEW_MODES else 0
        state.view_mode = _VIEW_MODES[idx]
        return "VIEW"
    if ch == "\x01":  # Ctrl+A -> Trigger AGY brain on focused pair
        return "ANALYZE"
    if ch == "\x0f":  # Ctrl+O -> Toggle Auto brain (Ctrl+B is reserved for tmux prefix)
        state.brain_auto = not state.brain_auto
        return "AUTO"
    if ch == "\x10":  # Ctrl+P -> Cycle focused pair without interrupting multi-pair live streams
        active = _active_symbols(state)
        idx = (active.index(state.symbol) + 1) % len(active) if state.symbol in active else 0
        state.symbol = active[idx]
        if state.symbol in state.pairs:
            _sync_pair_to_focused_state(state, state.symbol)
        else:
            state.last_price = 0.0
            state.prev_price = 0.0
            state.best_bid = 0.0
            state.best_ask = 0.0
            state.spread = 0.0
            state.open_24h_ref = 0.0
            state.live_bar = None
            state.brain_status = "SYNC..."
        return "PAIR"
    if ch == "\x14":  # Ctrl+T -> Cycle timeframe
        idx = (TIMEFRAMES.index(state.chart_tf) + 1) % len(TIMEFRAMES)
        state.chart_tf = TIMEFRAMES[idx]
        state.live_bar = None
        state.stream_generation += 1
        return "TF"
    if ch == "\x13":  # Ctrl+S -> Sync
        return "SYNC"
    return None


async def watch_async(
    symbol: str = "EURUSD",
    chart_tf: str = "15m",
    fps: float = 5.0,
    symbols: list[str] | None = None,
    use_agy: bool = False,
    headless: bool = False,
) -> None:
    """True real-time simultaneous multi-pair Termux TUI or 24/7 headless VPS runner (independent of `agy`)."""
    cfg = SystemConfig.forex_desk() if get_instrument_spec(symbol).asset_class == "FOREX" else SystemConfig()
    notifier = TermuxNotifier(cfg.db_path.parent / "alerts.jsonl")
    notifier.acquire_wake_lock()
    symbol_lock = asyncio.Lock()

    state = LiveMarketState(symbol=symbol, chart_tf=chart_tf, custom_symbols=list(symbols or []), use_agy=use_agy)
    initial = await asyncio.to_thread(_load_multi_db_snapshot_sync, _active_symbols(state), symbol, cfg)
    _apply_snapshot_to_state(state, initial)
    for ps in state.pairs.values():
        if ps.last_price > 0:
            ps.brain_last_price = ps.last_price
    if state.last_price > 0:
        state.brain_last_price = state.last_price

    stop_evt = asyncio.Event()
    ws_task = asyncio.create_task(_stream_market_data(state, cfg, stop_evt))
    db_task = asyncio.create_task(_background_db_refresher(state, cfg, stop_evt))
    macro_task = asyncio.create_task(_background_macro_news_refresher(state, cfg, stop_evt))
    brain_watch_task = asyncio.create_task(_brain_watchdog_loop(state, cfg, stop_evt, symbol_lock=symbol_lock, notifier=notifier))
    sync_task: asyncio.Task | None = None
    manual_brain_task: asyncio.Task | None = None

    if headless:
        print(
            f"[GOLD_AI_TRADER] Mode headless 24/7 démarré | paires={','.join(_active_symbols(state))} | use_agy={use_agy}",
            flush=True,
        )
        last_hb = 0.0
        try:
            while not stop_evt.is_set():
                now_h = time.time()
                if (now_h - last_hb) >= 300.0:
                    last_hb = now_h
                    eq = float((state.acct or {}).get("current_equity_usd") or cfg.initial_equity_usd)
                    live_n = sum(1 for s in _active_symbols(state) if (state.pairs.get(s) and state.pairs[s].ws_connected))
                    print(
                        f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] live={live_n}/{len(_active_symbols(state))} eq=${eq:.2f} open={len(state.open_pos)} pending={len(state.pending_pos)} brain={state.brain_status}",
                        flush=True,
                    )
                await asyncio.sleep(1.0)
        except KeyboardInterrupt:
            stop_evt.set()
        finally:
            stop_evt.set()
            ws_task.cancel()
            db_task.cancel()
            macro_task.cancel()
            brain_watch_task.cancel()
            await asyncio.gather(ws_task, db_task, macro_task, brain_watch_task, return_exceptions=True)
        return

    console = Console(color_system="truecolor")
    fd = sys.stdin.fileno() if os.isatty(sys.stdin.fileno()) else None
    old_settings = termios.tcgetattr(fd) if fd is not None else None

    frame_dt = 1.0 / max(1.0, fps)
    try:
        if old_settings is not None and fd is not None:
            tty.setcbreak(fd)
            # Disable XON/XOFF so Ctrl+S and Ctrl+Q reach the app instead of freezing terminal output
            ctrl_attr = termios.tcgetattr(fd)
            ctrl_attr[0] &= ~(termios.IXON | termios.IXOFF)
            termios.tcsetattr(fd, termios.TCSANOW, ctrl_attr)
        with Live(console=console, screen=True, auto_refresh=False) as live:
            while not stop_evt.is_set():
                cols, rows = console.size
                renderable = build_responsive_layout(state, cols, rows)
                live.update(renderable, refresh=True)

                # Non-blocking keyboard poll during frame sleep while yielding to asyncio loop
                deadline = time.monotonic() + frame_dt
                while time.monotonic() < deadline and not stop_evt.is_set():
                    if old_settings is not None and fd is not None:
                        rlist, _, _ = select.select([sys.stdin], [], [], 0)
                        if rlist:
                            ch = sys.stdin.read(1)
                            if ch == "\x10":  # Ctrl+P needs symbol_lock
                                async with symbol_lock:
                                    act = _dispatch_ctrl_hotkey(ch, state)
                            else:
                                act = _dispatch_ctrl_hotkey(ch, state)
                            if act == "QUIT":
                                stop_evt.set()
                                break
                            if act == "ANALYZE" and not state.brain_running and (manual_brain_task is None or manual_brain_task.done()):
                                manual_brain_task = asyncio.create_task(_run_antigravity_brain_cycle(state, cfg, "Manuel (^A)", symbol_lock=symbol_lock, notifier=notifier))
                            elif act == "SYNC" and (sync_task is None or sync_task.done()):
                                sync_task = asyncio.create_task(_run_sync_background(state, cfg, notifier=notifier))
                            if act is not None:
                                await asyncio.sleep(0)
                                break
                    await asyncio.sleep(0.04)
    except KeyboardInterrupt:
        stop_evt.set()
    finally:
        stop_evt.set()
        ws_task.cancel()
        db_task.cancel()
        macro_task.cancel()
        brain_watch_task.cancel()
        if sync_task and not sync_task.done():
            sync_task.cancel()
        if manual_brain_task and not manual_brain_task.done():
            manual_brain_task.cancel()
        await asyncio.gather(ws_task, db_task, macro_task, brain_watch_task, return_exceptions=True)
        if old_settings is not None and fd is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def watch_loop(
    symbol: str = "EURUSD",
    chart_tf: str = "15m",
    refresh_sec: int = 10,
    symbols: list[str] | None = None,
    use_agy: bool = False,
    headless: bool = False,
) -> None:
    """Entry point for real-time interactive Termux TUI or 24/7 headless VPS daemon."""
    _ = refresh_sec
    asyncio.run(
        watch_async(
            symbol=symbol,
            chart_tf=chart_tf,
            fps=5.0,
            symbols=symbols,
            use_agy=use_agy,
            headless=headless,
        )
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Gold AI Trader — Real-Time Termux TUI & Headless VPS Runner")
    p.add_argument("--symbol", default="EURUSD", choices=ALL_SUPPORTED_SYMBOLS)
    p.add_argument("--symbols", default="", help="Liste CSV de paires simultanées (ex: EURUSD,EURJPY,GBPUSD)")
    p.add_argument("--all-fx", action="store_true", help="Surveiller simultanément les 9 paires Forex majeures/cross")
    p.add_argument("--tf", default="15m", choices=TIMEFRAMES)
    p.add_argument("--watch", action="store_true", help="Mode temps réel WebSocket interactif dans Termux")
    p.add_argument("--headless", action="store_true", help="Mode serveur 24/7 sans interface TUI (idéal VPS/systemd)")
    p.add_argument("--use-agy", action="store_true", help="Activer optionnellement `agy -p` (désactivé par défaut)")
    p.add_argument("--interval", type=int, default=10, help="Conservé pour compatibilité")
    p.add_argument("--width", type=int, default=None, help="Forcer largeur snapshot (auto par défaut)")
    p.add_argument("--no-color", action="store_true")
    p.add_argument("--no-live-quote", action="store_true")
    p.add_argument("--sync", action="store_true", help="Synchroniser avant affichage")
    p.add_argument("--catchup", action="store_true", help="Rattraper la coupure offline, activer les trades manqués et enregistrer le briefing")
    args = p.parse_args()

    custom_syms: list[str] | None = None
    if args.all_fx:
        custom_syms = list(ALL_FX_SYMBOLS)
    elif args.symbols.strip():
        custom_syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]

    cfg = SystemConfig.forex_desk() if get_instrument_spec(args.symbol).asset_class == "FOREX" else SystemConfig()
    if args.catchup:
        rep = run_offline_catchup_and_briefing(cfg=cfg, symbols=custom_syms or SYMBOLS, sync=True, activate=True)
        print(rep.get("briefing_text", ""))
    elif args.sync:
        sync_all(cfg, binance_days_15m=30)
        store = MarketStore(cfg.db_path)
        PaperBroker(cfg.db_path, cfg).check_closures_and_waits(store, args.symbol)

    if args.watch or args.headless:
        watch_loop(
            args.symbol,
            chart_tf=args.tf,
            refresh_sec=args.interval,
            symbols=custom_syms,
            use_agy=bool(args.use_agy),
            headless=bool(args.headless),
        )
    else:
        print(
            render_termux_panel(
                args.symbol,
                chart_tf=args.tf,
                cfg=cfg,
                with_live_quote=not args.no_live_quote,
                use_color=not args.no_color,
                width=args.width,
                symbols=custom_syms,
            )
        )


if __name__ == "__main__":
    main()
