"""Offline-to-online causal catchup replay, automatic trade activation, and French morning briefing."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from ..config import SystemConfig, get_instrument_spec, price_decimals
from ..data.store import Bar, MarketStore
from ..data.sync import sync_all
from ..engine.mtf import CausalMTFBuilder
from ..engine.quant_tools import (
    CausalMacroCache,
    analyze_macro_regime,
    analyze_news_and_calendar,
    analyze_structure_mtf,
    compute_atr,
    evaluate_calendar_surprise,
)
from .compounding import RatchetCapitalManager, RatchetCompoundingConfig
from .memory import CausalMemoryStore, make_regime_signature
from .orchestrator import GoldAITraderAgent, evaluate_portfolio_signal, score_trade_candidate
from .paper_broker import PaperBroker
from .period_state import PeriodStateStore
from .risk import (
    AdaptivePeriodGuard,
    RiskEnforcer,
    check_dynamic_pair_correlation,
    is_triple_swap_blocked,
)
from .schemas import TradeProposal

DEFAULT_CATCHUP_SYMBOLS: tuple[str, ...] = ("EURUSD", "USDCAD", "USDJPY", "EURGBP", "EURJPY", "GBPUSD")


def _cross_usd_rate(symbol: str, quote_bars_15m: dict[str, list[Bar]], quote_bars_1h: dict[str, list[Bar]], ts_utc: int) -> float | None:
    clean = symbol.replace("/", "").replace("_", "").upper()
    if clean.endswith("GBP"):
        for src in (quote_bars_15m.get("GBPUSD", []), quote_bars_1h.get("GBPUSD", [])):
            val = [b.close for b in src if b.ts_utc <= ts_utc and b.close > 0]
            if val:
                return float(val[-1])
    if clean.endswith("JPY"):
        for src in (quote_bars_15m.get("USDJPY", []), quote_bars_1h.get("USDJPY", [])):
            val = [b.close for b in src if b.ts_utc <= ts_utc and b.close > 0]
            if val:
                return 1.0 / float(val[-1])
    return None


def _finalize_closed_event(
    store: MarketStore,
    mem: CausalMemoryStore,
    broker: PaperBroker,
    pstore: PeriodStateStore,
    guard: AdaptivePeriodGuard,
    cfg: SystemConfig,
    symbol: str,
    ct: dict[str, Any],
    exit_dt: datetime,
) -> None:
    """Sync causal post-mortem, PeriodStateStore, and Ratchet tier when a trade closes during replay."""
    pnl = float(ct.get("net_pnl_usd") or 0.0)
    ep_id = str(ct["episode_id"])
    agent = GoldAITraderAgent(store, mem, llm=None, cfg=cfg, symbol=symbol)
    try:
        agent.run_causal_post_mortem(
            episode_id=ep_id,
            r_multiple=float(ct.get("r_multiple") or 0.0),
            mae_atr=float(ct.get("mae_atr") or 0.0),
            mfe_atr=float(ct.get("mfe_atr") or 0.0),
            net_pnl_usd=pnl,
        )
    except Exception:
        pass
    acct_now = broker.get_account_state(int(exit_dt.timestamp()))
    eq_now = float(acct_now["current_equity_usd"])
    pstate = pstore.load_or_rollover(eq_now, now_utc=exit_dt)
    consec_after = (pstate.consecutive_losses_today + 1) if pnl < 0 else 0
    cd_until = guard.on_trade_closed(pnl, consec_after, exit_dt)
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
        pnl_usd=pnl,
        new_equity=eq_now,
        now_utc=exit_dt,
        cooldown_until=cd_until,
        ratchet_tier_usd=ratchet_tier,
        ratchet_wins_above=ratchet_wins,
    )


def format_catchup_briefing(report: dict[str, Any]) -> str:
    """Render concise mobile-safe French catchup briefing of everything that happened offline."""
    w = report.get("window", {})
    acct_b = report.get("account_before", {})
    acct_a = report.get("account_after", {})
    lines = [
        f"BRIEFING RATTRAPAGE · {w.get('start_iso', '?')} -> {w.get('end_iso', '?')} ({w.get('hours', 0)}h)",
        f"Capital: ${float(acct_b.get('current_equity_usd', 0)):.2f} -> ${float(acct_a.get('current_equity_usd', 0)):.2f} | Pos ouvertes: {acct_a.get('open_positions', 0)}/4 | Pending: {len(report.get('pending_now', []))}",
    ]

    pre_closed = report.get("existing_trades_closed", [])
    pre_still_open = report.get("existing_trades_still_open", [])
    if pre_closed or pre_still_open:
        lines.append("\n[Trades déjà en cours]")
        for c in pre_closed:
            lines.append(
                f"  - CLÔTURÉ {c['symbol']} {c['direction']} ({c['exit_reason']}): {c['net_pnl_usd']:+.2f}$ ({c['r_multiple']:+.2f}R) @ {c['exit_fill']}"
            )
        for o in pre_still_open:
            lines.append(
                f"  - TOUJOURS OUVERT {o['symbol']} {o['direction']} @ {o['entry_fill']} (SL {o['stop_loss']}, bars={o.get('bars_held', 0)})"
            )

    replayed = report.get("missed_trades", [])
    if replayed:
        lines.append(f"\n[Signaux détectés / activés pendant la coupure: {len(replayed)}]")
        for t in replayed:
            st = t.get("status_now", "TRIGGERED")
            pnl_s = f" | {t['net_pnl_usd']:+.2f}$ ({t['r_multiple']:+.2f}R) [{t.get('exit_reason','')}]" if "net_pnl_usd" in t else ""
            lines.append(
                f"  - {t['time_utc']} {t['symbol']} {t['direction']} ({t['mode']}) @ {t['entry_price']} conf={t['confidence']:.2f} -> {st}{pnl_s}"
            )
    else:
        lines.append("\n[Aucun nouveau signal 3Y détecté pendant la coupure]")

    surprises = report.get("macro_surprises", [])
    headlines = report.get("top_headlines", [])
    if surprises or headlines:
        lines.append("\n[News & Surprises Macro de la coupure]")
        for s in surprises[:5]:
            lines.append(f"  - [{s.get('country','')}] {s.get('title','')} : réel {s.get('actual')} vs prév {s.get('forecast')} ({s.get('surprise_bias')})")
        for h in headlines[:4]:
            lines.append(f"  - ({h.get('source','')}) {str(h.get('title',''))[:80]}")
    return "\n".join(lines)


def run_offline_catchup_and_briefing(
    cfg: SystemConfig | None = None,
    symbols: Sequence[str] = DEFAULT_CATCHUP_SYMBOLS,
    since_ts: int | None = None,
    sync: bool = True,
    activate: bool = True,
) -> dict[str, Any]:
    """
    Re-sync real market/macro/news data after an offline period, settle open/pending paper trades,
    causally replay missed 15m bars across all `symbols`, activate valid trades onto `PaperBroker`,
    and build a concise French briefing.
    """
    cfg = cfg or SystemConfig.forex_desk()
    sync_summary: dict[str, Any] = {}
    if sync:
        sync_summary = sync_all(cfg, binance_days_15m=30)

    store = MarketStore(cfg.db_path)
    mem = CausalMemoryStore(cfg.db_path)
    broker = PaperBroker(cfg.db_path, cfg)
    pstore = PeriodStateStore(cfg.db_path.parent / "period_state.json")
    cursor_path = cfg.db_path.parent / "catchup_cursor.json"
    briefing_path = cfg.db_path.parent / "last_catchup_briefing.json"

    bars15_map: dict[str, list[Bar]] = {}
    bars1h_map: dict[str, list[Bar]] = {}
    bars1d_map: dict[str, list[Bar]] = {}
    latest_closed_ts = 0
    for sym in symbols:
        b15 = store.load_bars(sym, "15m")
        b1h = store.load_bars(sym, "1h")
        b1d = store.load_bars(sym, "1d")
        bars15_map[sym] = b15
        bars1h_map[sym] = b1h
        bars1d_map[sym] = b1d
        if b15:
            latest_closed_ts = max(latest_closed_ts, b15[-1].ts_utc + 900)

    if latest_closed_ts <= 0:
        return {"status": "NO_BARS", "sync": sync_summary}

    cursor_ts = 0
    if cursor_path.is_file():
        try:
            cursor_ts = int(json.loads(cursor_path.read_text(encoding="utf-8")).get("last_catchup_ts") or 0)
        except Exception:
            cursor_ts = 0

    if since_ts is not None:
        start_ts = int(since_ts)
    elif cursor_ts > 0:
        start_ts = cursor_ts
    else:
        with mem.connect() as conn:
            ep_ts_rows = [
                int(r["ts_utc"])
                for r in conn.execute(
                    "SELECT ts_utc FROM episodes WHERE reasoning_source != 'historical_walkforward' ORDER BY ts_utc DESC LIMIT 200"
                ).fetchall()
            ]
        # Detect the pre-gap boundary if an immediate morning episode fired right upon Wi-Fi reconnect
        gap_start = 0
        for i in range(len(ep_ts_rows) - 1):
            if (ep_ts_rows[i] - ep_ts_rows[i + 1]) >= 2700:
                gap_start = ep_ts_rows[i + 1]
                break
        start_ts = gap_start or (ep_ts_rows[0] if ep_ts_rows else (latest_closed_ts - 16 * 3600))

    # Ensure extra FX conversion quotes are cached for GBP/JPY crosses
    for qsym in ("GBPUSD", "USDJPY"):
        if qsym not in bars15_map:
            bars15_map[qsym] = store.load_bars(qsym, "15m")
            bars1h_map[qsym] = store.load_bars(qsym, "1h")

    with broker.connect() as conn:
        pre_open_ids = {
            str(r["episode_id"]): dict(r)
            for r in conn.execute("SELECT * FROM paper_positions WHERE status = 'OPEN'").fetchall()
        }
        pre_pend_ids = {
            str(r["episode_id"]): dict(r)
            for r in conn.execute("SELECT * FROM paper_positions WHERE status = 'PENDING'").fetchall()
        }

    # First bring any pre-cutoff progress cleanly up to start_ts - 900
    if start_ts > 900:
        for sym in list({p["symbol"] for p in [*pre_open_ids.values(), *pre_pend_ids.values()]}):
            if sym in bars15_map:
                broker.check_closures_and_waits(store, sym, max_ts_utc=start_ts - 900, bars_15m_override=bars15_map[sym])

    acct_before = broker.get_account_state(start_ts)
    timeline = sorted(
        {
            b.ts_utc
            for sym in symbols
            for b in bars15_map[sym]
            if start_ts < (b.ts_utc + 900) <= latest_closed_ts
        }
    )

    existing_closed: list[dict[str, Any]] = []
    missed_trades: list[dict[str, Any]] = []
    replay_by_ep: dict[str, dict[str, Any]] = {}

    if timeline:
        mtf15_map = {sym: CausalMTFBuilder(sym, bars15_map[sym], (), bars1h_map[sym], bars1d_map[sym]) for sym in symbols}
        mtf1h_map = {sym: CausalMTFBuilder(sym, bars1h_map[sym], (), bars1h_map[sym], bars1d_map[sym]) for sym in symbols}
        shared_1h: dict[str, list[Bar]] = {}
        mcache_map = {sym: CausalMacroCache(store, sym, shared_bars_1h=shared_1h) for sym in symbols}
        bar_lookup = {sym: {b.ts_utc: b for b in bars15_map[sym]} for sym in symbols}
        guard = AdaptivePeriodGuard(cfg.profit_lock, cfg.loss_breathing)
        rf = RiskEnforcer(cfg)

        for ts_utc in timeline:
            as_of = ts_utc + 900
            now_dt = datetime.fromtimestamp(as_of, tz=timezone.utc)

            # 1. Step existing OPEN & PENDING positions strictly up to ts_utc
            with broker.connect() as conn:
                active_syms = sorted(
                    {
                        str(r["symbol"])
                        for r in conn.execute("SELECT symbol FROM paper_positions WHERE status IN ('OPEN', 'PENDING')").fetchall()
                    }
                )
            for asym in active_syms:
                ev = broker.check_closures_and_waits(store, asym, max_ts_utc=ts_utc, bars_15m_override=bars15_map.get(asym))
                for fp in ev.get("filled_pending", []):
                    eid = str(fp["episode_id"])
                    if eid in replay_by_ep:
                        replay_by_ep[eid]["status_now"] = "OPEN"
                        replay_by_ep[eid]["entry_price"] = fp["entry_fill"]
                for ct in ev.get("closed_trades", []):
                    eid = str(ct["episode_id"])
                    _finalize_closed_event(store, mem, broker, pstore, guard, cfg, asym, ct, now_dt)
                    if eid in replay_by_ep:
                        replay_by_ep[eid]["status_now"] = "CLOSED"
                        replay_by_ep[eid]["exit_reason"] = ct["exit_reason"]
                        replay_by_ep[eid]["exit_fill"] = ct["exit_fill"]
                        replay_by_ep[eid]["net_pnl_usd"] = ct["net_pnl_usd"]
                        replay_by_ep[eid]["r_multiple"] = ct["r_multiple"]
                    else:
                        pre_dir = pre_open_ids.get(eid, {}).get("direction") or pre_pend_ids.get(eid, {}).get("direction") or ct.get("direction")
                        existing_closed.append({"symbol": asym, "direction": pre_dir, **ct})

            # 2. Check PeriodGuard before scanning new setups at `as_of`
            acct_now = broker.get_account_state(as_of)
            pstate = pstore.load_or_rollover(float(acct_now["current_equity_usd"]), now_utc=now_dt)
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
            if not gdec.can_open_new_trade:
                continue

            with broker.connect() as conn:
                open_rows = [
                    (str(r["symbol"]), str(r["direction"]))
                    for r in conn.execute("SELECT symbol, direction FROM paper_positions WHERE status = 'OPEN'").fetchall()
                ]
                active_set = {r[0] for r in open_rows} | {
                    str(r["symbol"])
                    for r in conn.execute("SELECT symbol FROM paper_positions WHERE status = 'PENDING'").fetchall()
                } | {
                    str(r["symbol"])
                    for r in conn.execute(
                        "SELECT symbol FROM paper_positions WHERE status IN ('OPEN', 'CLOSED') AND entry_ts <= ? AND (exit_ts IS NULL OR exit_ts >= ?)",
                        (as_of, as_of),
                    ).fetchall()
                }
            if len(open_rows) >= cfg.risk.max_open_positions:
                continue

            # 3. Scan and rank simultaneous candidates at `as_of`
            cands: list[dict[str, Any]] = []
            for sym in symbols:
                if sym in active_set or ts_utc not in bar_lookup[sym]:
                    continue
                prop, cal_st = evaluate_portfolio_signal(
                    mtf15_map[sym], mtf1h_map[sym], store, sym, as_of, cfg, macro_cache=mcache_map[sym]
                )
                if prop.action not in ("LONG", "SHORT"):
                    continue
                if gdec.min_confidence_override is not None and prop.confidence < gdec.min_confidence_override:
                    continue
                spec = get_instrument_spec(sym)
                spread_ref = spec.base_half_spread * 2.0
                if "TF_1H" in prop.rules_applied:
                    h_bars = [hb for hb in bars1h_map[sym] if hb.ts_utc + 3600 <= as_of][-25:]
                    atr_ref = compute_atr(h_bars, 14) or (25.0 * spec.pip_size)
                else:
                    m_bars = [mb for mb in bars15_map[sym] if mb.ts_utc + 900 <= as_of][-25:]
                    atr_ref = compute_atr(m_bars, 14) or (20.0 * spec.pip_size)
                score = score_trade_candidate(prop, atr=atr_ref, spread=spread_ref, cal_status=cal_st)
                cands.append({"score": score, "symbol": sym, "prop": prop, "cal_st": cal_st, "atr": atr_ref, "spread": spread_ref})

            cands.sort(key=lambda c: (float(c["score"]), float(c["prop"].confidence)), reverse=True)
            for cand in cands:
                if len(open_rows) >= cfg.risk.max_open_positions:
                    break
                sym = str(cand["symbol"])
                prop: TradeProposal = cand["prop"]
                ep_id = hashlib.sha256(f"catchup:{sym}:{as_of}:{prop.action}".encode()).hexdigest()[:20]
                with mem.connect() as conn:
                    exists = conn.execute("SELECT 1 FROM episodes WHERE episode_id = ? LIMIT 1", (ep_id,)).fetchone()
                if exists:
                    continue

                sd = abs(prop.entry_price - prop.stop_loss)
                rr = (abs(prop.take_profit - prop.entry_price) / sd) if sd > 1e-9 else 0.0
                if cfg.loss_breathing.enable_anti_triple_swap:
                    blk_sw, _ = is_triple_swap_blocked(sym, prop.action, now_dt, rr)
                    if blk_sw:
                        continue

                corr_mult = 1.0
                if open_rows:
                    if cfg.strategy.use_pearson_correlation:
                        def _h1_r(sym_r: str) -> list[float]:
                            hb = [x.close for x in bars1h_map[sym_r] if x.ts_utc + 3600 <= as_of][-485:]
                            return [(hb[i] - hb[i - 1]) / hb[i - 1] for i in range(1, len(hb)) if hb[i - 1] > 0]
                        ccy_ok, corr_mult, _ = check_dynamic_pair_correlation(
                            sym, prop.action, _h1_r(sym), [(osym, oside, _h1_r(osym)) for osym, oside in open_rows]
                        )
                    else:
                        ccy_ok, _ = guard.check_currency_exposure(sym, prop.action, open_rows)
                    if not ccy_ok:
                        continue

                acct_cur = broker.get_account_state(as_of)
                tier_usd = (
                    (pstate.ratchet_tier_usd if pstate.ratchet_tier_usd > 0 else float(acct_cur["current_equity_usd"]))
                    if cfg.strategy.use_ratchet_compounding
                    else None
                )
                q_usd = _cross_usd_rate(sym, bars15_map, bars1h_map, ts_utc)
                verdict = rf.validate(
                    proposal=prop,
                    equity_usd=float(acct_cur["current_equity_usd"]),
                    peak_equity_usd=float(acct_cur["peak_equity_usd"]),
                    daily_pnl_usd=float(acct_cur["daily_pnl_usd"]),
                    atr_15m=float(cand["atr"]),
                    current_spread_usd=float(cand["spread"]),
                    calendar_status=str(cand["cal_st"]),
                    open_positions=len(open_rows),
                    symbol=sym,
                    quote_usd_rate=q_usd,
                    risk_multiplier=gdec.risk_multiplier * corr_mult,
                    equity_tier_usd=tier_usd,
                )
                if not verdict.approved:
                    continue

                is_limit = any("LIMIT" in r for r in prop.rules_applied)
                rec = {
                    "episode_id": ep_id,
                    "ts_utc": as_of,
                    "time_utc": now_dt.strftime("%m-%d %H:%MZ"),
                    "symbol": sym,
                    "direction": prop.action,
                    "mode": "LIMIT" if is_limit else "MARKET",
                    "entry_price": round(prop.entry_price, price_decimals(sym)),
                    "stop_loss": round(prop.stop_loss, price_decimals(sym)),
                    "take_profit": round(prop.take_profit, price_decimals(sym)),
                    "size_oz": verdict.size_oz,
                    "confidence": prop.confidence,
                    "thesis": prop.thesis_summary,
                    "status_now": "SIMULATED_DRY_RUN" if not activate else ("PENDING" if is_limit else "OPEN"),
                }
                missed_trades.append(rec)
                replay_by_ep[ep_id] = rec

                if activate:
                    prop_replay = TradeProposal(
                        action=prop.action,
                        entry_price=prop.entry_price,
                        stop_loss=prop.stop_loss,
                        take_profit=prop.take_profit,
                        confidence=prop.confidence,
                        thesis_summary=f"[REPLAY] {prop.thesis_summary}",
                        invalidation_condition=prop.invalidation_condition,
                        regime_signature=prop.regime_signature,
                        rules_applied=list(prop.rules_applied),
                        reasoning_source="offline_catchup_replay",
                    )
                    snap_sym = mtf15_map[sym].snapshot(as_of, lookback=120)
                    ctx_ep = {
                        "structure": analyze_structure_mtf(snap_sym, cfg),
                        "macro": analyze_macro_regime(store, sym, as_of, cache=mcache_map[sym]),
                        "news_calendar": analyze_news_and_calendar(store, as_of, cfg, cache=mcache_map[sym], symbol=sym),
                    }
                    mem.record_episode(ep_id, as_of, sym, ctx_ep, prop_replay, verdict)
                    if is_limit:
                        ttl_s = (4 * 3600) if ("TF_1H" in prop.rules_applied) else 3600
                        broker.place_pending_order(
                            episode_id=ep_id,
                            symbol=sym,
                            direction=prop.action,
                            created_ts=as_of,
                            limit_price=prop.entry_price,
                            stop_loss=prop.stop_loss,
                            take_profit=prop.take_profit,
                            size_oz=verdict.size_oz,
                            atr_at_entry=float(cand["atr"]),
                            ttl_sec=ttl_s,
                        )
                    else:
                        b_fill = bar_lookup[sym][ts_utc]
                        res_op = broker.open_position(
                            episode_id=ep_id,
                            symbol=sym,
                            direction=prop.action,
                            entry_ts=as_of,
                            mid_price=b_fill.close,
                            stop_loss=prop.stop_loss,
                            take_profit=prop.take_profit,
                            size_oz=verdict.size_oz,
                            atr_at_entry=float(cand["atr"]),
                            spread_usd=float(cand["spread"]),
                        )
                        rec["entry_price"] = res_op["entry_fill"]
                        open_rows.append((sym, prop.action))
                        pstore.record_trade_open(float(acct_cur["current_equity_usd"]), now_utc=now_dt)

    # Final status snapshot after catchup replay
    with broker.connect() as conn:
        open_now = [dict(r) for r in conn.execute("SELECT * FROM paper_positions WHERE status = 'OPEN' ORDER BY entry_ts ASC").fetchall()]
        pend_now = [dict(r) for r in conn.execute("SELECT * FROM paper_positions WHERE status = 'PENDING' ORDER BY entry_ts ASC").fetchall()]
    open_now_ids = {str(r["episode_id"]): r for r in open_now}
    still_open_existing = [open_now_ids[eid] for eid in pre_open_ids if eid in open_now_ids]
    acct_after = broker.get_account_state(latest_closed_ts)

    # Collect calendar surprises & headlines that appeared during [start_ts, latest_closed_ts]
    cal_ev = store.load_calendar_window(start_ts, latest_closed_ts, countries=("USD", "EUR", "GBP", "JPY", "CAD", "All"))
    macro_surprises = []
    for ev in cal_ev:
        if ev.get("impact") in ("High", "Medium"):
            s = evaluate_calendar_surprise(ev)
            if s is not None:
                macro_surprises.append(s)
    news_win = store.load_recent_news(latest_closed_ts, lookback_sec=max(3600, latest_closed_ts - start_ts), limit=12)
    top_headlines = [{"ts_utc": n["ts_utc"], "source": n["source"], "title": n["title"]} for n in news_win]

    report = {
        "status": "CAUGHT_UP" if timeline else "UP_TO_DATE",
        "activate": activate,
        "window": {
            "start_ts": start_ts,
            "end_ts": latest_closed_ts,
            "start_iso": datetime.fromtimestamp(start_ts, tz=timezone.utc).strftime("%m-%d %H:%MZ"),
            "end_iso": datetime.fromtimestamp(latest_closed_ts, tz=timezone.utc).strftime("%m-%d %H:%MZ"),
            "hours": round(max(0, latest_closed_ts - start_ts) / 3600.0, 2),
            "bars_replayed": len(timeline),
        },
        "sync": sync_summary,
        "account_before": acct_before,
        "account_after": acct_after,
        "existing_trades_closed": existing_closed,
        "existing_trades_still_open": still_open_existing,
        "missed_trades": missed_trades,
        "open_now": open_now,
        "pending_now": pend_now,
        "macro_surprises": macro_surprises,
        "top_headlines": top_headlines,
    }
    report["briefing_text"] = format_catchup_briefing(report)
    if activate:
        cursor_path.write_text(json.dumps({"last_catchup_ts": latest_closed_ts, "updated_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
        briefing_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
