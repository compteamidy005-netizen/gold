"""Chronological multi-pair Portfolio Simulator driven by unified equity, AdaptivePeriodGuard, Ratchet, and correlation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Sequence

from ..agent.compounding import RatchetCapitalManager, RatchetCompoundingConfig
from ..agent.risk import (
    AdaptivePeriodGuard,
    RiskEnforcer,
    check_dynamic_pair_correlation,
    is_triple_swap_blocked,
    passes_cost_to_stop_filter,
)
from ..agent.schemas import TradeProposal
from ..config import (
    ExecutionCostModel,
    SystemConfig,
    TradingSession,
    compute_price_pnl_usd,
    compute_updated_stop_loss,
    compute_weighted_r_multiple,
    detect_hit_partial_tp_stages,
    get_instrument_spec,
    resolve_partial_tp_tiers,
)
from ..data.store import Bar, MarketStore
from .mtf import CausalMTFBuilder
from .quant_tools import (
    CausalMacroCache,
    analyze_macro_regime,
    analyze_news_and_calendar,
    analyze_structure_mtf,
    classify_session_gmt,
    compute_atr,
)
from .simulator import (
    SimulatedTrade,
    compute_overnight_swap,
    estimate_slippage_usd,
    estimate_spread_half_usd,
    monte_carlo_bootstrap,
    should_trigger_time_stop,
    summarize_performance,
)


@dataclass
class _OpenPos:
    trade: SimulatedTrade
    spec: Any
    costs: ExecutionCostModel
    remaining_size: float
    stages_done: int = 0
    partial_r_sum: float = 0.0


@dataclass
class _PendingOrder:
    symbol: str
    direction: str
    stop_loss: float
    take_profit: float
    target_rr: float
    size_oz: float
    atr: float
    order_type: str = "MARKET"
    limit_price: float = 0.0
    ttl_bars: int = 4
    reanchor_tp: bool = True
    metadata: dict = field(default_factory=dict)


def _lookup_quote_usd_rate(symbol: str, quote_bars: dict[str, dict[int, float]], ts_utc: int) -> float | None:
    clean = symbol.replace("/", "").replace("_", "").upper()
    if clean.endswith("JPY"):
        px = quote_bars.get("USDJPY", {}).get(ts_utc)
        return (1.0 / px) if (px and px > 0) else None
    if clean.endswith("GBP"):
        px = quote_bars.get("GBPUSD", {}).get(ts_utc)
        return px if (px and px > 0) else None
    return None


def _compute_hourly_returns(bars_1h: Sequence[Bar], as_of_ts: int, limit: int = 480) -> list[float]:
    """Compute hourly percentage returns strictly before `as_of_ts` (20-day window)."""
    sub = [b.close for b in bars_1h if b.ts_utc + 3600 <= as_of_ts]
    if len(sub) > limit + 1:
        sub = sub[-(limit + 1) :]
    if len(sub) < 21:
        return []
    return [(sub[i] - sub[i - 1]) / sub[i - 1] for i in range(1, len(sub)) if sub[i - 1] > 0]


class PortfolioSimulator:
    """
    Chronological bar-by-bar multi-pair simulator sharing one unified account,
    one AdaptivePeriodGuard, one optional RatchetCapitalManager, and live USD/Pearson correlation control.
    """

    def __init__(self, cfg: SystemConfig) -> None:
        self.cfg = cfg

    def run(
        self,
        store: MarketStore,
        symbols: Sequence[str],
        policy_fn: Callable[[dict, dict, dict, SystemConfig, str], TradeProposal],
        start_ts: int | None = None,
        end_ts: int | None = None,
        cost_mult: float = 1.0,
        ratchet_cfg: RatchetCompoundingConfig | None = None,
        bars_cache: dict[str, dict[str, list[Bar]]] | None = None,
        mtf_cache: dict[str, CausalMTFBuilder] | None = None,
        macro_caches: dict[str, CausalMacroCache] | None = None,
        precomputed_signals: dict[tuple[str, int], tuple[TradeProposal, str]] | None = None,
    ) -> dict[str, Any]:
        init_eq = float(self.cfg.initial_equity_usd)
        equity = init_eq
        peak_eq = init_eq

        bars_15m_map: dict[str, dict[int, Bar]] = {}
        bars_1h_map: dict[str, list[Bar]] = {}
        atr_15m_map: dict[str, dict[int, float]] = {}
        atr_1h_map: dict[str, dict[int, float]] = {}
        mtf_map: dict[str, CausalMTFBuilder] = {}
        mtf_1h_map: dict[str, CausalMTFBuilder] = {}
        mcache_map: dict[str, CausalMacroCache] = {}
        quote_close_map: dict[str, dict[int, float]] = {}
        shared_macro_1h: dict[str, list[Bar]] = {}

        intraday_start = (start_ts - 14 * 86400) if start_ts is not None else None
        h1_start = (start_ts - 45 * 86400) if start_ts is not None else None
        d1_start = (start_ts - 120 * 86400) if start_ts is not None else None

        for extra_q in ("USDJPY", "GBPUSD"):
            q_bars = (bars_cache.get(extra_q, {}).get("15m") if bars_cache and extra_q in bars_cache else None) or store.load_bars(extra_q, "15m", start_ts=intraday_start, end_ts=end_ts)
            quote_close_map[extra_q] = {b.ts_utc: b.close for b in q_bars}

        all_ts_set: set[int] = set()
        for sym in symbols:
            if bars_cache and sym in bars_cache:
                b15 = bars_cache[sym]["15m"]
                b5 = bars_cache[sym]["5m"]
                b1h = bars_cache[sym]["1h"]
                b1d = bars_cache[sym]["1d"]
            else:
                b15 = store.load_bars(sym, "15m", start_ts=intraday_start, end_ts=end_ts)
                b5 = () if precomputed_signals is not None else store.load_bars(sym, "5m", start_ts=intraday_start, end_ts=end_ts)
                b1h = store.load_bars(sym, "1h", start_ts=h1_start, end_ts=end_ts)
                b1d = () if precomputed_signals is not None else store.load_bars(sym, "1d", start_ts=d1_start, end_ts=end_ts)

            bars_15m_map[sym] = {b.ts_utc: b for b in b15}
            bars_1h_map[sym] = b1h
            if precomputed_signals is None:
                mtf_map[sym] = (mtf_cache[sym] if mtf_cache and sym in mtf_cache else CausalMTFBuilder(sym, b15, b5, b1h, b1d))
                mtf_1h_map[sym] = CausalMTFBuilder(sym, b1h, [], b1h, b1d)
                mcache_map[sym] = (macro_caches[sym] if macro_caches and sym in macro_caches else CausalMacroCache(store, sym, shared_bars_1h=shared_macro_1h))
            # Compute causal rolling Wilder ATR(14) in O(N)
            atrs: dict[int, float] = {}
            spec = get_instrument_spec(sym)
            default_atr = 20.0 * spec.pip_size
            alpha_atr = 1.0 / 14.0
            trs_buf: list[float] = []
            atr_val = 0.0
            for i, b in enumerate(b15):
                if i == 0:
                    tr_val = b.high - b.low
                    atr_val = tr_val
                else:
                    prev_c = b15[i - 1].close
                    tr_val = max(b.high - b.low, abs(b.high - prev_c), abs(b.low - prev_c))
                    trs_buf.append(tr_val)
                    if len(trs_buf) < 14:
                        atr_val = sum(trs_buf) / len(trs_buf)
                    elif len(trs_buf) == 14:
                        atr_val = sum(trs_buf) / 14.0
                    else:
                        atr_val = (1.0 - alpha_atr) * atr_val + alpha_atr * tr_val
                if start_ts is not None and b.ts_utc < start_ts:
                    continue
                if end_ts is not None and b.ts_utc > end_ts:
                    break
                atrs[b.ts_utc] = atr_val if atr_val > 0 else default_atr
                if (start_ts is None or b.ts_utc >= start_ts) and (end_ts is None or b.ts_utc <= end_ts):
                    all_ts_set.add(b.ts_utc)
            atr_15m_map[sym] = atrs

            # Compute causal 1H Wilder ATR(14) indexed by hour close ts_utc (b.ts_utc + 3600)
            atrs_h: dict[int, float] = {}
            trs_h: list[float] = []
            atr_hv = 0.0
            for ih, bh in enumerate(b1h):
                if ih == 0:
                    atr_hv = bh.high - bh.low
                else:
                    pc_h = b1h[ih - 1].close
                    tr_h = max(bh.high - bh.low, abs(bh.high - pc_h), abs(bh.low - pc_h))
                    trs_h.append(tr_h)
                    if len(trs_h) < 14:
                        atr_hv = sum(trs_h) / len(trs_h)
                    elif len(trs_h) == 14:
                        atr_hv = sum(trs_h) / 14.0
                    else:
                        atr_hv = (1.0 - alpha_atr) * atr_hv + alpha_atr * tr_h
                atrs_h[bh.ts_utc + 3600] = atr_hv if atr_hv > 0 else (default_atr * 2.0)
            atr_1h_map[sym] = atrs_h

        timeline = sorted(all_ts_set)
        if not timeline:
            return {"error": "No bars in portfolio timeline"}

        guard = AdaptivePeriodGuard(self.cfg.profit_lock, self.cfg.loss_breathing)
        ratchet = (
            RatchetCapitalManager(ratchet_cfg or RatchetCompoundingConfig(initial_tier_usd=init_eq))
            if self.cfg.strategy.use_ratchet_compounding
            else None
        )
        rf = RiskEnforcer(self.cfg)

        open_pos: dict[str, _OpenPos] = {}
        pending_orders: dict[str, _PendingOrder] = {}
        trades: list[SimulatedTrade] = []
        equity_curve: list[float] = [init_eq]
        yearly_pnls: dict[int, list[SimulatedTrade]] = {}

        cur_day: Any = None
        cur_week: Any = None
        eq_day = init_eq
        eq_week = init_eq
        day_realized = 0.0
        week_realized = 0.0
        weekly_pnls: dict[tuple[int, int], float] = {}
        trades_today = 0
        consec_losses_today = 0
        trade_seq = 0
        strat = self.cfg.strategy
        pt_tiers = resolve_partial_tp_tiers(strat)

        def _finalize_trade(pos: _OpenPos, exit_ts: int, exit_fill: float, reason: str, rem_net: float) -> None:
            nonlocal equity, peak_eq, day_realized, week_realized, consec_losses_today
            tr = pos.trade
            tr.exit_ts = exit_ts
            tr.exit_fill = exit_fill
            tr.exit_reason = reason
            init_risk = abs(tr.entry_fill - (tr.initial_stop_loss or tr.stop_loss))
            raw_diff = (exit_fill - tr.entry_fill) if tr.direction == "LONG" else (tr.entry_fill - exit_fill)
            tr.r_multiple = compute_weighted_r_multiple(
                pos.partial_r_sum, pos.stages_done, pt_tiers, tr.size_oz, pos.remaining_size, raw_diff, init_risk
            )
            tr.net_pnl_usd = rem_net + tr.partial_realized_pnl_usd
            tr.mae_atr = (tr.mae_usd / tr.atr_at_entry) if tr.atr_at_entry > 0 else 0.0
            tr.mfe_atr = (tr.mfe_usd / tr.atr_at_entry) if tr.atr_at_entry > 0 else 0.0
            equity += rem_net
            peak_eq = max(peak_eq, equity)
            day_realized += rem_net
            week_realized += rem_net
            dt_ex = datetime.fromtimestamp(exit_ts, tz=timezone.utc)
            wk_k = (dt_ex.isocalendar().year, dt_ex.isocalendar().week)
            weekly_pnls[wk_k] = weekly_pnls.get(wk_k, 0.0) + tr.net_pnl_usd
            yearly_pnls.setdefault(dt_ex.year, []).append(tr)
            if tr.net_pnl_usd < 0:
                consec_losses_today += 1
            elif tr.net_pnl_usd > 0:
                consec_losses_today = 0
            guard.on_trade_closed(tr.net_pnl_usd, consec_losses_today, dt_ex)
            if ratchet is not None:
                ratchet.update_on_trade_close(equity, tr.net_pnl_usd)
            trades.append(tr)

        for idx_t, ts_utc in enumerate(timeline):
            now_dt = datetime.fromtimestamp(ts_utc, tz=timezone.utc)
            d_key = now_dt.date()
            w_key = (now_dt.isocalendar().year, now_dt.isocalendar().week)
            if w_key != cur_week:
                cur_week = w_key
                eq_week = equity
                week_realized = 0.0
                weekly_pnls.setdefault(w_key, 0.0)
                guard.reset_week()
            if d_key != cur_day:
                cur_day = d_key
                eq_day = equity
                day_realized = 0.0
                trades_today = 0
                consec_losses_today = 0
                guard.reset_day()

            # 1. Fill pending orders at open/limit
            for sym in list(pending_orders.keys()):
                if sym in open_pos:
                    del pending_orders[sym]
                    continue
                bar = bars_15m_map[sym].get(ts_utc)
                if bar is None:
                    continue
                po = pending_orders[sym]
                spec = get_instrument_spec(sym)
                costs = ExecutionCostModel(
                    base_half_spread_usd=spec.base_half_spread * cost_mult,
                    base_slippage_usd=spec.base_slippage * cost_mult,
                    commission_per_oz_round_trip=spec.commission_per_unit_usd * cost_mult,
                    long_overnight_swap_per_oz_day=spec.long_swap_per_unit_day,
                    short_overnight_swap_per_oz_day=spec.short_swap_per_unit_day,
                )
                half_sp = estimate_spread_half_usd(ts_utc, bar, po.atr, costs)
                slip = estimate_slippage_usd(bar, po.atr, costs)
                fill_px: float | None = None
                slip_paid = 0.0
                if po.order_type == "LIMIT":
                    if po.direction == "LONG" and (bar.low + half_sp) <= po.limit_price:
                        fill_px = min(po.limit_price, bar.open + half_sp)
                    elif po.direction == "SHORT" and (bar.high - half_sp) >= po.limit_price:
                        fill_px = max(po.limit_price, bar.open - half_sp)
                    else:
                        po.ttl_bars -= 1
                        if po.ttl_bars <= 0:
                            del pending_orders[sym]
                        continue
                else:
                    fill_px = (bar.open + half_sp + slip) if po.direction == "LONG" else (bar.open - half_sp - slip)
                    slip_paid = slip * po.size_oz

                if len(open_pos) >= self.cfg.risk.max_open_positions:
                    del pending_orders[sym]
                    continue

                init_sl = po.stop_loss
                sd = abs(fill_px - init_sl)
                if sd <= 0 or (po.direction == "LONG" and init_sl >= fill_px) or (po.direction == "SHORT" and init_sl <= fill_px):
                    del pending_orders[sym]
                    continue
                tp_val = (fill_px + po.target_rr * sd) if po.direction == "LONG" else (fill_px - po.target_rr * sd)
                slip_usd = abs(compute_price_pnl_usd(sym, po.direction, bar.open, bar.open + slip, po.size_oz, quote_usd_rate=_lookup_quote_usd_rate(sym, quote_close_map, ts_utc))) if slip_paid > 0 else 0.0
                trade_seq += 1
                tr = SimulatedTrade(
                    trade_id=trade_seq,
                    direction=po.direction,
                    entry_ts=ts_utc,
                    entry_price_mid=bar.open,
                    entry_fill=fill_px,
                    stop_loss=init_sl,
                    take_profit=tp_val,
                    size_oz=po.size_oz,
                    atr_at_entry=po.atr,
                    symbol=sym,
                    initial_stop_loss=init_sl,
                    slippage_usd=slip_usd,
                    metadata=po.metadata,
                )
                open_pos[sym] = _OpenPos(trade=tr, spec=spec, costs=costs, remaining_size=po.size_oz)
                trades_today += 1
                del pending_orders[sym]

            # 2. Manage active positions & compute unrealized PnL
            total_unr = 0.0
            for sym in list(open_pos.keys()):
                bar = bars_15m_map[sym].get(ts_utc)
                if bar is None:
                    continue
                pos = open_pos[sym]
                tr = pos.trade
                tr.bars_held += 1
                costs = pos.costs
                half_sp = estimate_spread_half_usd(ts_utc, bar, tr.atr_at_entry, costs)
                slip = estimate_slippage_usd(bar, tr.atr_at_entry, costs)
                tr.swap_usd += compute_overnight_swap(tr.direction, pos.remaining_size, ts_utc, costs)
                init_risk = abs(tr.entry_fill - (tr.initial_stop_loss or tr.stop_loss))
                be_buf = max(0.10 * tr.atr_at_entry, 2.0 * half_sp)
                q_rate = _lookup_quote_usd_rate(sym, quote_close_map, ts_utc)

                if tr.direction == "LONG":
                    bid_lo = bar.low - half_sp
                    bid_hi = bar.high - half_sp
                    tr.mae_usd = max(tr.mae_usd, max(0.0, tr.entry_fill - bid_lo))
                    tr.mfe_usd = max(tr.mfe_usd, max(0.0, bid_hi - tr.entry_fill))
                    if bid_lo <= tr.stop_loss:
                        ex_px, reason = min(bar.open - half_sp, tr.stop_loss) - slip, "STOP_LOSS"
                    elif bid_hi >= tr.take_profit:
                        ex_px, reason = tr.take_profit, "TAKE_PROFIT"
                    else:
                        fills, pos.stages_done, pos.remaining_size, tr.stop_loss = detect_hit_partial_tp_stages(
                            "LONG", tr.entry_fill, init_risk, bid_hi, tr.size_oz, pos.remaining_size, tr.stop_loss, pos.stages_done, pt_tiers
                        )
                        for ptp, psz, stg_r in fills:
                            pgross = compute_price_pnl_usd(sym, "LONG", tr.entry_fill, ptp, psz, quote_usd_rate=q_rate)
                            pcomm = costs.commission_per_oz_round_trip * psz
                            pnet = pgross - pcomm
                            tr.partial_realized_pnl_usd += pnet
                            tr.commission_usd += pcomm
                            equity += pnet
                            peak_eq = max(peak_eq, equity)
                            day_realized += pnet
                            week_realized += pnet
                            pos.partial_r_sum += (psz / tr.size_oz) * stg_r if tr.size_oz > 0 else 0.0

                        unr_r = ((bar.close - half_sp) - tr.entry_fill) / init_risk if init_risk > 0 else 0.0
                        if pos.stages_done == 0 and strat.time_stop_bars > 0 and should_trigger_time_stop(tr.bars_held, unr_r, strat.time_stop_bars, strat.time_stop_band_r):
                            ex_px, reason = bar.close - half_sp, "TIME_STOP"
                        else:
                            ex_px, reason = 0.0, ""
                            tr.stop_loss = compute_updated_stop_loss(
                                "LONG", tr.entry_fill, tr.stop_loss, init_risk, bar.close - half_sp, be_buf, self.cfg.trailing
                            )
                else:
                    ask_hi = bar.high + half_sp
                    ask_lo = bar.low + half_sp
                    tr.mae_usd = max(tr.mae_usd, max(0.0, ask_hi - tr.entry_fill))
                    tr.mfe_usd = max(tr.mfe_usd, max(0.0, tr.entry_fill - ask_lo))
                    if ask_hi >= tr.stop_loss:
                        ex_px, reason = max(bar.open + half_sp, tr.stop_loss) + slip, "STOP_LOSS"
                    elif ask_lo <= tr.take_profit:
                        ex_px, reason = tr.take_profit, "TAKE_PROFIT"
                    else:
                        fills, pos.stages_done, pos.remaining_size, tr.stop_loss = detect_hit_partial_tp_stages(
                            "SHORT", tr.entry_fill, init_risk, ask_lo, tr.size_oz, pos.remaining_size, tr.stop_loss, pos.stages_done, pt_tiers
                        )
                        for ptp, psz, stg_r in fills:
                            pgross = compute_price_pnl_usd(sym, "SHORT", tr.entry_fill, ptp, psz, quote_usd_rate=q_rate)
                            pcomm = costs.commission_per_oz_round_trip * psz
                            pnet = pgross - pcomm
                            tr.partial_realized_pnl_usd += pnet
                            tr.commission_usd += pcomm
                            equity += pnet
                            peak_eq = max(peak_eq, equity)
                            day_realized += pnet
                            week_realized += pnet
                            pos.partial_r_sum += (psz / tr.size_oz) * stg_r if tr.size_oz > 0 else 0.0

                        unr_r = (tr.entry_fill - (bar.close + half_sp)) / init_risk if init_risk > 0 else 0.0
                        if pos.stages_done == 0 and strat.time_stop_bars > 0 and should_trigger_time_stop(tr.bars_held, unr_r, strat.time_stop_bars, strat.time_stop_band_r):
                            ex_px, reason = bar.close + half_sp, "TIME_STOP"
                        else:
                            ex_px, reason = 0.0, ""
                            tr.stop_loss = compute_updated_stop_loss(
                                "SHORT", tr.entry_fill, tr.stop_loss, init_risk, bar.close + half_sp, be_buf, self.cfg.trailing
                            )

                if reason:
                    rg = compute_price_pnl_usd(sym, tr.direction, tr.entry_fill, ex_px, pos.remaining_size, quote_usd_rate=q_rate)
                    rc = costs.commission_per_oz_round_trip * pos.remaining_size
                    tr.commission_usd += rc
                    if reason == "STOP_LOSS":
                        tr.slippage_usd += abs(compute_price_pnl_usd(sym, tr.direction, ex_px, ex_px + slip, pos.remaining_size, quote_usd_rate=q_rate))
                    tr.gross_pnl_usd = rg
                    rnet = rg - rc + tr.swap_usd
                    _finalize_trade(pos, ts_utc + 900, ex_px, reason, rnet)
                    del open_pos[sym]
                else:
                    mark = (bar.close - half_sp) if tr.direction == "LONG" else (bar.close + half_sp)
                    total_unr += compute_price_pnl_usd(sym, tr.direction, tr.entry_fill, mark, pos.remaining_size, quote_usd_rate=q_rate)

            equity_curve.append(equity)

            # 3. Period Guard check + new signal generation if slots remain & not last bar
            if idx_t + 1 >= len(timeline):
                continue
            gdec = guard.evaluate(
                now_utc=now_dt,
                equity_start_of_day=eq_day,
                equity_start_of_week=eq_week,
                daily_realized_pnl_usd=day_realized,
                weekly_realized_pnl_usd=week_realized,
                unrealized_pnl_usd=total_unr,
                trades_today=trades_today,
            )
            if gdec.should_flatten_all and open_pos:
                for sym in list(open_pos.keys()):
                    bar = bars_15m_map[sym].get(ts_utc)
                    if bar is None:
                        continue
                    pos = open_pos[sym]
                    tr = pos.trade
                    half_sp = estimate_spread_half_usd(ts_utc, bar, tr.atr_at_entry, pos.costs)
                    ex_px = (bar.close - half_sp) if tr.direction == "LONG" else (bar.close + half_sp)
                    q_rate = _lookup_quote_usd_rate(sym, quote_close_map, ts_utc)
                    rg = compute_price_pnl_usd(sym, tr.direction, tr.entry_fill, ex_px, pos.remaining_size, quote_usd_rate=q_rate)
                    rc = pos.costs.commission_per_oz_round_trip * pos.remaining_size
                    tr.commission_usd += rc
                    tr.gross_pnl_usd = rg
                    rnet = rg - rc + tr.swap_usd
                    _finalize_trade(pos, ts_utc + 900, ex_px, gdec.reason.split()[0], rnet)
                    del open_pos[sym]
                continue

            if not gdec.can_open_new_trade or len(open_pos) + len(pending_orders) >= self.cfg.risk.max_open_positions:
                continue

            as_of_ts = ts_utc + 900
            sess_now = classify_session_gmt(as_of_ts, self.cfg)
            fx_killzones = (
                TradingSession.LONDON_OPEN.value,
                TradingSession.NYLON_KILLZONE.value,
                TradingSession.NY_PM.value,
            )
            fx_mr_sessions = fx_killzones + (TradingSession.LONDON_MID.value,)
            gold_sessions = (
                TradingSession.LONDON_OPEN.value,
                TradingSession.LONDON_MID.value,
                TradingSession.NYLON_KILLZONE.value,
                TradingSession.NY_PM.value,
            )
            from ..agent.orchestrator import evaluate_portfolio_signal, quant_baseline_policy as _qbp, score_trade_candidate
            use_unified_fx = (policy_fn is _qbp)

            candidates: list[dict[str, Any]] = []
            for sym in symbols:
                if sym in open_pos or sym in pending_orders:
                    continue
                if ts_utc not in bars_15m_map[sym]:
                    continue
                spec = get_instrument_spec(sym)
                if spec.asset_class == "FOREX":
                    allowed_sess = (
                        fx_mr_sessions
                        if (use_unified_fx or sym == "USDJPY" or self.cfg.strategy.enable_ranging_mean_reversion)
                        else fx_killzones
                    )
                else:
                    allowed_sess = gold_sessions
                if sess_now not in allowed_sess:
                    continue

                if precomputed_signals is not None:
                    hit = precomputed_signals.get((sym, ts_utc))
                    if hit is None:
                        continue
                    prop, cal_status = hit
                    has_pair_news = False
                elif use_unified_fx:
                    prop, cal_status = evaluate_portfolio_signal(
                        mtf_map[sym], mtf_1h_map[sym], store, sym, as_of_ts, self.cfg, macro_cache=mcache_map[sym]
                    )
                    has_pair_news = False
                else:
                    snap = mtf_map[sym].snapshot(as_of_ts, lookback=120)
                    if len(snap.bars_15m) < 40:
                        continue
                    structure = analyze_structure_mtf(snap, self.cfg)
                    macro = analyze_macro_regime(store, sym, as_of_ts, cache=mcache_map[sym])
                    news_cal = analyze_news_and_calendar(store, as_of_ts, self.cfg, cache=mcache_map[sym], symbol=sym)
                    prop = policy_fn(structure, macro, news_cal, self.cfg, sym)
                    cal_status = str(news_cal["calendar_status"])
                    has_pair_news = bool(news_cal.get("pair_matched_headlines") or news_cal.get("recent_surprises"))
                if prop.action not in ("LONG", "SHORT"):
                    continue
                if gdec.min_confidence_override is not None and prop.confidence < gdec.min_confidence_override:
                    continue

                if "TF_1H" in prop.rules_applied:
                    atr_15 = atr_1h_map[sym].get(as_of_ts) or (atr_15m_map[sym].get(ts_utc, 20.0 * spec.pip_size) * 2.0)
                else:
                    atr_15 = atr_15m_map[sym].get(ts_utc, 20.0 * spec.pip_size)
                sd = abs(prop.entry_price - prop.stop_loss)
                rr = (abs(prop.take_profit - prop.entry_price) / sd) if sd > 1e-9 else 0.0
                if sd <= 0 or atr_15 <= 0:
                    continue

                spread_ref = spec.base_half_spread * 2.0 * cost_mult
                cand_score = score_trade_candidate(
                    prop, atr=atr_15, spread=spread_ref, cal_status=cal_status, has_pair_news=has_pair_news
                )
                candidates.append(
                    {
                        "score": cand_score,
                        "sym": sym,
                        "spec": spec,
                        "prop": prop,
                        "cal_status": cal_status,
                        "atr_15": atr_15,
                        "sd": sd,
                        "rr": rr,
                        "spread_ref": spread_ref,
                    }
                )

            # Rank simultaneous candidate setups across all pairs (highest quality & R:R first)
            candidates.sort(key=lambda c: (float(c["score"]), float(c["prop"].confidence)), reverse=True)
            for cand in candidates:
                if len(open_pos) + len(pending_orders) >= self.cfg.risk.max_open_positions:
                    break
                sym = cand["sym"]
                prop = cand["prop"]
                cal_status = cand["cal_status"]
                atr_15 = float(cand["atr_15"])
                sd = float(cand["sd"])
                rr = float(cand["rr"])
                spread_ref = float(cand["spread_ref"])

                if self.cfg.loss_breathing.enable_anti_triple_swap:
                    blocked_sw, _ = is_triple_swap_blocked(sym, prop.action, now_dt, rr)
                    if blocked_sw:
                        continue

                if self.cfg.loss_breathing.max_cost_to_sl_ratio > 0:
                    cost_ok, _ = passes_cost_to_stop_filter(sym, sd, spread_ref, self.cfg.loss_breathing.max_cost_to_sl_ratio)
                    if not cost_ok:
                        continue

                # Correlation control: Pearson 20-day OR net currency count
                corr_mult = 1.0
                if strat.use_pearson_correlation and open_pos:
                    new_rets = _compute_hourly_returns(bars_1h_map[sym], as_of_ts)
                    open_corr = [
                        (osym, opos.trade.direction, _compute_hourly_returns(bars_1h_map[osym], as_of_ts))
                        for osym, opos in open_pos.items()
                    ]
                    corr_ok, corr_mult, _ = check_dynamic_pair_correlation(sym, prop.action, new_rets, open_corr)
                    if not corr_ok:
                        continue
                elif open_pos:
                    open_pairs = [(osym, opos.trade.direction) for osym, opos in open_pos.items()]
                    ccy_ok, _ = guard.check_currency_exposure(sym, prop.action, open_pairs)
                    if not ccy_ok:
                        continue

                q_rate = _lookup_quote_usd_rate(sym, quote_close_map, ts_utc)
                verdict = rf.validate(
                    proposal=prop,
                    equity_usd=equity,
                    peak_equity_usd=peak_eq,
                    daily_pnl_usd=day_realized,
                    atr_15m=atr_15,
                    current_spread_usd=spread_ref,
                    calendar_status=cal_status,
                    open_positions=len(open_pos),
                    symbol=sym,
                    quote_usd_rate=q_rate,
                    risk_multiplier=gdec.risk_multiplier * corr_mult,
                    equity_tier_usd=(ratchet.current_tier_usd if ratchet is not None else None),
                )
                if not verdict.approved:
                    continue

                ord_type = "MARKET"
                lim_px = 0.0
                if any("LIMIT" in r for r in prop.rules_applied):
                    ord_type = "LIMIT"
                    lim_px = float(prop.entry_price)
                elif strat.use_limit_pullback_entries and any("SWEEP" in r for r in prop.rules_applied):
                    bar_sig = bars_15m_map[sym][ts_utc]
                    rng_sig = abs(bar_sig.close - bar_sig.open)
                    if rng_sig > 0.25 * atr_15:
                        ord_type = "LIMIT"
                        pb = strat.limit_pullback_fraction * rng_sig
                        lim_px = (bar_sig.close - pb) if prop.action == "LONG" else (bar_sig.close + pb)

                pending_orders[sym] = _PendingOrder(
                    symbol=sym,
                    direction=prop.action,
                    stop_loss=prop.stop_loss,
                    take_profit=prop.take_profit,
                    target_rr=round(rr, 4),
                    size_oz=verdict.size_oz,
                    atr=atr_15,
                    order_type=ord_type,
                    limit_price=lim_px,
                    ttl_bars=strat.limit_ttl_bars,
                    metadata={"thesis": prop.thesis_summary, "rules": prop.rules_applied, "rank_score": cand["score"]},
                )

        overall = summarize_performance(trades, init_eq, equity_curve)
        span_sec = max(86400, timeline[-1] - timeline[0])
        trading_days = max(1.0, (span_sec / 86400.0) * (5.0 / 7.0))
        net_usd = float(overall["net_pnl_usd"])
        max_dd = float(overall["max_drawdown_pct"])
        years_span = max(0.05, span_sec / (365.25 * 86400.0))
        ann_ret_pct = float(overall["return_pct"]) / years_span
        overall["final_equity_usd"] = round(equity, 2)
        overall["avg_daily_pnl_usd"] = round(net_usd / trading_days, 3)
        overall["avg_weekly_pnl_usd"] = round((net_usd / trading_days) * 5.0, 2)
        overall["calmar_ratio"] = round(ann_ret_pct / max(1.0, max_dd), 3)
        overall["positive_weeks"] = sum(1 for v in weekly_pnls.values() if v > 0)
        overall["total_weeks"] = len(weekly_pnls)

        by_year_summary: dict[str, dict[str, Any]] = {}
        for yr, ytrades in sorted(yearly_pnls.items()):
            yp = summarize_performance(ytrades, init_eq)
            yp_days = max(1.0, ((ytrades[-1].exit_ts - ytrades[0].entry_ts) / 86400.0) * (5.0 / 7.0)) if len(ytrades) > 1 else 1.0
            yp["avg_daily_pnl_usd"] = round(float(yp["net_pnl_usd"]) / yp_days, 3)
            by_year_summary[str(yr)] = yp

        return {
            "symbols": list(symbols),
            "overall": overall,
            "by_year_pnl_flow": by_year_summary,
            "final_tier_usd": round(ratchet.current_tier_usd, 2) if ratchet is not None else round(init_eq, 2),
            "monte_carlo": monte_carlo_bootstrap(trades, init_eq, n_sims=400),
            "trades_count": len(trades),
        }
