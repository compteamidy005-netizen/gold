"""Physical execution simulator: Bid/Ask spreads, slippage, commissions, 3x Wednesday swaps, MAE/MFE, and Walk-Forward."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Sequence

import numpy as np

from ..config import (
    ExecutionCostModel,
    SystemConfig,
    compute_price_pnl_usd,
    compute_updated_stop_loss,
    compute_weighted_r_multiple,
    detect_hit_partial_tp_stages,
    get_instrument_spec,
    resolve_partial_tp_tiers,
)
from ..data.store import Bar


def should_trigger_time_stop(
    bars_held: int,
    unrealized_r: float,
    max_stagnant_bars: int = 20,
    stagnant_band_r: float = 0.40,
) -> bool:
    """Release margin and USD exposure when a trade stagnates around entry after `max_stagnant_bars`."""
    return max_stagnant_bars > 0 and bars_held >= max_stagnant_bars and abs(unrealized_r) <= stagnant_band_r


@dataclass
class SimulatedTrade:
    trade_id: int
    direction: str          # "LONG" | "SHORT"
    entry_ts: int
    entry_price_mid: float
    entry_fill: float       # Bid/Ask + slippage adjusted
    stop_loss: float
    take_profit: float
    size_oz: float
    atr_at_entry: float
    symbol: str = ""
    initial_stop_loss: float = 0.0
    exit_ts: int = 0
    exit_fill: float = 0.0
    exit_reason: str = ""
    gross_pnl_usd: float = 0.0
    commission_usd: float = 0.0
    swap_usd: float = 0.0
    slippage_usd: float = 0.0
    net_pnl_usd: float = 0.0
    r_multiple: float = 0.0
    mae_usd: float = 0.0    # Worst adverse price move per oz (>= 0)
    mfe_usd: float = 0.0    # Best favorable price move per oz (>= 0)
    mae_atr: float = 0.0
    mfe_atr: float = 0.0
    partial_realized_pnl_usd: float = 0.0
    bars_held: int = 0
    metadata: dict = field(default_factory=dict)


def estimate_spread_half_usd(
    ts_utc: int,
    bar: Bar,
    atr: float,
    costs: ExecutionCostModel,
    is_news_window: bool = False,
) -> float:
    """Estimate realistic half-spread in USD based on session rollover, news, and bar volatility."""
    hour = datetime.fromtimestamp(ts_utc, tz=timezone.utc).hour
    mult = 1.0
    if hour in (21, 22, 23):
        mult = max(mult, costs.rollover_spread_mult)
    if is_news_window:
        mult = max(mult, costs.news_spread_mult)
    bar_range = max(0.0, bar.high - bar.low)
    if atr > 0 and bar_range > 2.0 * atr:
        mult = max(mult, min(3.0, bar_range / atr))
    return costs.base_half_spread_usd * mult


def estimate_slippage_usd(bar: Bar, atr: float, costs: ExecutionCostModel) -> float:
    """Estimate adverse execution slippage in USD."""
    excess = max(0.0, (bar.high - bar.low) - atr) if atr > 0 else 0.0
    return costs.base_slippage_usd + costs.volatility_slippage_k * excess


def compute_overnight_swap(direction: str, size_oz: float, bar_ts: int, costs: ExecutionCostModel) -> float:
    """Apply overnight swap at 22:00 UTC rollover (triple swap on Wednesday)."""
    dt = datetime.fromtimestamp(bar_ts, tz=timezone.utc)
    if dt.hour != 22 or dt.minute != 0:
        return 0.0
    mult = 3.0 if dt.weekday() == costs.triple_swap_weekday else 1.0
    rate = costs.long_overnight_swap_per_oz_day if direction == "LONG" else costs.short_overnight_swap_per_oz_day
    return rate * size_oz * mult


def evaluate_wait_counterfactual(
    bars: Sequence[Bar],
    start_idx: int,
    atr: float,
    horizon_bars: int = 16,
) -> dict:
    """Measure what the market actually did over the next `horizon_bars` after a WAIT decision."""
    if start_idx + 1 >= len(bars) or atr <= 0:
        return {"up_atr": 0.0, "down_atr": 0.0, "net_close_atr": 0.0}
    ref_price = bars[start_idx].close
    window = bars[start_idx + 1 : min(len(bars), start_idx + 1 + horizon_bars)]
    max_hi = max(b.high for b in window)
    min_lo = min(b.low for b in window)
    end_c = window[-1].close
    return {
        "up_atr": round(max(0.0, max_hi - ref_price) / atr, 3),
        "down_atr": round(max(0.0, ref_price - min_lo) / atr, 3),
        "net_close_atr": round((end_c - ref_price) / atr, 3),
    }


def summarize_performance(
    trades: Sequence[SimulatedTrade],
    initial_equity: float = 10_000.0,
    equity_curve: Sequence[float] | None = None,
) -> dict:
    """Compute institutional performance & risk-of-ruin metrics."""
    if not trades:
        return {
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "net_pnl_usd": 0.0,
            "return_pct": 0.0,
            "expectancy_r": 0.0,
            "max_drawdown_pct": 0.0,
            "avg_mae_atr": 0.0,
            "avg_mfe_atr": 0.0,
            "cvar_95_r": 0.0,
            "total_costs_usd": 0.0,
        }

    pnls = np.array([t.net_pnl_usd for t in trades], dtype=float)
    rs = np.array([t.r_multiple for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    gross_win = float(np.sum(wins)) if len(wins) else 0.0
    gross_loss = float(abs(np.sum(losses))) if len(losses) else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 1e-9 else (99.0 if gross_win > 0 else 0.0)

    curve = np.array(equity_curve if equity_curve else (initial_equity + np.cumsum(pnls)), dtype=float)
    peaks = np.maximum.accumulate(np.insert(curve, 0, initial_equity))[1:]
    dds = (peaks - curve) / np.maximum(peaks, 1e-9) * 100.0
    max_dd = float(np.max(dds)) if len(dds) else 0.0

    # Conditional Value at Risk (worst 5% of trades in R)
    sorted_r = np.sort(rs)
    tail_n = max(1, int(np.ceil(0.05 * len(sorted_r))))
    cvar_95 = float(np.mean(sorted_r[:tail_n]))

    total_costs = float(sum(t.commission_usd + abs(min(0.0, t.swap_usd)) + t.slippage_usd for t in trades))

    return {
        "total_trades": len(trades),
        "win_rate_pct": round(float(len(wins) / len(trades) * 100.0), 2),
        "profit_factor": round(pf, 3),
        "net_pnl_usd": round(float(np.sum(pnls)), 2),
        "return_pct": round(float(np.sum(pnls) / initial_equity * 100.0), 2),
        "expectancy_r": round(float(np.mean(rs)), 4),
        "max_drawdown_pct": round(max_dd, 2),
        "avg_mae_atr": round(float(np.mean([t.mae_atr for t in trades])), 3),
        "avg_mfe_atr": round(float(np.mean([t.mfe_atr for t in trades])), 3),
        "cvar_95_r": round(cvar_95, 3),
        "total_costs_usd": round(total_costs, 2),
    }


def monte_carlo_bootstrap(trades: Sequence[SimulatedTrade], initial_equity: float = 10_000.0, n_sims: int = 500, seed: int = 42) -> dict:
    """Bootstrap resample realized trade PnLs to estimate drawdown distribution and probability of loss."""
    if len(trades) < 5:
        return {"simulations": 0, "prob_net_loss_pct": 100.0, "median_max_dd_pct": 0.0, "p95_max_dd_pct": 0.0}
    rng = np.random.default_rng(seed)
    pnls = np.array([t.net_pnl_usd for t in trades], dtype=float)
    n = len(pnls)
    max_dds: list[float] = []
    final_pnls: list[float] = []
    for _ in range(n_sims):
        sample = rng.choice(pnls, size=n, replace=True)
        eq = initial_equity + np.cumsum(sample)
        peaks = np.maximum.accumulate(np.insert(eq, 0, initial_equity))[1:]
        dd = np.max((peaks - eq) / np.maximum(peaks, 1e-9) * 100.0)
        max_dds.append(float(dd))
        final_pnls.append(float(np.sum(sample)))

    arr_pnl = np.array(final_pnls)
    arr_dd = np.array(max_dds)
    return {
        "simulations": n_sims,
        "prob_net_loss_pct": round(float(np.mean(arr_pnl <= 0.0) * 100.0), 2),
        "median_return_usd": round(float(np.median(arr_pnl)), 2),
        "p05_return_usd": round(float(np.percentile(arr_pnl, 5)), 2),
        "median_max_dd_pct": round(float(np.median(arr_dd)), 2),
        "p95_max_dd_pct": round(float(np.percentile(arr_dd, 95)), 2),
    }


class ExecutionSimulator:
    """Bar-by-bar physical trade simulator with Bid/Ask spread, slippage, swaps, and strict causality."""

    def __init__(self, cfg: SystemConfig | None = None, initial_equity: float = 10_000.0) -> None:
        self.cfg = cfg or SystemConfig()
        self.initial_equity = float(initial_equity)

    def run(
        self,
        bars_15m: Sequence[Bar],
        signal_fn: Callable[[int, Bar, float], dict | None],
        atr_series: Sequence[float],
        start_idx: int = 50,
    ) -> tuple[list[SimulatedTrade], list[float]]:
        """
        Simulate chronologically:
        - `signal_fn(idx, closed_bar, equity)` runs at close of `bars_15m[idx]`.
        - Approved signals enter at OPEN of `bars_15m[idx + 1]` (zero look-ahead).
        """
        equity = self.initial_equity
        equity_curve: list[float] = [equity]
        trades: list[SimulatedTrade] = []
        active: SimulatedTrade | None = None
        trade_seq = 0
        pending_order: dict | None = None

        sym = bars_15m[0].symbol if bars_15m else "GC_F"
        spec = get_instrument_spec(sym)
        is_fx = spec.asset_class == "FOREX"
        bar_step = 3600 if (bars_15m and bars_15m[0].timeframe == "1h") else 900
        fx_costs = (
            ExecutionCostModel(
                base_half_spread_usd=spec.base_half_spread,
                base_slippage_usd=spec.base_slippage,
                commission_per_oz_round_trip=spec.commission_per_unit_usd,
                long_overnight_swap_per_oz_day=spec.long_swap_per_unit_day,
                short_overnight_swap_per_oz_day=spec.short_swap_per_unit_day,
            )
            if is_fx
            else self.cfg.costs
        )

        n = len(bars_15m)
        strat = self.cfg.strategy
        pt_tiers = resolve_partial_tp_tiers(strat)
        stages_done = 0
        partial_r_sum = 0.0
        remaining_size = 0.0
        for idx in range(start_idx, n):
            bar = bars_15m[idx]
            atr = atr_series[idx] if idx < len(atr_series) and atr_series[idx] > 0 else (20.0 * spec.pip_size if is_fx else 10.0)
            half_spread = estimate_spread_half_usd(bar.ts_utc, bar, atr, fx_costs)
            slip = estimate_slippage_usd(bar, atr, fx_costs)

            # 1. Fill pending order at current bar (MARKET at OPEN, or LIMIT pullback within TTL)
            if pending_order is not None and active is None:
                direction = pending_order["direction"]
                size_oz = float(pending_order["size_oz"])
                ord_type = str(pending_order.get("order_type", "MARKET")).upper()
                fill_now = False
                if ord_type == "LIMIT":
                    ttl_rem = int(pending_order.get("ttl_bars", 4))
                    lim_px = float(pending_order["limit_price"])
                    if direction == "LONG" and (bar.low + half_spread) <= lim_px:
                        entry_fill = min(lim_px, bar.open + half_spread)
                        fill_now = True
                    elif direction == "SHORT" and (bar.high - half_spread) >= lim_px:
                        entry_fill = max(lim_px, bar.open - half_spread)
                        fill_now = True
                    else:
                        ttl_rem -= 1
                        if ttl_rem <= 0:
                            pending_order = None
                        else:
                            pending_order["ttl_bars"] = ttl_rem
                else:
                    entry_fill = (bar.open + half_spread + slip) if direction == "LONG" else (bar.open - half_spread - slip)
                    fill_now = True

                if fill_now and pending_order is not None:
                    init_sl = float(pending_order["stop_loss"])
                    stop_dist = abs(entry_fill - init_sl)
                    tp_val = float(pending_order["take_profit"])
                    if pending_order.get("reanchor_tp", False) and stop_dist > 0:
                        if pending_order.get("target_rr") is None:
                            raise ValueError("reanchor_tp=True requires explicit 'target_rr' in pending_order")
                        req_rr = float(pending_order["target_rr"])
                        tp_val = (entry_fill + req_rr * stop_dist) if direction == "LONG" else (entry_fill - req_rr * stop_dist)
                    trade_seq += 1
                    active = SimulatedTrade(
                        trade_id=trade_seq,
                        direction=direction,
                        entry_ts=bar.ts_utc,
                        entry_price_mid=bar.open,
                        entry_fill=entry_fill,
                        stop_loss=init_sl,
                        take_profit=tp_val,
                        size_oz=size_oz,
                        atr_at_entry=float(pending_order["atr"]),
                        symbol=str(pending_order.get("symbol") or sym),
                        initial_stop_loss=init_sl,
                        slippage_usd=0.0 if ord_type == "LIMIT" else slip * size_oz,
                        metadata=pending_order.get("metadata", {}),
                    )
                    stages_done = 0
                    partial_r_sum = 0.0
                    remaining_size = size_oz
                    pending_order = None

            # 2. Manage open position against bar Bid/Ask extremes (conservative SL-first on same bar)
            if active is not None:
                active.bars_held += 1
                active_sym = active.symbol or sym
                # Overnight swap check
                active.swap_usd += compute_overnight_swap(active.direction, remaining_size, bar.ts_utc, fx_costs)
                init_risk = abs(active.entry_fill - (active.initial_stop_loss or active.stop_loss))
                be_buffer = max(0.10 * active.atr_at_entry, 2.0 * half_spread)

                if active.direction == "LONG":
                    # Long exits at Bid (mid - half_spread)
                    bid_low = bar.low - half_spread
                    bid_high = bar.high - half_spread
                    active.mae_usd = max(active.mae_usd, max(0.0, active.entry_fill - bid_low))
                    active.mfe_usd = max(active.mfe_usd, max(0.0, bid_high - active.entry_fill))

                    hit_sl = bid_low <= active.stop_loss
                    hit_tp = bid_high >= active.take_profit
                    if hit_sl:
                        exit_fill = min(bar.open - half_spread, active.stop_loss) - slip
                        reason = "STOP_LOSS"
                    elif hit_tp:
                        exit_fill = active.take_profit
                        reason = "TAKE_PROFIT"
                    else:
                        fills, stages_done, remaining_size, active.stop_loss = detect_hit_partial_tp_stages(
                            "LONG", active.entry_fill, init_risk, bid_high, active.size_oz, remaining_size, active.stop_loss, stages_done, pt_tiers
                        )
                        for ptp_px, part_sz, stg_r in fills:
                            part_gross = compute_price_pnl_usd(active_sym, "LONG", active.entry_fill, ptp_px, part_sz)
                            part_comm = fx_costs.commission_per_oz_round_trip * part_sz
                            active.partial_realized_pnl_usd += part_gross - part_comm
                            active.commission_usd += part_comm
                            equity += (part_gross - part_comm)
                            partial_r_sum += (part_sz / active.size_oz) * stg_r if active.size_oz > 0 else 0.0

                        unr_r = ((bar.close - half_spread) - active.entry_fill) / init_risk if init_risk > 0 else 0.0
                        if stages_done == 0 and strat.time_stop_bars > 0 and should_trigger_time_stop(active.bars_held, unr_r, strat.time_stop_bars, strat.time_stop_band_r):
                            exit_fill = bar.close - half_spread
                            reason = "TIME_STOP"
                        else:
                            exit_fill = 0.0
                            reason = ""
                            active.stop_loss = compute_updated_stop_loss(
                                "LONG",
                                active.entry_fill,
                                active.stop_loss,
                                init_risk,
                                bar.close - half_spread,
                                be_buffer,
                                self.cfg.trailing,
                            )
                else:
                    # Short exits at Ask (mid + half_spread)
                    ask_high = bar.high + half_spread
                    ask_low = bar.low + half_spread
                    active.mae_usd = max(active.mae_usd, max(0.0, ask_high - active.entry_fill))
                    active.mfe_usd = max(active.mfe_usd, max(0.0, active.entry_fill - ask_low))

                    hit_sl = ask_high >= active.stop_loss
                    hit_tp = ask_low <= active.take_profit
                    if hit_sl:
                        exit_fill = max(bar.open + half_spread, active.stop_loss) + slip
                        reason = "STOP_LOSS"
                    elif hit_tp:
                        exit_fill = active.take_profit
                        reason = "TAKE_PROFIT"
                    else:
                        fills, stages_done, remaining_size, active.stop_loss = detect_hit_partial_tp_stages(
                            "SHORT", active.entry_fill, init_risk, ask_low, active.size_oz, remaining_size, active.stop_loss, stages_done, pt_tiers
                        )
                        for ptp_px, part_sz, stg_r in fills:
                            part_gross = compute_price_pnl_usd(active_sym, "SHORT", active.entry_fill, ptp_px, part_sz)
                            part_comm = fx_costs.commission_per_oz_round_trip * part_sz
                            active.partial_realized_pnl_usd += part_gross - part_comm
                            active.commission_usd += part_comm
                            equity += (part_gross - part_comm)
                            partial_r_sum += (part_sz / active.size_oz) * stg_r if active.size_oz > 0 else 0.0

                        unr_r = (active.entry_fill - (bar.close + half_spread)) / init_risk if init_risk > 0 else 0.0
                        if stages_done == 0 and strat.time_stop_bars > 0 and should_trigger_time_stop(active.bars_held, unr_r, strat.time_stop_bars, strat.time_stop_band_r):
                            exit_fill = bar.close + half_spread
                            reason = "TIME_STOP"
                        else:
                            exit_fill = 0.0
                            reason = ""
                            active.stop_loss = compute_updated_stop_loss(
                                "SHORT",
                                active.entry_fill,
                                active.stop_loss,
                                init_risk,
                                bar.close + half_spread,
                                be_buffer,
                                self.cfg.trailing,
                            )

                if reason:
                    active.exit_ts = bar.ts_utc + bar_step
                    active.exit_fill = exit_fill
                    active.exit_reason = reason
                    raw_diff = (exit_fill - active.entry_fill) if active.direction == "LONG" else (active.entry_fill - exit_fill)
                    rem_gross = compute_price_pnl_usd(
                        active_sym,
                        active.direction,
                        active.entry_fill,
                        exit_fill,
                        remaining_size,
                    )
                    rem_comm = fx_costs.commission_per_oz_round_trip * remaining_size
                    active.commission_usd += rem_comm
                    if reason == "STOP_LOSS":
                        active.slippage_usd += slip * remaining_size
                    rem_net = rem_gross - rem_comm + active.swap_usd
                    active.gross_pnl_usd = rem_gross
                    active.net_pnl_usd = rem_net + active.partial_realized_pnl_usd
                    active.r_multiple = compute_weighted_r_multiple(
                        partial_r_sum, stages_done, pt_tiers, active.size_oz, remaining_size, raw_diff, init_risk
                    )
                    active.mae_atr = active.mae_usd / active.atr_at_entry if active.atr_at_entry > 0 else 0.0
                    active.mfe_atr = active.mfe_usd / active.atr_at_entry if active.atr_at_entry > 0 else 0.0
                    equity += rem_net
                    trades.append(active)
                    active = None
                    stages_done = 0
                    partial_r_sum = 0.0
                    remaining_size = 0.0

            equity_curve.append(equity)

            # 3. Generate signal at bar close for next bar entry (only if flat and not on final bar)
            if active is None and pending_order is None and idx + 1 < n:
                sig = signal_fn(idx, bar, equity)
                if sig and sig.get("direction") in ("LONG", "SHORT"):
                    pending_order = sig

        return trades, equity_curve
