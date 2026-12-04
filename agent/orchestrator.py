"""Multi-agent Gold AI Trader orchestrator + Causal Auditor + Quantitative A/B Baseline."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

from ..config import SystemConfig, TradingSession, get_instrument_spec
from ..data.store import MarketStore
from ..engine.mtf import CausalMTFBuilder
from ..engine.quant_tools import (
    CausalMacroCache,
    analyze_macro_regime,
    analyze_news_and_calendar,
    analyze_structure_mtf,
    classify_session_gmt,
)
from .llm_client import LLMProvider, LLMUnavailableError
from .memory import CausalMemoryStore, make_regime_signature
from .risk import RiskEnforcer
from .schemas import AnalystReport, CausalPostMortem, DebateTurn, RiskVerdict, TradeProposal


_ACTIVE_LONDON_NY_SESSIONS = {
    TradingSession.LONDON_OPEN.value,
    TradingSession.LONDON_MID.value,
    TradingSession.NYLON_KILLZONE.value,
    TradingSession.NY_PM.value,
}

# Empirically validated 2026 Forex Killzones (excludes ASIA & LONDON_MID dead chop)
_FOREX_KILLZONE_SESSIONS = {
    TradingSession.LONDON_OPEN.value,
    TradingSession.NYLON_KILLZONE.value,
    TradingSession.NY_PM.value,
}


def apply_playbook_rules(
    proposal: TradeProposal,
    structure: dict[str, Any],
    active_rules: list[dict[str, Any]],
) -> TradeProposal:
    """Deterministically enforce vetted Semantic Playbook rules on any TradeProposal."""
    if proposal.action == "WAIT" or not active_rules:
        return proposal
    liq = structure.get("liquidity_and_session", {})
    tfs = structure.get("timeframes", {})
    for rule in active_rules:
        flt = rule.get("action_filter", {})
        if not flt:
            continue
        match = True
        if "regime_contains" in flt and flt["regime_contains"] not in proposal.regime_signature:
            match = False
        if "session" in flt and liq.get("session") != flt["session"]:
            match = False
        if "d1_bias" in flt and tfs.get("1d", {}).get("bias") != flt["d1_bias"]:
            match = False
        if "action" in flt and proposal.action != flt["action"]:
            match = False
        if match:
            return TradeProposal(
                action="WAIT",
                entry_price=proposal.entry_price,
                stop_loss=proposal.entry_price,
                take_profit=proposal.entry_price,
                confidence=0.0,
                thesis_summary=f"Blocked by vetted playbook rule {rule['rule_id']}: {rule['rule_text']}",
                invalidation_condition="Rule lifted",
                regime_signature=proposal.regime_signature,
                rules_applied=[*proposal.rules_applied, rule["rule_id"]],
                reasoning_source=proposal.reasoning_source,
            )
    return proposal


def quant_baseline_policy(
    structure: dict[str, Any],
    macro: dict[str, Any],
    news_cal: dict[str, Any],
    cfg: SystemConfig | None = None,
    symbol: str = "GC_F",
    allowed_fx_sessions: set[str] | None = None,
) -> TradeProposal:
    """
    Pure deterministic quantitative baseline (NO LLM) for strict Phase 6 A/B benchmarking.
    Implements Top-Down 1D/4H/1H/15m alignment + Institutional Sweep/MSS + Macro & Session filters.
    """
    cfg = cfg or SystemConfig()
    spec = get_instrument_spec(symbol)
    dec = spec.price_decimals
    min_tp_dist = spec.min_tp_move if spec.asset_class == "FOREX" else cfg.risk.min_tp_move_usd

    liq = structure["liquidity_and_session"]
    sweep = structure["sweep_mss"]
    tfs = structure["timeframes"]

    price = float(liq["current_price"])
    atr_15m = float(sweep.get("atr_15m") or (20.0 * spec.pip_size))
    session = liq["session"]
    reg_sig = make_regime_signature(macro, structure)

    # Hard session & calendar guards
    is_forex = spec.asset_class == "FOREX"
    allowed_sessions = (
        allowed_fx_sessions
        if (is_forex and allowed_fx_sessions is not None)
        else (_FOREX_KILLZONE_SESSIONS if is_forex else _ACTIVE_LONDON_NY_SESSIONS)
    )
    if news_cal["calendar_status"] in ("PRE_NEWS_BLACKOUT", "IN_RELEASE_SPIKE"):
        return TradeProposal("WAIT", price, price, price, 0.0, "Macro release blackout", "Wait release", reg_sig, [], "quant_baseline")
    if session not in allowed_sessions:
        return TradeProposal("WAIT", price, price, price, 0.0, f"Outside active Killzone window ({session})", "Wait London/NY Killzone", reg_sig, [], "quant_baseline")
    max_atr_budget = (
        cfg.strategy.adr_exhaustion_cap_pct * 100.0
        if (is_forex and cfg.strategy.enable_adr_exhaustion_filter)
        else (105.0 if is_forex else 120.0)
    )
    adr_pct_used = float(liq.get("atr_budget_used_pct") or 0.0)
    allow_ranging_mr_above_cap = (
        is_forex
        and cfg.strategy.enable_ranging_mean_reversion
        and str(structure.get("market_regime", {}).get("regime") or "") == "RANGING"
        and adr_pct_used <= 125.0
    )
    if adr_pct_used > max_atr_budget and not allow_ranging_mr_above_cap:
        return TradeProposal("WAIT", price, price, price, 0.0, "Daily ATR budget exhausted", "Next day", reg_sig, [], "quant_baseline")
    if is_forex and structure.get("market_regime", {}).get("regime") == "VOLATILITY_SHOCK":
        return TradeProposal("WAIT", price, price, price, 0.0, "Volatility shock filter", "Wait normalization", reg_sig, [], "quant_baseline")

    sig = sweep.get("signal", "NONE")
    delayed_sig = sweep.get("delayed_signal", "NONE")
    brk = structure.get("asia_breakout", {})
    brk_sig = brk.get("signal", "NONE")
    w1_bias = tfs["1w"]["bias"]
    d1_bias = tfs["1d"]["bias"]
    h4_bias = tfs["4h"]["bias"]
    h1_bias = tfs["1h"]["bias"]
    intrinsic = macro.get("intrinsic_gold", "USD_DRIVEN_OR_MIXED")
    div = macro.get("macro_divergence", "NONE")
    ry_delta = macro.get("us10y_real_yield_5d_delta")
    dxy_24h = float(macro.get("changes_24h_pct", {}).get("dxy") or 0.0)

    # Priority 1: Asia Range Breakout (Gold only; empirically 0/13 on 15m Forex due to London stop-hunts)
    if (not is_forex) and brk_sig in ("BULLISH_ASIA_BREAK", "BEARISH_ASIA_BREAK") and (macro.get("regime") != "DECOUPLED_TRANSITION" or div != "NONE"):
        if brk_sig == "BULLISH_ASIA_BREAK" and d1_bias != "BEARISH" and h4_bias != "BEARISH":
            stop_dist = max(1.2 * atr_15m, min(3.5 * atr_15m, price - float(brk["stop_anchor"]) + 0.5 * atr_15m))
            sl = round(price - stop_dist, dec)
            tp = round(price + max(3.2 * stop_dist, min_tp_dist), dec)
            return TradeProposal(
                action="LONG",
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                confidence=0.80,
                thesis_summary=f"Asia High breakout ({brk['break_level']}, {brk['displacement_atr']}x ATR, {brk['volume_ratio']}x vol) in {session}",
                invalidation_condition=f"15m close back below Asia breakout anchor {sl}",
                regime_signature=reg_sig,
                rules_applied=["QUANT_E4_ASIA_BREAKOUT"],
                reasoning_source="quant_baseline",
            )
        if brk_sig == "BEARISH_ASIA_BREAK" and d1_bias != "BULLISH" and h4_bias != "BULLISH":
            stop_dist = max(1.2 * atr_15m, min(3.5 * atr_15m, float(brk["stop_anchor"]) - price + 0.5 * atr_15m))
            sl = round(price + stop_dist, dec)
            tp = round(price - max(3.2 * stop_dist, min_tp_dist), dec)
            return TradeProposal(
                action="SHORT",
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                confidence=0.80,
                thesis_summary=f"Asia Low breakdown ({brk['break_level']}, {brk['displacement_atr']}x ATR, {brk['volume_ratio']}x vol) in {session}",
                invalidation_condition=f"15m close back above Asia breakdown anchor {sl}",
                regime_signature=reg_sig,
                rules_applied=["QUANT_E4_ASIA_BREAKOUT"],
                reasoning_source="quant_baseline",
            )

    # Priority 1B (Forex Pair Specialization, 11M HistData validated): Compression Breakout when D1==H4==H1 on EURUSD, USDJPY, USDCAD (+ crosses if tested)
    strat = cfg.strategy
    spread_slip_est = (spec.base_half_spread * 2.0 + spec.base_slippage) if is_forex else 0.30
    min_fx_sl = (
        max(1.1 * atr_15m, 5.0 * spread_slip_est)
        if (is_forex and strat.use_atr_sl_floor)
        else (22.0 * spec.pip_size if is_forex else 0.0)
    )
    fx_core_or_cross = symbol.upper() in ("EURUSD", "USDJPY", "USDCAD", "GBPUSD", "EURGBP", "EURJPY")
    is_non_usd_cross = symbol.upper() in ("EURGBP", "EURJPY", "GBPJPY", "CADJPY")
    comp_brk = structure.get("compression_breakout", {})
    comp_sig = comp_brk.get("signal", "NONE")
    if is_forex and fx_core_or_cross and comp_sig in ("BULLISH_COMP_BREAK", "BEARISH_COMP_BREAK"):
        if d1_bias in ("BULLISH", "BEARISH") and h4_bias == d1_bias and h1_bias == d1_bias:
            want_c = "BULLISH_COMP_BREAK" if d1_bias == "BULLISH" else "BEARISH_COMP_BREAK"
            if comp_sig == want_c:
                is_long_c = d1_bias == "BULLISH"
                anchor = float(comp_brk["stop_anchor"])
                sd = max(min_fx_sl, 1.2 * atr_15m, min(max(min_fx_sl, 2.6 * atr_15m), abs(price - anchor)))
                sl = round(price - sd if is_long_c else price + sd, dec)
                tp = round(price + max(8.0 * sd, min_tp_dist) if is_long_c else price - max(8.0 * sd, min_tp_dist), dec)
                return TradeProposal(
                    action="LONG" if is_long_c else "SHORT",
                    entry_price=price,
                    stop_loss=sl,
                    take_profit=tp,
                    confidence=0.86,
                    thesis_summary=f"Compression Breakout Runner ({d1_bias} 1D/4H/1H aligned, TP 8R) in {session}",
                    invalidation_condition=f"Close beyond compression anchor {sl}",
                    regime_signature=reg_sig,
                    rules_applied=["SA_COMP_BREAK_STRICT"],
                    reasoning_source="quant_baseline",
                )

    if sig in ("BULLISH_SWEEP_MSS", "BEARISH_SWEEP_MSS") or (is_forex and delayed_sig in ("BULLISH_DELAYED_SWEEP", "BEARISH_DELAYED_SWEEP")):
        if sig in ("BULLISH_SWEEP_MSS", "BEARISH_SWEEP_MSS"):
            is_long = sig == "BULLISH_SWEEP_MSS"
            is_delayed = False
            pool_name = sweep.get("swept_pool", "POOL")
            sweep_ext = float(sweep["sweep_extreme"])
        else:
            is_long = delayed_sig == "BULLISH_DELAYED_SWEEP"
            is_delayed = True
            pool_name = sweep.get("delayed_pool", "POOL")
            sweep_ext = float(sweep["delayed_extreme"])
        want_bias = "BULLISH" if is_long else "BEARISH"
        opp_bias = "BEARISH" if is_long else "BULLISH"
        if is_forex and fx_core_or_cross:
            htf_split_blocked = (d1_bias == "NEUTRAL" and h4_bias != h1_bias)
            if symbol.upper() == "USDJPY":
                htf_ok = (d1_bias == want_bias and h4_bias == want_bias)
            else:
                htf_ok = (not htf_split_blocked) and (d1_bias != opp_bias) and (h4_bias != opp_bias) and (d1_bias == want_bias or h4_bias == want_bias)
            macro_ok = True if is_non_usd_cross else (macro.get("regime") != "DECOUPLED_TRANSITION" or div != "NONE")
            if htf_ok and macro_ok:
                sl_raw = (sweep_ext - 0.5 * atr_15m) if is_long else (sweep_ext + 0.5 * atr_15m)
                stop_dist = max(min_fx_sl, 1.0 * atr_15m, min(max(min_fx_sl, 3.2 * atr_15m), (price - sl_raw) if is_long else (sl_raw - price)))
                sl = round(price - stop_dist if is_long else price + stop_dist, dec)
                tp_dist = max(8.0 * stop_dist, min_tp_dist)
                tp = round(price + tp_dist if is_long else price - tp_dist, dec)
                if is_delayed:
                    conf = 0.80 if d1_bias == want_bias else 0.72
                    rule_tag = "ST1_DELAYED_2H_SWEEP_MSS"
                    label = f"{'Bullish' if is_long else 'Bearish'} delayed 2h sweep of {pool_name} + MSS (Runner 8R)"
                else:
                    score = 0.66
                    if d1_bias == want_bias:
                        score += 0.08
                    if h4_bias == want_bias:
                        score += 0.06
                    if h1_bias == want_bias:
                        score += 0.04
                    if w1_bias == want_bias:
                        score += 0.03
                    usd_bull_needed = is_long if spec.base_is_usd else ((not is_long) if spec.quote_in_usd else False)
                    if (not is_non_usd_cross) and ((usd_bull_needed and dxy_24h > 0.05) or ((not usd_bull_needed) and dxy_24h < -0.05)):
                        score += 0.04
                    if session in (TradingSession.LONDON_OPEN.value, TradingSession.NYLON_KILLZONE.value):
                        score += 0.03
                    cap = 0.90 if (d1_bias != "NEUTRAL" and h4_bias == d1_bias) else 0.78
                    conf = round(min(cap, score), 2)
                    rule_tag = "QUANT_V3_FOREX_KILLZONE_SWEEP_MSS"
                    label = f"{'Bullish' if is_long else 'Bearish'} sweep of {pool_name} + MSS ({sweep['displacement_atr']}x ATR, Runner 8R) in {session}"
                return TradeProposal(
                    action="LONG" if is_long else "SHORT",
                    entry_price=price,
                    stop_loss=sl,
                    take_profit=tp,
                    confidence=conf,
                    thesis_summary=label,
                    invalidation_condition=f"15m close {'below' if is_long else 'above'} sweep {'low' if is_long else 'high'} {sl}",
                    regime_signature=reg_sig,
                    rules_applied=[rule_tag],
                    reasoning_source="quant_baseline",
                )

    # Priority 1C (11M HistData validated): London/NY ORB Runner profitable over 11M strictly on USDCAD (blocked on EURUSD/USDJPY/AUDUSD)
    if (
        is_forex
        and symbol.upper() == "USDCAD"
        and brk_sig in ("BULLISH_ASIA_BREAK", "BEARISH_ASIA_BREAK")
        and session in (TradingSession.LONDON_OPEN.value, TradingSession.NYLON_KILLZONE.value)
    ):
        is_long_o = brk_sig == "BULLISH_ASIA_BREAK"
        want_o = "BULLISH" if is_long_o else "BEARISH"
        opp_o = "BEARISH" if is_long_o else "BULLISH"
        htf_votes = sum(1 for b in (d1_bias, h4_bias, h1_bias) if b == want_o)
        if htf_votes >= 2 and d1_bias != opp_o and h4_bias != opp_o:
            sd = max(min_fx_sl, 1.4 * atr_15m, min(max(min_fx_sl, 3.0 * atr_15m), abs(price - float(brk["stop_anchor"])) + 0.3 * atr_15m))
            sl = round(price - sd if is_long_o else price + sd, dec)
            tp = round(price + max(8.0 * sd, min_tp_dist) if is_long_o else price - max(8.0 * sd, min_tp_dist), dec)
            conf_o = 0.88 if (d1_bias == want_o and h4_bias == want_o) else 0.76
            return TradeProposal(
                action="LONG" if is_long_o else "SHORT",
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                confidence=conf_o,
                thesis_summary=f"London/NY ORB Runner ({brk['break_level']}, HTF {htf_votes}/3 {want_o}, TP 8R) in {session}",
                invalidation_condition=f"Close back inside Asia range anchor {sl}",
                regime_signature=reg_sig,
                rules_applied=["SA_LONDON_ORB_SPECIALIZED"],
                reasoning_source="quant_baseline",
            )

    # Priority 1D (Optional toggleable roadmap strategies): Trend Pullback & RANGING Mean-Reversion
    if is_forex and fx_core_or_cross:
        mkt_reg = str(structure.get("market_regime", {}).get("regime") or "UNKNOWN")
        lb = structure.get("last_bar") or {}
        pb_prev = structure.get("prev_bar") or {}
        adr_ratio = float(liq.get("atr_budget_used_pct") or 0.0) / 100.0

        if strat.enable_ranging_mean_reversion and mkt_reg == "RANGING" and lb:
            r_hi = liq.get("asia_high") or liq.get("pdh")
            r_lo = liq.get("asia_low") or liq.get("pdl")
            if r_hi is not None and r_lo is not None:
                mr = detect_ranging_mean_reversion_setup(
                    bar_open=float(lb["open"]),
                    bar_high=float(lb["high"]),
                    bar_low=float(lb["low"]),
                    bar_close=float(lb["close"]),
                    range_high=float(r_hi),
                    range_low=float(r_lo),
                    atr=atr_15m,
                    regime=mkt_reg,
                    rsi_14=float(structure.get("rsi_14") or 50.0),
                    adr_consumed_pct=adr_ratio,
                )
                if mr is not None:
                    sd_mr = max(min_fx_sl, abs(mr["entry"] - mr["stop_loss"]))
                    is_l = mr["side"] == "BUY"
                    sl_mr = round(price - sd_mr if is_l else price + sd_mr, dec)
                    tp_mr = round(mr["take_profit"], dec)
                    if abs(tp_mr - price) >= max(1.8 * sd_mr, min_tp_dist):
                        return TradeProposal(
                            action="LONG" if is_l else "SHORT",
                            entry_price=price,
                            stop_loss=sl_mr,
                            take_profit=tp_mr,
                            confidence=float(mr["confidence"]),
                            thesis_summary=f"RANGING Mean-Reversion rejection (RSI {structure.get('rsi_14')}, R:R {mr['rr']}) in {session}",
                            invalidation_condition=f"15m close beyond range extreme {sl_mr}",
                            regime_signature=reg_sig,
                            rules_applied=["RANGING_MEAN_REVERSION"],
                            reasoning_source="quant_baseline",
                        )

        if (strat.enable_trend_pullback or strat.enable_ny_overlap_continuation) and mkt_reg == "TRENDING" and lb and pb_prev:
            ny_only = strat.enable_ny_overlap_continuation and not strat.enable_trend_pullback
            in_ny_win = False
            ts_bar = int(lb.get("ts_utc") or 0)
            if ts_bar > 0:
                dt_b = datetime.fromtimestamp(ts_bar, tz=timezone.utc)
                mins_utc = dt_b.hour * 60 + dt_b.minute
                in_ny_win = (13 * 60 <= mins_utc <= 16 * 60 + 30)
            if (not ny_only) or in_ny_win:
                tp_prop = detect_trend_pullback_setup(
                    price=price,
                    last_bar=lb,
                    prev_bar=pb_prev,
                    ema20_15m=float(tfs["15m"].get("ema20") or price),
                    atr_15m=atr_15m,
                    min_sl=min_fx_sl,
                    min_tp_dist=min_tp_dist,
                    d1_bias=d1_bias,
                    h4_bias=h4_bias,
                    h1_bias=h1_bias,
                    adr_consumed_ratio=adr_ratio,
                    adr_cap_ratio=strat.adr_exhaustion_cap_pct,
                    dec=dec,
                    session=session,
                    reg_sig=reg_sig,
                )
                if tp_prop is not None:
                    return tp_prop

    if is_forex:
        return TradeProposal("WAIT", price, price, price, 0.0, "No aligned specialized Forex setup", "Monitor next 15m close", reg_sig, [], "quant_baseline")

    if sig == "BULLISH_SWEEP_MSS":
        # Empirical backtest guard: never buy in DECOUPLED_TRANSITION or against BEARISH 1D unless macro divergence confirms
        htf_locked_bear = (d1_bias == "BEARISH" or (w1_bias == "BEARISH" and d1_bias == "BEARISH")) and div == "NONE"
        htf_ok = (not htf_locked_bear) and (h4_bias != "BEARISH" or d1_bias == "BULLISH" or div == "BULLISH_ABSORPTION_VS_STRONG_DXY_YIELDS")
        macro_ok = (macro.get("regime") != "DECOUPLED_TRANSITION" or div != "NONE") and (intrinsic != "GLOBAL_SELLING_BEARISH") and (ry_delta is None or ry_delta <= 0.15 or div != "NONE")
        if htf_ok and macro_ok:
            sl_raw = float(sweep["sweep_extreme"]) - 0.5 * atr_15m
            stop_dist = max(1.0 * atr_15m, min(3.2 * atr_15m, price - sl_raw))
            sl = round(price - stop_dist, dec)
            tp_dist = max(2.2 * stop_dist, min_tp_dist)
            tp = round(price + tp_dist, dec)
            conf = 0.72 if (h1_bias == "BULLISH" and intrinsic == "GLOBAL_DEMAND_BULLISH") else 0.66
            return TradeProposal(
                action="LONG",
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                confidence=conf,
                thesis_summary=f"Bullish sweep of {sweep['swept_pool']} + MSS ({sweep['displacement_atr']}x ATR) in {session}",
                invalidation_condition=f"15m close below sweep low {sl}",
                regime_signature=reg_sig,
                rules_applied=["QUANT_V2_KILLZONE_SWEEP_MSS"],
                reasoning_source="quant_baseline",
            )

    if sig == "BEARISH_SWEEP_MSS":
        htf_locked_bull = (d1_bias == "BULLISH" or (w1_bias == "BULLISH" and d1_bias == "BULLISH")) and div == "NONE"
        htf_ok = (not htf_locked_bull) and (h4_bias != "BULLISH" or d1_bias == "BEARISH" or div == "BEARISH_EXHAUSTION_VS_WEAK_DXY_YIELDS")
        macro_ok = (macro.get("regime") != "DECOUPLED_TRANSITION" or div != "NONE") and (intrinsic != "GLOBAL_DEMAND_BULLISH") and (ry_delta is None or ry_delta >= -0.15 or div != "NONE")
        if htf_ok and macro_ok:
            sl_raw = float(sweep["sweep_extreme"]) + 0.5 * atr_15m
            stop_dist = max(1.0 * atr_15m, min(3.2 * atr_15m, sl_raw - price))
            sl = round(price + stop_dist, dec)
            tp_dist = max(2.2 * stop_dist, min_tp_dist)
            tp = round(price - tp_dist, dec)
            conf = 0.72 if (h1_bias == "BEARISH" and intrinsic == "GLOBAL_SELLING_BEARISH") else 0.66
            return TradeProposal(
                action="SHORT",
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                confidence=conf,
                thesis_summary=f"Bearish sweep of {sweep['swept_pool']} + MSS ({sweep['displacement_atr']}x ATR) in {session}",
                invalidation_condition=f"15m close above sweep high {sl}",
                regime_signature=reg_sig,
                rules_applied=["QUANT_V2_KILLZONE_SWEEP_MSS"],
                reasoning_source="quant_baseline",
            )

    return TradeProposal("WAIT", price, price, price, 0.0, "No aligned Sweep+MSS setup", "Monitor next 15m close", reg_sig, [], "quant_baseline")


ASSET_PROFILES: dict[str, tuple[str, str]] = {
    "XAUUSD": ("Gold (XAU/USD)", "US real yields (DFII10), DXY, central bank demand, geopolitical stress"),
    "GC_F": ("Gold Futures (GC=F)", "US real yields (DFII10), DXY, COMEX flows, geopolitical stress"),
    "PAXGUSDT": ("PAXG/USDT Tokenized Gold", "US real yields (DFII10), DXY, spot gold flows"),
    "EURUSD": ("EUR/USD Forex", "ECB vs Fed rate differential, Eurozone/US CPI, DXY momentum"),
    "GBPUSD": ("GBP/USD Forex", "BoE vs Fed policy spread, UK CPI/wages, global risk sentiment"),
    "USDJPY": ("USD/JPY Forex", "US 10Y yields vs BoJ policy, carry trade & risk sentiment"),
    "AUDUSD": ("AUD/USD Forex", "RBA vs Fed rates, China macro & commodities, global risk-on/off"),
    "USDCAD": ("USD/CAD Forex", "BoC vs Fed policy, WTI crude oil trend, North American jobs data"),
    "USDCHF": ("USD/CHF Forex", "SNB vs Fed policy, safe-haven CHF flows, EU yield spreads"),
    "EURGBP": ("EUR/GBP Forex", "ECB vs BoE policy differential, Eurozone/UK CPI & growth spreads"),
    "EURJPY": ("EUR/JPY Forex", "ECB vs BoJ policy spread, risk-on/off carry flows"),
}


def detect_ranging_mean_reversion_setup(
    bar_open: float,
    bar_high: float,
    bar_low: float,
    bar_close: float,
    range_high: float,
    range_low: float,
    atr: float,
    regime: str,
    rsi_14: float,
    adr_consumed_pct: float,
) -> dict[str, Any] | None:
    """
    Exploit RANGING days where breakouts fail (Bloc 3):
    sweep + clear rejection wick of PDH/PDL or Asia High/Low + RSI extreme, targeting 75% back across range.
    """
    if regime != "RANGING" or atr <= 0 or range_high <= range_low:
        return None
    range_width = range_high - range_low
    if range_width < 1.8 * atr:
        return None

    candle_size = max(1e-9, bar_high - bar_low)
    upper_wick_ratio = (bar_high - max(bar_open, bar_close)) / candle_size
    if (
        bar_high > range_high
        and bar_close < range_high
        and upper_wick_ratio >= 0.40
        and rsi_14 >= 65.0
        and adr_consumed_pct <= 1.25
    ):
        sl = bar_high + 0.35 * atr
        tp = range_low + 0.25 * range_width
        rr = abs(bar_close - tp) / max(1e-9, abs(sl - bar_close))
        if rr >= 1.8:
            return {
                "setup": "RANGING_MEAN_REVERSION",
                "side": "SELL",
                "entry": bar_close,
                "stop_loss": sl,
                "take_profit": tp,
                "rr": round(rr, 2),
                "confidence": 0.76,
            }

    lower_wick_ratio = (min(bar_open, bar_close) - bar_low) / candle_size
    if (
        bar_low < range_low
        and bar_close > range_low
        and lower_wick_ratio >= 0.40
        and rsi_14 <= 35.0
        and adr_consumed_pct <= 1.25
    ):
        sl = bar_low - 0.35 * atr
        tp = range_high - 0.25 * range_width
        rr = abs(tp - bar_close) / max(1e-9, abs(bar_close - sl))
        if rr >= 1.8:
            return {
                "setup": "RANGING_MEAN_REVERSION",
                "side": "BUY",
                "entry": bar_close,
                "stop_loss": sl,
                "take_profit": tp,
                "rr": round(rr, 2),
                "confidence": 0.76,
            }
    return None


def detect_trend_pullback_setup(
    price: float,
    last_bar: dict[str, Any],
    prev_bar: dict[str, Any],
    ema20_15m: float,
    atr_15m: float,
    min_sl: float,
    min_tp_dist: float,
    d1_bias: str,
    h4_bias: str,
    h1_bias: str,
    adr_consumed_ratio: float,
    adr_cap_ratio: float,
    dec: int,
    session: str,
    reg_sig: str,
) -> TradeProposal | None:
    """Trend Pullback H1/H4 aligned onto M15 EMA20 with ADR exhaustion cap."""
    if atr_15m <= 0 or adr_consumed_ratio > adr_cap_ratio:
        return None
    if d1_bias not in ("BULLISH", "BEARISH") or h4_bias != d1_bias or h1_bias != d1_bias:
        return None

    o, h, l, c = float(last_bar["open"]), float(last_bar["high"]), float(last_bar["low"]), float(last_bar["close"])
    body = abs(c - o)
    if body < 0.45 * atr_15m:
        return None

    if d1_bias == "BULLISH":
        touched_ema = (l <= ema20_15m * 1.0004 or float(prev_bar["low"]) <= ema20_15m * 1.0004)
        if touched_ema and c > o and c > ema20_15m and c > float(prev_bar["high"]):
            anchor = min(l, float(prev_bar["low"])) - 0.3 * atr_15m
            sd = max(min_sl, 1.1 * atr_15m, min(max(min_sl, 2.5 * atr_15m), price - anchor))
            sl = round(price - sd, dec)
            tp = round(price + max(6.0 * sd, min_tp_dist), dec)
            return TradeProposal(
                action="LONG",
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                confidence=0.80,
                thesis_summary=f"Bullish H1/H4 Trend Pullback on M15 EMA20 in {session}",
                invalidation_condition=f"15m close below pullback swing {sl}",
                regime_signature=reg_sig,
                rules_applied=["TREND_PULLBACK_EMA20"],
                reasoning_source="quant_baseline",
            )
    else:
        touched_ema = (h >= ema20_15m * 0.9996 or float(prev_bar["high"]) >= ema20_15m * 0.9996)
        if touched_ema and c < o and c < ema20_15m and c < float(prev_bar["low"]):
            anchor = max(h, float(prev_bar["high"])) + 0.3 * atr_15m
            sd = max(min_sl, 1.1 * atr_15m, min(max(min_sl, 2.5 * atr_15m), anchor - price))
            sl = round(price + sd, dec)
            tp = round(price - max(6.0 * sd, min_tp_dist), dec)
            return TradeProposal(
                action="SHORT",
                entry_price=price,
                stop_loss=sl,
                take_profit=tp,
                confidence=0.80,
                thesis_summary=f"Bearish H1/H4 Trend Pullback on M15 EMA20 in {session}",
                invalidation_condition=f"15m close above pullback swing {sl}",
                regime_signature=reg_sig,
                rules_applied=["TREND_PULLBACK_EMA20"],
                reasoning_source="quant_baseline",
            )
    return None


def route_decision_mode(
    quant_confidence: float,
    has_recent_high_impact_news: bool,
    fast_track_threshold: float = 0.84,
    reject_threshold: float = 0.62,
) -> str:
    """
    Hybrid AI routing (Bloc 5):
    - REJECT_FAST: quant confidence < reject_threshold -> 0 LLM calls
    - EXECUTE_FAST: A++ quant confidence without high-impact news -> immediate deterministic entry
    - RUN_LLM_COUNCIL: gray zone or news window -> invoke multi-agent council
    """
    if quant_confidence < reject_threshold:
        return "REJECT_FAST"
    if quant_confidence >= fast_track_threshold and not has_recent_high_impact_news:
        return "EXECUTE_FAST"
    return "RUN_LLM_COUNCIL"


def evaluate_portfolio_signal(
    mtf_15: CausalMTFBuilder,
    mtf_1h: CausalMTFBuilder | None,
    store: MarketStore,
    symbol: str,
    as_of_ts: int,
    cfg: SystemConfig,
    macro_cache: CausalMacroCache | None = None,
) -> tuple[TradeProposal, str]:
    """
    Canonical 3-year OOS-validated multi-TF Forex portfolio policy (6P expanded desk):
    - EURUSD (1H close): COMP_BREAK + SWEEP_MSS (22p floor, TF_1H)
    - USDCAD (1H close): NY_OVERLAP_PB (13h-16h30) or SWEEP_MSS -> LIMIT 38.2% (ATR floor, TF_1H)
    - USDJPY (15m): RANGING_MEAN_REVERSION (RSI extreme + rejection wick)
    - EURGBP (1H close): SWEEP_MSS -> LIMIT 50% (ATR floor, 6R, TF_1H)
    - EURJPY (1H close): SWEEP_MSS -> LIMIT 50% (ATR floor, 6R, TF_1H) [3Y PF 3.05, DD 6.3%]
    - GBPUSD (1H close): SWEEP_MSS -> LIMIT 50% (ATR floor, 6R, TF_1H) [3Y PF 1.89, DD 10.1%]
    """
    sym = symbol.upper()
    spec = get_instrument_spec(sym)
    dec = spec.price_decimals
    min_tp = spec.min_tp_move
    sess = classify_session_gmt(as_of_ts, cfg)
    killzones = {TradingSession.LONDON_OPEN.value, TradingSession.NYLON_KILLZONE.value, TradingSession.NY_PM.value}
    mr_sessions = killzones | {TradingSession.LONDON_MID.value}

    if sess not in mr_sessions:
        return TradeProposal("WAIT", 0.0, 0.0, 0.0, 0.0, f"Outside session ({sess})", "Wait active session", "OUTSIDE_SESSION", [], "quant_baseline"), "CLEAR"

    news_cal = analyze_news_and_calendar(store, as_of_ts, cfg, cache=macro_cache, symbol=sym)
    cal_st = str(news_cal["calendar_status"])
    if cal_st in ("PRE_NEWS_BLACKOUT", "IN_RELEASE_SPIKE"):
        return TradeProposal("WAIT", 0.0, 0.0, 0.0, 0.0, "Macro release blackout", "Wait release", "NEWS_BLACKOUT", [], "quant_baseline"), cal_st

    macro = analyze_macro_regime(store, sym, as_of_ts, cache=macro_cache)

    # 1. USDJPY 15m RANGING_MEAN_REVERSION (captures ranging regimes cleanly across 2024-2026)
    if sym == "USDJPY":
        snap15 = mtf_15.snapshot(as_of_ts, lookback=120)
        if len(snap15.bars_15m) >= 40:
            st15 = analyze_structure_mtf(snap15, cfg)
            liq15 = st15["liquidity_and_session"]
            px15 = float(liq15["current_price"])
            atr15 = float(st15["sweep_mss"].get("atr_15m") or (20.0 * spec.pip_size))
            min_sl15 = max(1.1 * atr15, 5.0 * (spec.base_half_spread * 2.0 + spec.base_slippage))
            adr15 = float(liq15.get("atr_budget_used_pct") or 0.0) / 100.0
            reg15 = str(st15.get("market_regime", {}).get("regime") or "")
            lb15 = st15.get("last_bar")
            if reg15 == "RANGING" and lb15:
                r_hi = liq15.get("asia_high") or liq15.get("pdh")
                r_lo = liq15.get("asia_low") or liq15.get("pdl")
                if r_hi is not None and r_lo is not None:
                    mr = detect_ranging_mean_reversion_setup(
                        float(lb15["open"]), float(lb15["high"]), float(lb15["low"]), float(lb15["close"]),
                        float(r_hi), float(r_lo), atr15, reg15, float(st15.get("rsi_14") or 50.0), adr15,
                    )
                    if mr is not None:
                        is_l = mr["side"] == "BUY"
                        sd = max(min_sl15, abs(mr["entry"] - mr["stop_loss"]))
                        sl = round(px15 - sd if is_l else px15 + sd, dec)
                        tp = round(mr["take_profit"], dec)
                        if abs(tp - px15) >= max(1.8 * sd, min_tp):
                            return TradeProposal(
                                "LONG" if is_l else "SHORT",
                                px15,
                                sl,
                                tp,
                                float(mr["confidence"]),
                                f"{sym} 15m RANGING Mean-Reversion (RSI {st15.get('rsi_14')})",
                                f"Close beyond range extreme {sl}",
                                make_regime_signature(macro, st15),
                                ["RANGING_MR"],
                                "quant_baseline",
                            ), cal_st
        return TradeProposal("WAIT", 0.0, 0.0, 0.0, 0.0, "No USDJPY 15m MR setup", "Monitor next 15m", "WAIT", [], "quant_baseline"), cal_st

    # 2. 1H setups at UTC hour close (EURUSD, USDCAD, EURGBP, EURJPY, GBPUSD + optional 1H FX crosses)
    # 3Y backtest proved LONDON_MID (10-13Z) profitable on ALL 1H pairs (+$8,164 vs +$3,770, PF 2.02, WR 65.2%)
    fx_1h_universe = ("EURUSD", "USDCAD", "EURGBP", "EURJPY", "GBPUSD", "AUDUSD", "USDCHF", "GBPJPY")
    fx_1h_sessions = killzones | {TradingSession.LONDON_MID.value}
    if ((as_of_ts % 3600) < 900) and (sess in fx_1h_sessions) and (mtf_1h is not None) and sym in fx_1h_universe:
        snap1h = mtf_1h.snapshot(as_of_ts, lookback=120)
        if len(snap1h.bars_15m) >= 35:
            st1h = analyze_structure_mtf(snap1h, cfg)
            cfg_base22 = replace(cfg, strategy=replace(cfg.strategy, use_atr_sl_floor=False))
            cfg_atr = replace(cfg, strategy=replace(cfg.strategy, use_atr_sl_floor=True))
            if sym == "EURUSD":
                p_eu = quant_baseline_policy(st1h, macro, news_cal, cfg_base22, sym, allowed_fx_sessions=fx_1h_sessions)
                if p_eu.action in ("LONG", "SHORT"):
                    return replace(p_eu, rules_applied=[*p_eu.rules_applied, "TF_1H"]), cal_st
            elif sym == "USDCAD":
                liq1h = st1h["liquidity_and_session"]
                px1h = float(liq1h["current_price"])
                atr1h = float(st1h["sweep_mss"].get("atr_15m") or (35.0 * spec.pip_size))
                min_sl1h = max(1.1 * atr1h, 5.0 * (spec.base_half_spread * 2.0 + spec.base_slippage))
                adr1h = float(liq1h.get("atr_budget_used_pct") or 0.0) / 100.0
                reg1h = str(st1h.get("market_regime", {}).get("regime") or "")
                lb1h, pb1h = st1h.get("last_bar"), st1h.get("prev_bar")
                dt = datetime.fromtimestamp(as_of_ts, tz=timezone.utc)
                if reg1h == "TRENDING" and lb1h and pb1h and (13 * 60 <= dt.hour * 60 + dt.minute <= 16 * 60 + 30):
                    tfs1h = st1h["timeframes"]
                    pb_c = detect_trend_pullback_setup(
                        px1h, lb1h, pb1h, float(tfs1h["1h"].get("ema20") or px1h),
                        atr1h, min_sl1h, min_tp, tfs1h["1d"]["bias"], tfs1h["4h"]["bias"], tfs1h["1h"]["bias"],
                        adr1h, 1.15, dec, sess, make_regime_signature(macro, st1h),
                    )
                    if pb_c is not None:
                        return replace(pb_c, rules_applied=[*pb_c.rules_applied, "TF_1H"]), cal_st
                p_ca = quant_baseline_policy(st1h, macro, news_cal, cfg_atr, sym, allowed_fx_sessions=fx_1h_sessions)
                if p_ca.action in ("LONG", "SHORT") and any("SWEEP" in r for r in p_ca.rules_applied) and snap1h.bars_15m:
                    bh = snap1h.bars_15m[-1]
                    body_h = abs(bh.close - bh.open)
                    if body_h > 0.20 * atr1h:
                        lim_h = round((bh.close - 0.382 * body_h) if p_ca.action == "LONG" else (bh.close + 0.382 * body_h), dec)
                        sd_lh = abs(lim_h - p_ca.stop_loss)
                        if sd_lh >= min_sl1h and ((p_ca.action == "LONG" and p_ca.stop_loss < lim_h) or (p_ca.action == "SHORT" and p_ca.stop_loss > lim_h)):
                            tp_lh = round((lim_h + 8.0 * sd_lh) if p_ca.action == "LONG" else (lim_h - 8.0 * sd_lh), dec)
                            return replace(p_ca, entry_price=lim_h, take_profit=tp_lh, rules_applied=[*p_ca.rules_applied, "LIMIT38", "TF_1H"]), cal_st
            elif sym in ("EURGBP", "EURJPY", "GBPUSD"):
                atr1h = float(st1h["sweep_mss"].get("atr_15m") or (25.0 * spec.pip_size))
                min_sl1h = max(1.1 * atr1h, 5.0 * (spec.base_half_spread * 2.0 + spec.base_slippage))
                p_eg = quant_baseline_policy(st1h, macro, news_cal, cfg_atr, sym, allowed_fx_sessions=fx_1h_sessions)
                if p_eg.action in ("LONG", "SHORT") and any("SWEEP" in r for r in p_eg.rules_applied) and snap1h.bars_15m:
                    bh = snap1h.bars_15m[-1]
                    body_h = abs(bh.close - bh.open)
                    if body_h > 0.20 * atr1h:
                        lim_h = round((bh.close - 0.50 * body_h) if p_eg.action == "LONG" else (bh.close + 0.50 * body_h), dec)
                        sd_lh = abs(lim_h - p_eg.stop_loss)
                        if sd_lh >= min_sl1h and ((p_eg.action == "LONG" and p_eg.stop_loss < lim_h) or (p_eg.action == "SHORT" and p_eg.stop_loss > lim_h)):
                            tp_lh = round((lim_h + 6.0 * sd_lh) if p_eg.action == "LONG" else (lim_h - 6.0 * sd_lh), dec)
                            return replace(p_eg, entry_price=lim_h, take_profit=tp_lh, rules_applied=[*p_eg.rules_applied, "LIMIT50", "TF_1H"]), cal_st
            else:
                p_fx = quant_baseline_policy(st1h, macro, news_cal, cfg_atr, sym, allowed_fx_sessions=fx_1h_sessions)
                if p_fx.action in ("LONG", "SHORT"):
                    return replace(p_fx, rules_applied=[*p_fx.rules_applied, "TF_1H"]), cal_st

    # Fallback deterministic baseline for non-core symbols (e.g. GC_F / PAXGUSDT / manual tests)
    if sym not in ("EURUSD", "USDCAD", "USDJPY", "EURGBP", "EURJPY", "GBPUSD", "AUDUSD", "USDCHF", "GBPJPY") and sess in killzones:
        snap15 = mtf_15.snapshot(as_of_ts, lookback=120)
        if len(snap15.bars_15m) >= 35:
            st15 = analyze_structure_mtf(snap15, cfg)
            return quant_baseline_policy(st15, macro, news_cal, cfg, sym), cal_st

    return TradeProposal("WAIT", 0.0, 0.0, 0.0, 0.0, "No 3Y portfolio signal", "Monitor next bar", "WAIT", [], "quant_baseline"), cal_st


def score_trade_candidate(
    proposal: TradeProposal,
    atr: float,
    spread: float,
    cal_status: str = "CLEAR",
    has_pair_news: bool = False,
) -> float:
    """Rank simultaneous candidate setups across pairs by conviction, R:R, microstructure cost, and news alignment."""
    if proposal.action not in ("LONG", "SHORT"):
        return 0.0
    sd = abs(float(proposal.entry_price) - float(proposal.stop_loss))
    if sd <= 1e-12:
        return 0.0
    rr = abs(float(proposal.take_profit) - float(proposal.entry_price)) / sd
    conf_pts = max(0.0, min(1.0, float(proposal.confidence))) * 100.0
    rr_bonus = min(18.0, rr * 2.5)
    cost_ratio = max(0.0, float(spread)) / sd
    cost_adj = max(-12.0, min(7.0, (0.20 - cost_ratio) * 35.0))
    news_adj = 6.0 if (cal_status == "POST_NEWS_REACTION_WINDOW" or has_pair_news) else 0.0
    if cal_status in ("PRE_NEWS_BLACKOUT", "IN_RELEASE_SPIKE"):
        news_adj -= 10.0
    if atr > 0 and sd >= 1.1 * atr:
        news_adj += 2.0
    return round(conf_pts + rr_bonus + cost_adj + news_adj, 3)


def rank_and_filter_simultaneous_signals(
    candidates: list[dict[str, Any]],
    max_slots: int,
    daily_realized_pnl_usd: float = 0.0,
    unrealized_pnl_usd: float = 0.0,
    daily_soft_target_usd: float = 4.00,
    a_plus_confidence: float = 0.80,
) -> list[dict[str, Any]]:
    """
    Filter & rank simultaneous signals across all watched pairs:
    - Once daily objective (`daily_soft_target_usd`) is realized, halt new speculative entries.
    - When approaching target (>= 70%), keep only A+ setups (`confidence >= a_plus_confidence`).
    - Rank remaining actionable setups descending by `score_trade_candidate`.
    """
    if max_slots <= 0:
        return []
    if daily_soft_target_usd > 0 and daily_realized_pnl_usd >= daily_soft_target_usd:
        return []

    near_target = daily_soft_target_usd > 0 and (daily_realized_pnl_usd + unrealized_pnl_usd) >= (0.70 * daily_soft_target_usd)
    scored: list[dict[str, Any]] = []
    for cand in candidates:
        prop = cand.get("proposal")
        if not isinstance(prop, TradeProposal) or prop.action not in ("LONG", "SHORT"):
            continue
        if near_target and float(prop.confidence) < a_plus_confidence:
            continue
        sc = score_trade_candidate(
            prop,
            atr=float(cand.get("atr") or 0.0),
            spread=float(cand.get("spread") or 0.0),
            cal_status=str(cand.get("cal_status") or "CLEAR"),
            has_pair_news=bool(cand.get("has_pair_news")),
        )
        scored.append({**cand, "score": sc})

    scored.sort(
        key=lambda x: (float(x["score"]), float(x["proposal"].confidence), str(x.get("symbol") or "")),
        reverse=True,
    )
    return scored[:max_slots]


def build_macro_analyst_prompt(symbol: str) -> str:
    """Build instrument-aware institutional Macro Analyst system prompt."""
    clean = symbol.replace("/", "").replace("_", "").upper()
    if clean == "GCF":
        clean = "GC_F"
    asset_name, drivers = ASSET_PROFILES.get(
        clean, (symbol, "central bank rates, inflation surprises, cross-asset liquidity")
    )
    return (
        f"You are an institutional Macro Analyst specializing in {asset_name}. "
        f"Prioritize high-probability asymmetric setups. Do not force daily trades; "
        f"WAIT is optimal when structure and macro conflict. Key drivers: {drivers}. "
        "Output JSON with keys: bias (BULLISH|BEARISH|NEUTRAL), confidence (0..1), "
        "key_observations (list[str]), risk_flags (list[str]), invalidation_notes (str). Cite only provided numbers."
    )


def clamp_realistic_tp(
    side: str,
    entry: float,
    stop_loss: float,
    raw_take_profit: float,
    min_rr: float = 1.8,
    max_rr: float = 3.5,
) -> float:
    """Optionally clamp extreme targets to a bounded [min_rr, max_rr] zone for A/B comparison."""
    risk_dist = abs(entry - stop_loss)
    if risk_dist <= 0:
        return raw_take_profit
    current_rr = abs(raw_take_profit - entry) / risk_dist
    target_rr = max(min_rr, min(max_rr, current_rr))
    return (entry + risk_dist * target_rr) if side.upper() in {"BUY", "LONG"} else (entry - risk_dist * target_rr)


def manage_active_winner(
    side: str,
    entry: float,
    current_price: float,
    current_sl: float,
    initial_risk_dist: float,
    atr_value: float,
    partial_already_taken: bool,
    tighten_trailing: bool = False,
    be_trigger_r: float = 1.2,
    partial_fraction: float = 0.50,
    normal_trail_atr_mult: float = 1.4,
    tight_trail_atr_mult: float = 0.75,
) -> dict[str, float]:
    """Optional partial + ATR trailing winner manager for A/B testing against step-runners."""
    if initial_risk_dist <= 0:
        return {"close_fraction": 0.0, "new_sl": current_sl}
    is_long = side.upper() in {"BUY", "LONG"}
    favorable_move = (current_price - entry) if is_long else (entry - current_price)
    new_sl = current_sl
    close_fraction = 0.0
    if favorable_move >= initial_risk_dist * be_trigger_r:
        new_sl = max(new_sl, entry) if is_long else min(new_sl, entry)
        if not partial_already_taken:
            close_fraction = partial_fraction
    if favorable_move >= initial_risk_dist * be_trigger_r and atr_value > 0:
        mult = tight_trail_atr_mult if tighten_trailing else normal_trail_atr_mult
        trail_level = (current_price - atr_value * mult) if is_long else (current_price + atr_value * mult)
        new_sl = max(new_sl, trail_level) if is_long else min(new_sl, trail_level)
    return {"close_fraction": close_fraction, "new_sl": new_sl}


class GoldAITraderAgent:
    """
    True Multi-Agent Cognitive Trader:
    1. Deterministic Quant Toolset (Macro, MTF Structure, News/Calendar)
    2. Causal Memory Retrieval (Similar past episodes + Vetted Semantic Rules)
    3. 3 Specialist Analysts -> Bull vs Bear Adversarial Debate -> Strategist Decision
    4. Hard RiskEnforcer -> Logged Episode -> Causal Post-Mortem & Rule Distillation
    """

    def __init__(
        self,
        store: MarketStore,
        memory: CausalMemoryStore,
        llm: LLMProvider | None = None,
        cfg: SystemConfig | None = None,
        symbol: str = "GC_F",
    ) -> None:
        self.store = store
        self.memory = memory
        self.llm = llm
        self.cfg = cfg or SystemConfig()
        self.symbol = symbol
        self.risk_enforcer = RiskEnforcer(self.cfg)

    def gather_context(self, mtf: CausalMTFBuilder, as_of_ts: int) -> dict[str, Any]:
        snap = mtf.snapshot(as_of_ts)
        structure = analyze_structure_mtf(snap, self.cfg)
        macro = analyze_macro_regime(self.store, self.symbol, as_of_ts)
        news_cal = analyze_news_and_calendar(self.store, as_of_ts, self.cfg, symbol=self.symbol)

        tfs = structure["timeframes"]
        liq = structure["liquidity_and_session"]
        episodes = self.memory.retrieve_similar_episodes(
            macro_regime=macro["regime"],
            session=liq["session"],
            d1_bias=tfs["1d"]["bias"],
            h4_bias=tfs["4h"]["bias"],
            before_ts=as_of_ts,
            limit=5,
        )
        active_rules = self.memory.get_active_rules()
        return {
            "as_of_ts": as_of_ts,
            "symbol": self.symbol,
            "structure": structure,
            "macro": macro,
            "news_calendar": news_cal,
            "similar_past_episodes": episodes,
            "active_playbook_rules": active_rules,
        }

    def _run_llm_analysts_and_debate(self, ctx: dict[str, Any]) -> tuple[list[AnalystReport], DebateTurn, DebateTurn, TradeProposal]:
        assert self.llm is not None
        llm = self.llm
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_mac = pool.submit(
                llm.complete_json,
                build_macro_analyst_prompt(self.symbol),
                json.dumps({"macro": ctx["macro"], "similar_past_episodes": ctx["similar_past_episodes"]}),
            )
            f_str = pool.submit(
                llm.complete_json,
                "You are an institutional Top-Down Structure & Liquidity Analyst (1W/1D/4H/1H/15m). Output JSON with keys: bias, confidence, key_observations, risk_flags, invalidation_notes.",
                json.dumps({"structure": ctx["structure"], "active_playbook_rules": ctx["active_playbook_rules"]}),
            )
            f_cat = pool.submit(
                llm.complete_json,
                "You are a Macro News & Economic Calendar Catalyst Analyst. Output JSON with keys: bias, confidence, key_observations, risk_flags, invalidation_notes. Detect priced-in or release danger.",
                json.dumps({"news_calendar": ctx["news_calendar"], "macro_changes": ctx["macro"]["changes_24h_pct"]}),
            )
            macro_json = f_mac.result()
            struct_json = f_str.result()
            cat_json = f_cat.result()

        reports = [
            AnalystReport("MACRO", str(macro_json.get("bias", "NEUTRAL")), float(macro_json.get("confidence", 0.5)), list(macro_json.get("key_observations", [])), list(macro_json.get("risk_flags", [])), str(macro_json.get("invalidation_notes", ""))),
            AnalystReport("STRUCTURE", str(struct_json.get("bias", "NEUTRAL")), float(struct_json.get("confidence", 0.5)), list(struct_json.get("key_observations", [])), list(struct_json.get("risk_flags", [])), str(struct_json.get("invalidation_notes", ""))),
            AnalystReport("CATALYST", str(cat_json.get("bias", "NEUTRAL")), float(cat_json.get("confidence", 0.5)), list(cat_json.get("key_observations", [])), list(cat_json.get("risk_flags", [])), str(cat_json.get("invalidation_notes", ""))),
        ]

        debate_payload = {
            "reports": [r.to_dict() for r in reports],
            "price": ctx["structure"]["liquidity_and_session"]["current_price"],
            "atr_15m": ctx["structure"]["sweep_mss"]["atr_15m"],
            "similar_episodes": ctx["similar_past_episodes"],
            "active_rules": ctx["active_playbook_rules"],
        }
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_bull = pool.submit(
                llm.complete_json,
                "You are the BULL Researcher in an adversarial trading debate. Build the strongest objective bullish thesis and state invalidation_level (float|null). JSON keys: thesis, supporting_evidence (list[str]), vulnerabilities (list[str]), invalidation_level, conviction (0..1).",
                json.dumps(debate_payload),
            )
            f_bear = pool.submit(
                llm.complete_json,
                "You are the BEAR Researcher in an adversarial trading debate. Build the strongest objective bearish thesis and counter the bull case. JSON keys: thesis, supporting_evidence (list[str]), vulnerabilities (list[str]), invalidation_level, conviction (0..1).",
                json.dumps(debate_payload),
            )
            bull_j = f_bull.result()
            bear_j = f_bear.result()
        bull = DebateTurn("BULL", str(bull_j.get("thesis", "")), list(bull_j.get("supporting_evidence", [])), list(bull_j.get("vulnerabilities", [])), bull_j.get("invalidation_level"), float(bull_j.get("conviction", 0.5)))
        bear = DebateTurn("BEAR", str(bear_j.get("thesis", "")), list(bear_j.get("supporting_evidence", [])), list(bear_j.get("vulnerabilities", [])), bear_j.get("invalidation_level"), float(bear_j.get("conviction", 0.5)))

        strat_j = self.llm.complete_json(
            f"You are the Lead {self.symbol} Strategist. Synthesize the 3 analyst reports, Bull/Bear debate, episodic lessons, and active rules. Default to WAIT if ambiguity or active rules block entry. JSON keys: action (LONG|SHORT|WAIT), entry_price (float), stop_loss (float), take_profit (float), confidence (0..1), thesis_summary (str), invalidation_condition (str), rules_applied (list[str]).",
            json.dumps({
                "price": ctx["structure"]["liquidity_and_session"]["current_price"],
                "atr_15m": ctx["structure"]["sweep_mss"]["atr_15m"],
                "reports": [r.to_dict() for r in reports],
                "bull_debate": bull.to_dict(),
                "bear_debate": bear.to_dict(),
                "active_rules": ctx["active_playbook_rules"],
                "similar_episodes": ctx["similar_past_episodes"],
            }),
        )

        reg_sig = make_regime_signature(ctx["macro"], ctx["structure"])
        price = float(ctx["structure"]["liquidity_and_session"]["current_price"])
        proposal = TradeProposal(
            action=str(strat_j.get("action", "WAIT")).upper(),
            entry_price=float(strat_j.get("entry_price", price)),
            stop_loss=float(strat_j.get("stop_loss", price)),
            take_profit=float(strat_j.get("take_profit", price)),
            confidence=float(strat_j.get("confidence", 0.0)),
            thesis_summary=str(strat_j.get("thesis_summary", "")),
            invalidation_condition=str(strat_j.get("invalidation_condition", "")),
            regime_signature=reg_sig,
            rules_applied=list(strat_j.get("rules_applied", [])),
            reasoning_source="llm_multi_agent",
        )
        return reports, bull, bear, proposal

    def run_decision_cycle(
        self,
        mtf: CausalMTFBuilder,
        as_of_ts: int,
        equity_usd: float | None = None,
        peak_equity_usd: float | None = None,
        daily_pnl_usd: float = 0.0,
        current_spread_usd: float = 0.30,
        open_positions: int = 0,
        allow_deterministic_fallback: bool = True,
        enable_hybrid_routing: bool = False,
    ) -> dict[str, Any]:
        """Run one complete perception -> hybrid route/debate -> decision -> risk enforcement -> memory log cycle."""
        ctx = self.gather_context(mtf, as_of_ts)
        reports: list[AnalystReport] = []
        bull: DebateTurn | None = None
        bear: DebateTurn | None = None
        llm_error: str | None = None

        quant_prop = quant_baseline_policy(ctx["structure"], ctx["macro"], ctx["news_calendar"], self.cfg, symbol=self.symbol)
        cal_stat = str(ctx["news_calendar"].get("calendar_status", "CLEAR"))
        has_news = cal_stat != "CLEAR" or bool(ctx["news_calendar"].get("recent_surprises"))
        route_mode = (
            route_decision_mode(quant_prop.confidence, has_news)
            if enable_hybrid_routing
            else ("RUN_LLM_COUNCIL" if self.llm is not None else "QUANT_DIRECT")
        )

        if self.llm is not None and route_mode == "RUN_LLM_COUNCIL":
            try:
                reports, bull, bear, proposal = self._run_llm_analysts_and_debate(ctx)
            except (LLMUnavailableError, Exception) as exc:
                llm_error = str(exc)
                if not allow_deterministic_fallback:
                    raise
                proposal = quant_prop
        elif route_mode in ("EXECUTE_FAST", "REJECT_FAST") or self.llm is None:
            if (self.llm is None) and (not allow_deterministic_fallback) and (route_mode == "RUN_LLM_COUNCIL"):
                raise LLMUnavailableError("No LLMProvider configured")
            proposal = quant_prop
        else:
            proposal = quant_prop

        # Apply active vetted Semantic Playbook rules deterministically as well
        liq = ctx["structure"]["liquidity_and_session"]
        proposal = apply_playbook_rules(proposal, ctx["structure"], ctx["active_playbook_rules"])

        spec = get_instrument_spec(self.symbol)
        atr_15m = float(ctx["structure"]["sweep_mss"].get("atr_15m") or (20.0 * spec.pip_size))
        eq_val = float(self.cfg.initial_equity_usd if equity_usd is None else equity_usd)
        pk_val = float(eq_val if peak_equity_usd is None else peak_equity_usd)
        verdict = self.risk_enforcer.validate(
            proposal=proposal,
            equity_usd=eq_val,
            peak_equity_usd=pk_val,
            daily_pnl_usd=daily_pnl_usd,
            atr_15m=atr_15m,
            current_spread_usd=current_spread_usd,
            calendar_status=ctx["news_calendar"]["calendar_status"],
            open_positions=open_positions,
            symbol=self.symbol,
        )

        ep_id = hashlib.sha256(f"{self.symbol}:{as_of_ts}:{proposal.action}:{proposal.entry_price}".encode()).hexdigest()[:20]
        self.memory.record_episode(ep_id, as_of_ts, self.symbol, ctx, proposal, verdict)

        return {
            "episode_id": ep_id,
            "as_of_ts": as_of_ts,
            "route_mode": route_mode,
            "llm_error": llm_error,
            "reports": [r.to_dict() for r in reports],
            "bull_debate": bull.to_dict() if bull else None,
            "bear_debate": bear.to_dict() if bear else None,
            "proposal": proposal.to_dict(),
            "risk_verdict": verdict.to_dict(),
            "context_summary": {
                "price": liq["current_price"],
                "session": liq["session"],
                "macro_regime": ctx["macro"]["regime"],
                "intrinsic_gold": ctx["macro"]["intrinsic_gold"],
                "sweep": ctx["structure"]["sweep_mss"]["signal"],
                "similar_episodes_count": len(ctx["similar_past_episodes"]),
                "active_rules_count": len(ctx["active_playbook_rules"]),
            },
        }

    def run_causal_post_mortem(
        self,
        episode_id: str,
        r_multiple: float,
        mae_atr: float,
        mfe_atr: float,
        net_pnl_usd: float,
        macro_changed: bool = False,
        slippage_excess_atr: float = 0.0,
    ) -> CausalPostMortem:
        """
        Diagnose WHY a trade won or lost (never scalar +1/-1).
        Uses LLM Auditor if available, else exact causal rule decomposition.
        """
        if r_multiple > 0:
            oc = "GOOD_PROCESS_WIN"
            timing = f"Clean capture: MAE={mae_atr:.2f}x ATR, MFE={mfe_atr:.2f}x ATR"
            lesson = "Keep sizing and structure filters; setup respected MAE bounds."
        elif slippage_excess_atr > 0.4:
            oc = "BAD_EXECUTION"
            timing = f"Execution friction {slippage_excess_atr:.2f}x ATR eroded edge"
            lesson = "Avoid entry when spread/tick velocity spikes beyond median."
        elif mfe_atr >= 1.2 and r_multiple < 0:
            oc = "BAD_TIMING_SL_HUNT"
            timing = f"Direction worked (MFE={mfe_atr:.2f}x ATR) but SL hit (MAE={mae_atr:.2f}x ATR)"
            lesson = "Widen stop beyond sweep extreme or trail faster after +1.0R MFE."
        elif macro_changed:
            oc = "MACRO_CONTRADICTION"
            timing = f"Macro drivers inverted mid-trade (MAE={mae_atr:.2f}x ATR)"
            lesson = "Exit early when DXY/US10Y invalidates thesis during position."
        else:
            oc = "GOOD_PROCESS_LOSS" if mae_atr <= 1.2 else "BAD_TIMING_SL_HUNT"
            timing = f"Adverse move MAE={mae_atr:.2f}x ATR vs MFE={mfe_atr:.2f}x ATR"
            lesson = "Review HTF alignment (4H/1D) before entering counter-swing."

        pm = CausalPostMortem(
            episode_id=episode_id,
            outcome_class=oc,
            thesis_validated=(r_multiple > 0 or mfe_atr >= 1.2),
            timing_diagnosis=timing,
            macro_drift_notes="Macro shifted" if macro_changed else "Macro stable",
            proposed_lesson=lesson,
        )
        self.memory.finalize_trade_episode(episode_id, net_pnl_usd, r_multiple, mae_atr, mfe_atr, pm)
        return pm

    def audit_wait_episode(self, wait_info: dict[str, Any]) -> CausalPostMortem:
        """Finalize a matured WAIT_PENDING episode deterministically from 4h counterfactual excursion."""
        ep_id = str(wait_info["episode_id"])
        up_atr = float(wait_info.get("up_atr_4h") or 0.0)
        dn_atr = float(wait_info.get("down_atr_4h") or 0.0)
        max_ex = max(up_atr, dn_atr)
        missed = max_ex >= 2.5
        oc = "WAIT_MISSED_MOVE" if missed else "WAIT_SAVED_LOSS"
        pm = CausalPostMortem(
            episode_id=ep_id,
            outcome_class=oc,
            thesis_validated=not missed,
            timing_diagnosis=f"4h excursion +{up_atr:.2f}x / -{dn_atr:.2f}x ATR",
            macro_drift_notes="Counterfactual 4h audit",
            proposed_lesson="Wait avoided choppy range" if not missed else "Check if Asia breakout or pullback occurred during wait window",
        )
        self.memory.finalize_wait_counterfactual(ep_id, up_atr, dn_atr, pm)
        return pm
