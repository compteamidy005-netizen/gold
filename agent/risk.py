"""Hard-coded RiskEnforcer: mathematical invariants no LLM agent can override."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

from ..config import (
    InstrumentSpec,
    LossBreathingConfig,
    ProfitLockConfig,
    RiskInvariants,
    SystemConfig,
    compute_dynamic_leverage,
    compute_dynamic_risk_pct,
    default_quote_usd_rate,
    get_instrument_spec,
    make_crypto_instrument_spec,
)
from .schemas import RiskVerdict, TradeProposal


def classify_entry_execution(
    proposal_entry: float,
    spot_price: float,
    atr: float,
    max_market_drift_atr: float = 0.35,
    max_pending_drift_atr: float = 2.00,
) -> tuple[bool, str, str]:
    """Guard against LLM entry price hallucination and route pullbacks to PENDING LIMIT."""
    if atr <= 0 or spot_price <= 0:
        return False, "REJECT", "ATR ou prix spot invalide"
    drift_atr = abs(proposal_entry - spot_price) / atr
    if drift_atr <= max_market_drift_atr:
        return True, "MARKET", f"Dérive acceptable ({drift_atr:.2f} ATR)"
    if drift_atr <= max_pending_drift_atr:
        return True, "PENDING", f"Prix décalé ({drift_atr:.2f} ATR) -> routage ordre limite"
    return False, "REJECT", f"Hallucination de prix suspectée ({drift_atr:.2f} ATR > {max_pending_drift_atr})"


class RiskEnforcer:
    """Enforces account survival invariants before any trade proposal reaches execution."""

    def __init__(self, cfg: SystemConfig | None = None) -> None:
        self.cfg = cfg or SystemConfig()
        self.inv: RiskInvariants = self.cfg.risk

    def validate(
        self,
        proposal: TradeProposal,
        equity_usd: float,
        peak_equity_usd: float,
        daily_pnl_usd: float,
        atr_15m: float,
        current_spread_usd: float,
        calendar_status: str,
        open_positions: int = 0,
        symbol: str = "GC_F",
        quote_usd_rate: float | None = None,
        risk_multiplier: float = 1.0,
        equity_tier_usd: float | None = None,
    ) -> RiskVerdict:
        reasons: list[str] = []
        spec = get_instrument_spec(symbol)
        is_forex = spec.asset_class == "FOREX"
        is_crypto = spec.asset_class == "CRYPTO"
        entry = float(proposal.entry_price)
        if is_crypto and entry > 0:
            spec = make_crypto_instrument_spec(symbol, ref_price=entry)
        min_tp_req = spec.min_tp_move if (is_forex or is_crypto) else self.inv.min_tp_move_usd
        max_spread_req = spec.max_allowed_spread if (is_forex or is_crypto) else self.inv.max_allowed_spread_usd
        base_slip = spec.base_slippage if (is_forex or is_crypto) else self.cfg.costs.base_slippage_usd
        min_unit = spec.min_unit if (is_forex or is_crypto) else self.inv.min_lot_oz

        if proposal.action == "WAIT":
            return RiskVerdict(approved=False, size_oz=0.0, risk_usd=0.0, risk_pct=0.0, reward_to_risk=0.0, rejection_reasons=["PROPOSAL_IS_WAIT"])

        if equity_usd <= 0:
            reasons.append("NON_POSITIVE_EQUITY")
        if open_positions >= self.inv.max_open_positions:
            reasons.append("MAX_OPEN_POSITIONS_REACHED")

        # Drawdown circuit breakers + progressive Equity Curve Scaling
        total_dd = ((peak_equity_usd - equity_usd) / peak_equity_usd) if peak_equity_usd > 0 else 0.0
        if total_dd >= self.inv.max_total_drawdown_pct:
            reasons.append(f"TOTAL_DRAWDOWN_LIMIT_HIT ({total_dd:.2%})")
        elif total_dd >= self.inv.equity_pause_dd_pct:
            reasons.append(f"EQUITY_CURVE_PAUSE_{int(self.inv.equity_pause_dd_pct * 100)}PCT ({total_dd:.2%})")

        daily_loss_pct = (-daily_pnl_usd / equity_usd) if (equity_usd > 0 and daily_pnl_usd < 0) else 0.0
        if daily_loss_pct >= self.inv.max_daily_loss_pct:
            reasons.append(f"DAILY_LOSS_KILLSWITCH ({daily_loss_pct:.2%})")

        # News & spread guards
        if calendar_status in ("PRE_NEWS_BLACKOUT", "IN_RELEASE_SPIKE"):
            reasons.append(f"NEWS_BLACKOUT ({calendar_status})")
        if current_spread_usd > max_spread_req:
            reasons.append(f"ABNORMAL_SPREAD ({current_spread_usd:.5f} > {max_spread_req:.5f})")

        # Directional geometry check
        entry = proposal.entry_price
        sl = proposal.stop_loss
        tp = proposal.take_profit
        if proposal.action == "LONG":
            if not (sl < entry < tp):
                reasons.append("INVALID_LONG_GEOMETRY")
        elif proposal.action == "SHORT":
            if not (tp < entry < sl):
                reasons.append("INVALID_SHORT_GEOMETRY")
        else:
            reasons.append(f"UNKNOWN_ACTION ({proposal.action})")

        stop_dist = abs(entry - sl)
        reward_dist = abs(tp - entry)
        rr = (reward_dist / stop_dist) if stop_dist > 1e-9 else 0.0

        if rr < self.inv.min_reward_to_risk:
            reasons.append(f"RR_TOO_LOW ({rr:.2f} < {self.inv.min_reward_to_risk:.2f})")

        if reward_dist < min_tp_req:
            if is_crypto and entry > 0:
                pct_got = reward_dist / entry * 100.0
                pct_req = min_tp_req / entry * 100.0
                reasons.append(f"TARGET_TOO_SMALL_NO_SCALP ({pct_got:.2f}% < {pct_req:.2f}%)")
            else:
                pips_got = reward_dist / spec.pip_size
                pips_req = min_tp_req / spec.pip_size
                reasons.append(f"TARGET_TOO_SMALL_NO_SCALP ({pips_got:.1f}p < {pips_req:.1f}p)")

        if proposal.confidence < self.inv.min_confidence:
            reasons.append(f"LOW_CONFIDENCE ({proposal.confidence:.2f} < {self.inv.min_confidence:.2f})")

        if is_crypto:
            friction_floor = entry * 0.0005 if entry > 0 else 0.0001
        elif is_forex:
            friction_floor = spec.pip_size * 0.5
        else:
            friction_floor = 0.05
        min_friction_stop = self.inv.min_stop_friction_mult * max(friction_floor, current_spread_usd + base_slip)
        if stop_dist < min_friction_stop:
            reasons.append(f"STOP_EATEN_BY_FRICTION ({stop_dist:.5f} < {min_friction_stop:.5f})")

        if atr_15m > 0:
            atr_mult = stop_dist / atr_15m
            if atr_mult < self.inv.min_atr_stop_mult:
                reasons.append(f"STOP_INSIDE_NOISE ({atr_mult:.2f}x ATR < {self.inv.min_atr_stop_mult}x)")
            elif atr_mult > self.inv.max_atr_stop_mult:
                reasons.append(f"STOP_TOO_WIDE ({atr_mult:.2f}x ATR > {self.inv.max_atr_stop_mult}x)")

        if reasons or stop_dist <= 1e-9:
            return RiskVerdict(
                approved=False,
                size_oz=0.0,
                risk_usd=0.0,
                risk_pct=0.0,
                reward_to_risk=round(rr, 3),
                rejection_reasons=reasons or ["ZERO_STOP_DISTANCE"],
            )

        # Conviction-scaled dynamic risk + Equity Curve Scaling + optional Ratchet tier & multiplier
        risk_pct = compute_dynamic_risk_pct(proposal.confidence, total_dd, self.inv)
        if self.cfg.loss_breathing.enable_confidence_sizing:
            risk_pct *= confidence_risk_multiplier(proposal.confidence, in_drawdown=(total_dd >= 0.04))
        risk_pct = min(0.06, risk_pct * max(0.0, float(risk_multiplier)))
        ref_eq = float(equity_tier_usd) if (equity_tier_usd and equity_tier_usd > 0) else equity_usd
        risk_usd = min(ref_eq, equity_usd) * risk_pct if equity_tier_usd else (equity_usd * risk_pct)
        if self.cfg.loss_breathing.use_dynamic_pct_limits:
            cap_usd = max(self.cfg.loss_breathing.max_risk_per_trade_usd, equity_usd * self.cfg.loss_breathing.max_risk_per_trade_pct_cap)
            risk_usd = min(risk_usd, cap_usd)
        if spec.quote_in_usd:
            risk_per_unit = stop_dist
            notional_per_unit = entry if entry > 0 else 1.0
        elif spec.base_is_usd:
            risk_per_unit = (stop_dist / entry) if entry > 0 else stop_dist
            notional_per_unit = 1.0
        else:
            q_rate = float(quote_usd_rate) if (quote_usd_rate and quote_usd_rate > 0) else default_quote_usd_rate(symbol)
            risk_per_unit = stop_dist * q_rate
            notional_per_unit = (entry * q_rate) if entry > 0 else 1.0

        raw_size = risk_usd / max(1e-9, risk_per_unit)
        eff_lev_cap = compute_dynamic_leverage(proposal.confidence, total_dd, self.inv)
        max_size_by_lev = (equity_usd * eff_lev_cap / notional_per_unit) if notional_per_unit > 0 else raw_size
        if is_forex or is_crypto:
            size_units = math.floor(min(raw_size, max_size_by_lev) / spec.unit_step) * spec.unit_step
        else:
            size_units = math.floor(min(raw_size, max_size_by_lev) * 100_000.0) / 100_000.0

        if size_units < min_unit:
            return RiskVerdict(
                approved=False,
                size_oz=0.0,
                risk_usd=0.0,
                risk_pct=0.0,
                reward_to_risk=round(rr, 3),
                rejection_reasons=[f"SIZE_BELOW_MIN_LOT ({size_units:.6f} < {min_unit})"],
            )

        actual_risk_usd = size_units * risk_per_unit
        actual_risk_pct = (actual_risk_usd / equity_usd) if equity_usd > 0 else 0.0
        actual_lev = (size_units * notional_per_unit / equity_usd) if equity_usd > 0 else 0.0

        return RiskVerdict(
            approved=True,
            size_oz=size_units,
            risk_usd=round(actual_risk_usd, 4),
            risk_pct=round(actual_risk_pct, 4),
            reward_to_risk=round(rr, 3),
            rejection_reasons=[],
            effective_leverage=round(actual_lev, 2),
        )


@dataclass
class PeriodGuardDecision:
    """Day + ISO-week profit-lock and loss-breathing decision (never hard-cuts winners)."""

    can_open_new_trade: bool
    should_flatten_all: bool
    tighten_trailing_stop: bool = False
    risk_multiplier: float = 1.0
    min_confidence_override: Optional[float] = None
    reason: str = "OK"


def extract_currency_exposure(symbol: str, side: str) -> dict[str, int]:
    """Decompose an instrument & direction into base/quote directional currency exposure."""
    clean = symbol.replace("/", "").replace("_", "").upper()
    if clean in {"GCF", "XAU", "PAXGUSDT", "XAUUSD"}:
        base, quote = "XAU", "USD"
    elif len(clean) >= 6:
        base, quote = clean[:3], clean[3:6]
    else:
        return {}
    direction = 1 if side.upper() in {"BUY", "LONG"} else -1
    return {base: direction, quote: -direction}


class AdaptivePeriodGuard:
    """Manages daily + ISO-weekly profit locks and loss breathing without cutting active winners."""

    def __init__(self, profit_cfg: ProfitLockConfig, loss_cfg: LossBreathingConfig) -> None:
        self.profit_cfg = profit_cfg
        self.loss_cfg = loss_cfg
        self.peak_weekly_pnl_usd: float = 0.0
        self.cooldown_until: Optional[datetime] = None

    def reset_day(self) -> None:
        self.cooldown_until = None

    def reset_week(self) -> None:
        self.peak_weekly_pnl_usd = 0.0
        self.cooldown_until = None

    def on_trade_closed(self, pnl_usd: float, consecutive_losses_today: int, now_utc: datetime) -> Optional[datetime]:
        if (
            pnl_usd < 0
            and self.loss_cfg.cooldown_minutes > 0
            and consecutive_losses_today >= self.loss_cfg.cooldown_after_consec_losses
        ):
            self.cooldown_until = now_utc + timedelta(minutes=self.loss_cfg.cooldown_minutes)
            return self.cooldown_until
        return None

    def evaluate(
        self,
        now_utc: datetime,
        equity_start_of_day: float,
        equity_start_of_week: float,
        daily_realized_pnl_usd: float,
        weekly_realized_pnl_usd: float,
        unrealized_pnl_usd: float,
        trades_today: int,
    ) -> PeriodGuardDecision:
        daily_total = daily_realized_pnl_usd + unrealized_pnl_usd
        weekly_total = weekly_realized_pnl_usd + unrealized_pnl_usd

        if weekly_total > self.peak_weekly_pnl_usd:
            self.peak_weekly_pnl_usd = weekly_total

        day_eq = max(0.0, float(equity_start_of_day))
        week_eq = max(0.0, float(equity_start_of_week))
        if self.profit_cfg.use_dynamic_pct_limits:
            daily_hard_cap = max(self.profit_cfg.daily_hard_cap_usd, day_eq * self.profit_cfg.daily_hard_cap_pct)
            daily_soft_target = max(self.profit_cfg.daily_soft_target_usd, day_eq * self.profit_cfg.daily_soft_target_pct)
            daily_trail_trig = (
                max(self.profit_cfg.daily_runner_trail_trigger_usd, daily_soft_target * 1.10)
                if (self.profit_cfg.daily_runner_trail_trigger_usd > 0 or daily_soft_target > 0)
                else 0.0
            )
            weekly_soft_target = max(self.profit_cfg.weekly_soft_target_usd, week_eq * self.profit_cfg.weekly_soft_target_pct)
            weekly_hard_cap = max(self.profit_cfg.weekly_hard_cap_usd, week_eq * self.profit_cfg.weekly_hard_cap_pct)
            weekly_trail_trig = max(self.profit_cfg.weekly_trailing_trigger_usd, week_eq * self.profit_cfg.weekly_trailing_trigger_pct)
            weekly_trail_floor = max(self.profit_cfg.weekly_trailing_floor_usd, week_eq * self.profit_cfg.weekly_trailing_floor_pct)
        else:
            daily_hard_cap = self.profit_cfg.daily_hard_cap_usd
            daily_soft_target = self.profit_cfg.daily_soft_target_usd
            daily_trail_trig = self.profit_cfg.daily_runner_trail_trigger_usd
            weekly_soft_target = self.profit_cfg.weekly_soft_target_usd
            weekly_hard_cap = self.profit_cfg.weekly_hard_cap_usd
            weekly_trail_trig = self.profit_cfg.weekly_trailing_trigger_usd
            weekly_trail_floor = self.profit_cfg.weekly_trailing_floor_usd

        if self.profit_cfg.mode == "daily_strict" and daily_hard_cap > 0 and daily_total >= daily_hard_cap:
            return PeriodGuardDecision(
                can_open_new_trade=False,
                should_flatten_all=True,
                reason=f"DAILY_STRICT_CAP_HIT ({daily_total:+.2f} USD)",
            )

        if (
            self.profit_cfg.mode == "weekly_trailing"
            and self.peak_weekly_pnl_usd >= weekly_trail_trig
            and weekly_total <= weekly_trail_floor
        ):
            return PeriodGuardDecision(
                can_open_new_trade=False,
                should_flatten_all=True,
                reason=f"WEEKLY_TRAILING_FLOOR_LOCKED (peak {self.peak_weekly_pnl_usd:+.2f} USD -> {weekly_total:+.2f} USD)",
            )

        if self.profit_cfg.mode in {"weekly_runner", "weekly_trailing"}:
            if weekly_total >= weekly_hard_cap:
                if self.profit_cfg.never_hard_cut_winner and unrealized_pnl_usd > 0:
                    return PeriodGuardDecision(
                        can_open_new_trade=False,
                        should_flatten_all=False,
                        tighten_trailing_stop=True,
                        reason=f"WEEKLY_TARGET_TRAILING_RUNNER ({weekly_total:+.2f} USD)",
                    )
                return PeriodGuardDecision(
                    can_open_new_trade=False,
                    should_flatten_all=True,
                    reason=f"WEEKLY_HARD_CAP_HIT ({weekly_total:+.2f} USD)",
                )

            if weekly_realized_pnl_usd >= weekly_soft_target:
                return PeriodGuardDecision(
                    can_open_new_trade=False,
                    should_flatten_all=False,
                    tighten_trailing_stop=(unrealized_pnl_usd > 0),
                    reason=f"WEEKLY_SOFT_TARGET_REACHED ({weekly_realized_pnl_usd:+.2f} USD)",
                )

        if daily_soft_target > 0 and daily_realized_pnl_usd >= daily_soft_target:
            return PeriodGuardDecision(
                can_open_new_trade=False,
                should_flatten_all=False,
                tighten_trailing_stop=(unrealized_pnl_usd > 0),
                reason=f"DAILY_WIN_LOCKED_NO_NEW_ENTRIES ({daily_realized_pnl_usd:+.2f} USD)",
            )

        tighten_runner = daily_trail_trig > 0 and unrealized_pnl_usd > 0 and daily_total >= daily_trail_trig

        if self.loss_cfg.use_dynamic_pct_limits:
            daily_loss_limit = max(self.loss_cfg.emergency_daily_loss_usd, day_eq * self.loss_cfg.emergency_daily_loss_pct)
            weekly_loss_limit = max(self.loss_cfg.emergency_weekly_loss_usd, week_eq * self.loss_cfg.emergency_weekly_loss_pct)
            half_daily_trig = -max(abs(self.loss_cfg.halfrisk_daily_trigger_usd), day_eq * self.loss_cfg.halfrisk_daily_trigger_pct)
            half_weekly_trig = -max(abs(self.loss_cfg.halfrisk_weekly_trigger_usd), week_eq * self.loss_cfg.halfrisk_weekly_trigger_pct)
        else:
            daily_loss_limit = min(self.loss_cfg.emergency_daily_loss_usd, day_eq * self.loss_cfg.emergency_daily_loss_pct)
            weekly_loss_limit = min(self.loss_cfg.emergency_weekly_loss_usd, week_eq * self.loss_cfg.emergency_weekly_loss_pct)
            half_daily_trig = self.loss_cfg.halfrisk_daily_trigger_usd
            half_weekly_trig = self.loss_cfg.halfrisk_weekly_trigger_usd

        if daily_loss_limit > 0 and daily_total <= -daily_loss_limit:
            return PeriodGuardDecision(
                can_open_new_trade=False,
                should_flatten_all=True,
                reason=f"EMERGENCY_DAILY_LOSS ({daily_total:+.2f} USD <= -{daily_loss_limit:.2f} USD)",
            )

        if weekly_loss_limit > 0 and weekly_total <= -weekly_loss_limit:
            return PeriodGuardDecision(
                can_open_new_trade=False,
                should_flatten_all=True,
                reason=f"EMERGENCY_WEEKLY_LOSS ({weekly_total:+.2f} USD <= -{weekly_loss_limit:.2f} USD)",
            )

        if now_utc.hour in self.loss_cfg.block_rollover_utc_hours:
            return PeriodGuardDecision(
                can_open_new_trade=False,
                should_flatten_all=False,
                tighten_trailing_stop=tighten_runner,
                reason=f"ROLLOVER_SPREAD_FILTER ({now_utc.hour:02d}h UTC)",
            )

        if self.cooldown_until is not None and now_utc < self.cooldown_until:
            remaining_min = int((self.cooldown_until - now_utc).total_seconds() // 60) + 1
            return PeriodGuardDecision(
                can_open_new_trade=False,
                should_flatten_all=False,
                tighten_trailing_stop=tighten_runner,
                reason=f"COOLDOWN_ACTIVE ({remaining_min} min remaining)",
            )

        if trades_today >= self.loss_cfg.max_trades_per_day:
            return PeriodGuardDecision(
                can_open_new_trade=False,
                should_flatten_all=False,
                tighten_trailing_stop=tighten_runner,
                reason=f"MAX_TRADES_PER_DAY ({trades_today}/{self.loss_cfg.max_trades_per_day})",
            )

        risk_mult = 1.0
        min_conf = None
        notes: list[str] = []

        if self.loss_cfg.enable_dynamic_halfrisk and (
            daily_realized_pnl_usd <= half_daily_trig
            or weekly_realized_pnl_usd <= half_weekly_trig
        ):
            risk_mult = self.loss_cfg.halfrisk_multiplier
            notes.append(f"HALF_RISK({risk_mult:.2f}x)")

        if self.loss_cfg.enable_a_plus_filter_in_dd and daily_realized_pnl_usd <= self.loss_cfg.a_plus_trigger_pnl_usd:
            min_conf = self.loss_cfg.a_plus_min_confidence
            notes.append(f"A_PLUS_ONLY(>={min_conf:.2f})")

        if tighten_runner:
            notes.append("RUNNER_TRAIL_ACTIVE")

        return PeriodGuardDecision(
            can_open_new_trade=True,
            should_flatten_all=False,
            tighten_trailing_stop=tighten_runner,
            risk_multiplier=risk_mult,
            min_confidence_override=min_conf,
            reason="OK" if not notes else "OK_" + "_".join(notes),
        )

    def check_currency_exposure(
        self,
        new_symbol: str,
        new_side: str,
        open_positions: list[tuple[str, str]],
    ) -> tuple[bool, str]:
        """Limit directional exposure stacking on a single currency (e.g. USD)."""
        exposure: dict[str, int] = {}
        for sym, side in open_positions:
            for ccy, val in extract_currency_exposure(sym, side).items():
                exposure[ccy] = exposure.get(ccy, 0) + val

        for ccy, val in extract_currency_exposure(new_symbol, new_side).items():
            projected = exposure.get(ccy, 0) + val
            if abs(projected) > self.loss_cfg.max_net_currency_exposure:
                return (
                    False,
                    f"CORRELATED_EXPOSURE ({ccy} net={projected:+d}, max={self.loss_cfg.max_net_currency_exposure})",
                )
        return True, "OK"

    def compute_trade_risk_usd(
        self,
        current_equity: float,
        risk_per_trade_pct: float,
        decision: PeriodGuardDecision,
        effective_tier_usd: float | None = None,
    ) -> float:
        ref_eq = float(effective_tier_usd) if (effective_tier_usd and effective_tier_usd > 0) else float(current_equity)
        if self.loss_cfg.use_dynamic_pct_limits:
            cap_usd = max(self.loss_cfg.max_risk_per_trade_usd, ref_eq * self.loss_cfg.max_risk_per_trade_pct_cap)
        else:
            cap_usd = self.loss_cfg.max_risk_per_trade_usd
        base_risk = min(ref_eq * risk_per_trade_pct, cap_usd)
        return round(base_risk * decision.risk_multiplier, 4)


def confidence_risk_multiplier(confidence: float, in_drawdown: bool = False) -> float:
    """Scale risk up on A+ setups (outside drawdown) and down on B setups (Bloc 2)."""
    if confidence >= 0.85:
        return 1.00 if in_drawdown else 1.25
    if confidence >= 0.75:
        return 1.00
    if confidence >= 0.65:
        return 0.60
    return 0.0


def bounded_quarter_kelly_pct(
    win_rate: float,
    avg_win_r: float,
    avg_loss_r: float = 1.0,
    min_pct: float = 0.010,
    max_pct: float = 0.035,
) -> float:
    """Compute prudent 25% fractional Kelly risk fraction bounded in [min_pct, max_pct] (Bloc 2)."""
    if avg_win_r <= 0 or avg_loss_r <= 0 or not (0.0 < win_rate < 1.0):
        return min_pct
    payoff_ratio = avg_win_r / avg_loss_r
    kelly = win_rate - ((1.0 - win_rate) / payoff_ratio)
    quarter_kelly = 0.25 * max(0.0, kelly)
    return round(max(min_pct, min(max_pct, quarter_kelly)), 4)


def is_triple_swap_blocked(
    symbol: str,
    side: str,
    now_utc: datetime,
    rr: float,
) -> tuple[bool, str]:
    """Wednesday 19:30-22:00 UTC: block negative-swap direction unless R:R >= 3.0."""
    if now_utc.weekday() != 2:
        return False, "OK"
    minute_of_day = now_utc.hour * 60 + now_utc.minute
    if not (19 * 60 + 30 <= minute_of_day <= 22 * 60):
        return False, "OK"
    spec = get_instrument_spec(symbol)
    swap_rate = spec.long_swap_per_unit_day if side.upper() in {"BUY", "LONG"} else spec.short_swap_per_unit_day
    if swap_rate < 0 and rr < 3.0:
        return True, f"WEDNESDAY_TRIPLE_SWAP_NEGATIVE ({symbol} {side})"
    return False, "OK"


def passes_cost_to_stop_filter(
    symbol: str,
    stop_dist: float,
    current_spread: float,
    max_cost_ratio: float = 0.12,
) -> tuple[bool, float]:
    """Ensure round-trip spread + commission <= `max_cost_ratio` (12%) of stop distance."""
    if stop_dist <= 0:
        return False, 1.0
    if max_cost_ratio <= 0:
        return True, 0.0
    spec = get_instrument_spec(symbol)
    # Commission per unit in quote-price units
    comm_price = spec.commission_per_unit_usd * (155.0 if symbol.upper().endswith("JPY") else 1.0)
    total_cost_price = max(0.0, float(current_spread)) + comm_price
    ratio = total_cost_price / stop_dist
    return ratio <= max_cost_ratio, round(ratio, 4)


def compute_pearson_correlation(returns_a: list[float], returns_b: list[float]) -> float:
    """Compute Pearson return correlation over two aligned slices."""
    n = min(len(returns_a), len(returns_b))
    if n < 20:
        return 0.0
    xa = returns_a[-n:]
    xb = returns_b[-n:]
    ma = sum(xa) / n
    mb = sum(xb) / n
    num = sum((a - ma) * (b - mb) for a, b in zip(xa, xb))
    va = sum((a - ma) ** 2 for a in xa)
    vb = sum((b - mb) ** 2 for b in xb)
    den = math.sqrt(va * vb)
    return (num / den) if den > 1e-12 else 0.0


def check_dynamic_pair_correlation(
    new_symbol: str,
    new_side: str,
    new_returns_1h: list[float],
    open_positions: list[tuple[str, str, list[float]]],
) -> tuple[bool, float, str]:
    """
    Directional Pearson 20-day return correlation check:
    |signed_rho| < 0.55 -> allow 1.0x
    0.55 <= signed_rho < 0.75 -> allow 0.50x
    signed_rho >= 0.75 -> block
    """
    dir_new = 1.0 if new_side.upper() in {"BUY", "LONG"} else -1.0
    risk_mult = 1.0
    worst_rho = 0.0
    for sym, side, rets in open_positions:
        if sym == new_symbol:
            continue
        rho = compute_pearson_correlation(new_returns_1h, rets)
        dir_open = 1.0 if side.upper() in {"BUY", "LONG"} else -1.0
        signed_rho = rho * dir_new * dir_open
        if signed_rho >= 0.75:
            return False, 0.0, f"PEARSON_CORR_BLOCK ({new_symbol}/{sym} rho={signed_rho:+.2f})"
        if signed_rho >= 0.55:
            risk_mult = min(risk_mult, 0.50)
            worst_rho = max(worst_rho, signed_rho)
    note = f"PEARSON_HALF_RISK (rho={worst_rho:+.2f})" if risk_mult < 1.0 else "OK"
    return True, risk_mult, note


def evaluate_live_position_protection(
    symbol: str,
    direction: str,
    entry_fill: float,
    current_price: float,
    current_sl: float,
    initial_stop_loss: float,
    current_spread: float,
    cal_status: str = "CLEAR",
    recent_surprises: list[dict] | None = None,
    as_of_ts: int | None = None,
) -> dict:
    """
    Active tick/news position defense (institutional counterpart of liquidity/spread exits):
    - Close immediately (`LIQUIDITY_SPREAD_EXIT`) if spread spikes >= `max_allowed_spread` while open_r < 0.50R,
      or lock Break-Even (`SPREAD_PROTECT_BE`) if open_r >= 0.50R.
    - Close (`NEWS_REVERSAL_EXIT`) on fresh High-impact surprise strictly opposing position currency exposure
      while open_r < 0.80R, or tighten stop to +0.35R (`NEWS_LOCK_PROFIT`) if well in profit.
    """
    spec = get_instrument_spec(symbol)
    dec = spec.price_decimals
    init_risk = abs(float(entry_fill) - float(initial_stop_loss or current_sl))
    dir_sign = 1.0 if str(direction).upper() in {"BUY", "LONG"} else -1.0
    open_r = (
        ((float(current_price) - float(entry_fill)) * dir_sign / init_risk)
        if init_risk > 1e-12 and current_price > 0
        else 0.0
    )

    if current_spread > 0 and spec.max_allowed_spread > 0 and float(current_spread) >= spec.max_allowed_spread:
        if open_r < 0.50:
            return {
                "action": "CLOSE_NOW",
                "reason": "LIQUIDITY_SPREAD_EXIT",
                "new_sl": current_sl,
                "open_r": round(open_r, 3),
                "detail": f"spread={current_spread:.{dec}f} >= max={spec.max_allowed_spread:.{dec}f}",
            }
        be_sl = round(float(entry_fill) + dir_sign * 0.10 * init_risk, dec)
        mono_sl = max(float(current_sl), be_sl) if dir_sign > 0 else min(float(current_sl), be_sl)
        if mono_sl != float(current_sl):
            return {
                "action": "TIGHTEN_SL",
                "reason": "SPREAD_PROTECT_BE",
                "new_sl": mono_sl,
                "open_r": round(open_r, 3),
                "detail": f"spread={current_spread:.{dec}f} lock BE+0.1R",
            }

    exp = extract_currency_exposure(symbol, direction)
    now_s = int(as_of_ts or datetime.now(timezone.utc).timestamp())
    for s in recent_surprises or []:
        if str(s.get("impact") or "") != "High":
            continue
        ev_ts = int(s.get("ts_utc") or 0)
        if ev_ts > 0 and abs(now_s - ev_ts) > 1800:
            continue
        ccy = str(s.get("country") or "").upper()
        bias = str(s.get("surprise_bias") or "").upper()
        ccy_move = 0
        if ccy == "USD":
            ccy_move = 1 if "USD_BULLISH" in bias else (-1 if "USD_BEARISH" in bias else 0)
        elif ccy:
            ccy_move = 1 if f"{ccy}_BULLISH" in bias else (-1 if f"{ccy}_BEARISH" in bias else 0)
        adverse = (ccy in exp and exp[ccy] * ccy_move < 0) or (
            "XAU" in exp and (("GOLD_BEARISH" in bias and exp["XAU"] > 0) or ("GOLD_BULLISH" in bias and exp["XAU"] < 0))
        )
        if adverse:
            title = str(s.get("title") or "Macro")
            if open_r < 0.80:
                return {
                    "action": "CLOSE_NOW",
                    "reason": "NEWS_REVERSAL_EXIT",
                    "new_sl": current_sl,
                    "open_r": round(open_r, 3),
                    "detail": f"{ccy} {title}: {bias}",
                }
            lock_sl = round(float(entry_fill) + dir_sign * 0.35 * init_risk, dec)
            mono_sl = max(float(current_sl), lock_sl) if dir_sign > 0 else min(float(current_sl), lock_sl)
            if mono_sl != float(current_sl):
                return {
                    "action": "TIGHTEN_SL",
                    "reason": "NEWS_LOCK_PROFIT",
                    "new_sl": mono_sl,
                    "open_r": round(open_r, 3),
                    "detail": f"{ccy} {title}: lock +0.35R",
                }

    _ = cal_status
    return {"action": "HOLD", "reason": "OK", "new_sl": current_sl, "open_r": round(open_r, 3), "detail": ""}
