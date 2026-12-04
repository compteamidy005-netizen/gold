"""Configuration and physical market invariants for the Gold AI Trader system."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Literal, Sequence


BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"
DEFAULT_DB_PATH = STORAGE_DIR / "gold_trader.db"


class TradingSession(str, Enum):
    """Canonical GMT trading session identifiers shared across all modules."""

    ASIA = "ASIA"
    LONDON_OPEN = "LONDON_OPEN"
    LONDON_MID = "LONDON_MID"          # 10:00 - 13:00 GMT
    NYLON_KILLZONE = "NYLON_KILLZONE"  # 13:00 - 17:00 GMT
    NY_PM = "NY_PM"                    # 17:00 - 21:00 GMT
    ROLLOVER = "ROLLOVER"


@dataclass(frozen=True)
class TrailingConfig:
    """Unified trailing-stop thresholds shared by ExecutionSimulator and PaperBroker."""

    be_trigger_r: float = 1.2
    be_offset_r: float = 0.0
    lock_trigger_r: float = 2.0
    lock_profit_r: float = 0.75
    runner_tiers: tuple[tuple[float, float], ...] = ()


def compute_updated_stop_loss(
    side: str,
    entry_price: float,
    current_sl: float,
    initial_risk: float,
    favorable_close_price: float,
    be_buffer: float,
    cfg: TrailingConfig,
) -> float:
    """Compute monotonic (never widened) trailing stop-loss shared by backtest & paper."""
    if initial_risk <= 0:
        return current_sl
    direction = 1.0 if side.upper() == "LONG" else -1.0
    close_r = ((favorable_close_price - entry_price) * direction) / initial_risk
    candidate_sl = current_sl
    locked = False
    if cfg.runner_tiers:
        for trig_r, prof_r in sorted(cfg.runner_tiers, reverse=True):
            if close_r >= trig_r:
                candidate_sl = entry_price + (direction * prof_r * initial_risk)
                locked = True
                break
    if (not locked) and close_r >= cfg.lock_trigger_r:
        candidate_sl = entry_price + (direction * cfg.lock_profit_r * initial_risk)
    elif (not locked) and close_r >= cfg.be_trigger_r:
        offset = max(be_buffer, cfg.be_offset_r * initial_risk)
        candidate_sl = entry_price + (direction * offset)
    return max(current_sl, candidate_sl) if direction > 0 else min(current_sl, candidate_sl)


@dataclass(frozen=True)
class SessionWindowsGMT:
    """UTC/GMT institutional session boundaries for XAU/USD."""

    asia_start_hour: int = 0
    asia_end_hour: int = 7       # [00:00, 07:00) GMT
    london_open_start: int = 7   # Pre-London + London open [07:00, 10:00) GMT
    london_open_end: int = 10
    nylon_start_hour: int = 13   # London-NY overlap Killzone [13:00, 17:00) GMT
    nylon_end_hour: int = 17
    rollover_hour_gmt: int = 22  # Daily liquidity thin-out / swap rollover window


@dataclass(frozen=True)
class ExecutionCostModel:
    """Physical execution friction model for XAU/USD or futures/spot proxies."""

    base_half_spread_usd: float = 0.15       # ~$0.30 raw spread total
    rollover_spread_mult: float = 3.5        # Spread expansion at rollover / illiquid hours
    news_spread_mult: float = 4.0            # Spread expansion around red-folder news
    base_slippage_usd: float = 0.10          # Market impact / execution delay
    volatility_slippage_k: float = 0.04      # Extra slippage scaled by excess candle range/ATR
    commission_per_oz_round_trip: float = 0.07  # ~$7 per standard 100 oz lot round-trip
    long_overnight_swap_per_oz_day: float = -0.18
    short_overnight_swap_per_oz_day: float = 0.06
    triple_swap_weekday: int = 2             # Wednesday (0=Mon .. 2=Wed)


@dataclass(frozen=True)
class InstrumentSpec:
    """Physical contract, tick/pip precision, and friction specs per traded instrument."""

    symbol: str
    asset_class: str  # "FOREX" | "GOLD"
    price_decimals: int
    pip_size: float
    quote_in_usd: bool
    base_is_usd: bool
    min_tp_pips: float
    min_tp_move: float
    base_half_spread: float
    base_slippage: float
    max_allowed_spread: float
    min_unit: float
    unit_step: float
    commission_per_unit_usd: float
    long_swap_per_unit_day: float
    short_swap_per_unit_day: float
    swissquote_pair: str | None = None
    yahoo_symbol: str | None = None


INSTRUMENTS: dict[str, InstrumentSpec] = {
    "EURUSD": InstrumentSpec(
        symbol="EURUSD",
        asset_class="FOREX",
        price_decimals=5,
        pip_size=0.0001,
        quote_in_usd=True,
        base_is_usd=False,
        min_tp_pips=25.0,
        min_tp_move=0.0025,
        base_half_spread=0.00007,
        base_slippage=0.00003,
        max_allowed_spread=0.0008,
        min_unit=10.0,
        unit_step=1.0,
        commission_per_unit_usd=0.00007,
        long_swap_per_unit_day=-0.00005,
        short_swap_per_unit_day=0.00001,
        swissquote_pair="EUR/USD",
        yahoo_symbol="EURUSD=X",
    ),
    "USDJPY": InstrumentSpec(
        symbol="USDJPY",
        asset_class="FOREX",
        price_decimals=3,
        pip_size=0.01,
        quote_in_usd=False,
        base_is_usd=True,
        min_tp_pips=25.0,
        min_tp_move=0.25,
        base_half_spread=0.008,
        base_slippage=0.004,
        max_allowed_spread=0.08,
        min_unit=10.0,
        unit_step=1.0,
        commission_per_unit_usd=0.00007,
        long_swap_per_unit_day=0.00004,
        short_swap_per_unit_day=-0.00006,
        swissquote_pair="USD/JPY",
        yahoo_symbol="JPY=X",
    ),
    "GBPUSD": InstrumentSpec(
        symbol="GBPUSD",
        asset_class="FOREX",
        price_decimals=5,
        pip_size=0.0001,
        quote_in_usd=True,
        base_is_usd=False,
        min_tp_pips=25.0,
        min_tp_move=0.0025,
        base_half_spread=0.00009,
        base_slippage=0.00004,
        max_allowed_spread=0.0010,
        min_unit=10.0,
        unit_step=1.0,
        commission_per_unit_usd=0.00007,
        long_swap_per_unit_day=-0.00004,
        short_swap_per_unit_day=0.00001,
        swissquote_pair="GBP/USD",
        yahoo_symbol="GBPUSD=X",
    ),
    "EURGBP": InstrumentSpec(
        symbol="EURGBP",
        asset_class="FOREX",
        price_decimals=5,
        pip_size=0.0001,
        quote_in_usd=False,
        base_is_usd=False,
        min_tp_pips=18.0,
        min_tp_move=0.0018,
        base_half_spread=0.00006,
        base_slippage=0.00002,
        max_allowed_spread=0.0006,
        min_unit=10.0,
        unit_step=1.0,
        commission_per_unit_usd=0.00007,
        long_swap_per_unit_day=-0.00004,
        short_swap_per_unit_day=0.00001,
        swissquote_pair="EUR/GBP",
        yahoo_symbol="EURGBP=X",
    ),
    "EURJPY": InstrumentSpec(
        symbol="EURJPY",
        asset_class="FOREX",
        price_decimals=3,
        pip_size=0.01,
        quote_in_usd=False,
        base_is_usd=False,
        min_tp_pips=25.0,
        min_tp_move=0.25,
        base_half_spread=0.010,
        base_slippage=0.005,
        max_allowed_spread=0.10,
        min_unit=10.0,
        unit_step=1.0,
        commission_per_unit_usd=0.00007,
        long_swap_per_unit_day=0.00002,
        short_swap_per_unit_day=-0.00005,
        swissquote_pair="EUR/JPY",
        yahoo_symbol="EURJPY=X",
    ),
    "GBPJPY": InstrumentSpec(
        symbol="GBPJPY",
        asset_class="FOREX",
        price_decimals=3,
        pip_size=0.01,
        quote_in_usd=False,
        base_is_usd=False,
        min_tp_pips=25.0,
        min_tp_move=0.25,
        base_half_spread=0.014,
        base_slippage=0.006,
        max_allowed_spread=0.14,
        min_unit=10.0,
        unit_step=1.0,
        commission_per_unit_usd=0.00007,
        long_swap_per_unit_day=0.00003,
        short_swap_per_unit_day=-0.00006,
        swissquote_pair="GBP/JPY",
        yahoo_symbol="GBPJPY=X",
    ),
    "AUDUSD": InstrumentSpec(
        symbol="AUDUSD",
        asset_class="FOREX",
        price_decimals=5,
        pip_size=0.0001,
        quote_in_usd=True,
        base_is_usd=False,
        min_tp_pips=25.0,
        min_tp_move=0.0025,
        base_half_spread=0.00009,
        base_slippage=0.00004,
        max_allowed_spread=0.0010,
        min_unit=10.0,
        unit_step=1.0,
        commission_per_unit_usd=0.00007,
        long_swap_per_unit_day=-0.00004,
        short_swap_per_unit_day=0.00001,
        swissquote_pair="AUD/USD",
        yahoo_symbol="AUDUSD=X",
    ),
    "USDCAD": InstrumentSpec(
        symbol="USDCAD",
        asset_class="FOREX",
        price_decimals=5,
        pip_size=0.0001,
        quote_in_usd=False,
        base_is_usd=True,
        min_tp_pips=22.0,
        min_tp_move=0.0022,
        base_half_spread=0.00009,
        base_slippage=0.00004,
        max_allowed_spread=0.0009,
        min_unit=10.0,
        unit_step=1.0,
        commission_per_unit_usd=0.00007,
        long_swap_per_unit_day=0.00002,
        short_swap_per_unit_day=-0.00005,
        swissquote_pair="USD/CAD",
        yahoo_symbol="USDCAD=X",
    ),
    "USDCHF": InstrumentSpec(
        symbol="USDCHF",
        asset_class="FOREX",
        price_decimals=5,
        pip_size=0.0001,
        quote_in_usd=False,
        base_is_usd=True,
        min_tp_pips=20.0,
        min_tp_move=0.0020,
        base_half_spread=0.00008,
        base_slippage=0.00003,
        max_allowed_spread=0.0008,
        min_unit=10.0,
        unit_step=1.0,
        commission_per_unit_usd=0.00007,
        long_swap_per_unit_day=0.00003,
        short_swap_per_unit_day=-0.00006,
        swissquote_pair="USD/CHF",
        yahoo_symbol="USDCHF=X",
    ),
    "XAUUSD": InstrumentSpec(
        symbol="XAUUSD",
        asset_class="GOLD",
        price_decimals=2,
        pip_size=0.10,
        quote_in_usd=True,
        base_is_usd=False,
        min_tp_pips=100.0,
        min_tp_move=10.0,
        base_half_spread=0.15,
        base_slippage=0.10,
        max_allowed_spread=1.20,
        min_unit=0.0001,
        unit_step=0.00001,
        commission_per_unit_usd=0.07,
        long_swap_per_unit_day=-0.18,
        short_swap_per_unit_day=0.06,
        swissquote_pair="XAU/USD",
    ),
    "PAXGUSDT": InstrumentSpec(
        symbol="PAXGUSDT",
        asset_class="GOLD",
        price_decimals=2,
        pip_size=0.10,
        quote_in_usd=True,
        base_is_usd=False,
        min_tp_pips=100.0,
        min_tp_move=10.0,
        base_half_spread=0.15,
        base_slippage=0.10,
        max_allowed_spread=1.20,
        min_unit=0.0001,
        unit_step=0.00001,
        commission_per_unit_usd=0.07,
        long_swap_per_unit_day=-0.18,
        short_swap_per_unit_day=0.06,
    ),
    "GC_F": InstrumentSpec(
        symbol="GC_F",
        asset_class="GOLD",
        price_decimals=2,
        pip_size=0.10,
        quote_in_usd=True,
        base_is_usd=False,
        min_tp_pips=100.0,
        min_tp_move=10.0,
        base_half_spread=0.15,
        base_slippage=0.10,
        max_allowed_spread=1.20,
        min_unit=0.0001,
        unit_step=0.00001,
        commission_per_unit_usd=0.07,
        long_swap_per_unit_day=-0.18,
        short_swap_per_unit_day=0.06,
        yahoo_symbol="GC=F",
    ),
}


def make_crypto_instrument_spec(
    symbol: str,
    ref_price: float = 100.0,
    tick_size: float = 0.0,
    step_size: float = 0.0,
) -> InstrumentSpec:
    """Build realistic Binance USDT perpetual contract specs proportional to asset price."""
    sym = symbol.upper()
    px = max(1e-6, float(ref_price))
    if tick_size > 0:
        dec = max(0, min(8, len(f"{tick_size:.10f}".rstrip("0").split(".")[1]) if "." in f"{tick_size:.10f}".rstrip("0") else 0))
        pip_sz = tick_size * 10.0
    else:
        dec = 2 if px >= 100 else (4 if px >= 1.0 else (5 if px >= 0.05 else 8))
        pip_sz = 10.0 ** (-max(1, dec - 1))
    u_step = step_size if step_size > 0 else (0.001 if px >= 1000 else (0.01 if px >= 20 else (1.0 if px >= 0.1 else 10.0)))
    min_u = max(u_step, round(5.0 / px, max(0, len(f"{u_step:.8f}".rstrip("0").split(".")[1]) if "." in f"{u_step:.8f}".rstrip("0") else 0)))
    return InstrumentSpec(
        symbol=sym,
        asset_class="CRYPTO",
        price_decimals=dec,
        pip_size=pip_sz,
        quote_in_usd=True,
        base_is_usd=False,
        min_tp_pips=0.0,
        min_tp_move=px * 0.006,          # >= 0.60% target so 0.10% RT taker fees never dominate
        base_half_spread=px * 0.00015,   # 1.5 bps half-spread
        base_slippage=px * 0.00025,      # 2.5 bps slippage
        max_allowed_spread=px * 0.0025,  # 25 bps max spread
        min_unit=min_u,
        unit_step=u_step,
        commission_per_unit_usd=px * 0.0010,  # 0.10% round-trip Binance Futures taker fee
        long_swap_per_unit_day=0.0,
        short_swap_per_unit_day=0.0,
    )


def get_instrument_spec(symbol: str) -> InstrumentSpec:
    """Return physical contract specifications for a symbol (supports Forex, Gold, and *USDT crypto pairs)."""
    key = symbol.upper()
    if key in INSTRUMENTS:
        return INSTRUMENTS[key]
    if key.endswith("USDT"):
        return make_crypto_instrument_spec(key)
    return INSTRUMENTS["GC_F"]


def price_decimals(symbol: str) -> int:
    """Canonical display/rounding precision for a symbol."""
    return get_instrument_spec(symbol).price_decimals


def default_quote_usd_rate(symbol: str) -> float:
    """Fallback USD value of 1 quote currency unit when live quote cross rate is not supplied."""
    clean = symbol.replace("/", "").replace("_", "").upper()
    if clean.endswith("JPY"):
        return 1.0 / 155.0
    if clean.endswith("GBP"):
        return 1.27
    if clean.endswith("CHF"):
        return 1.12
    if clean.endswith("CAD"):
        return 0.72
    if clean.endswith("AUD"):
        return 0.66
    return 1.0


def compute_price_pnl_usd(
    symbol: str,
    direction: str,
    entry_fill: float,
    exit_fill: float,
    size_units: float,
    quote_usd_rate: float | None = None,
) -> float:
    """Convert raw price move into USD PnL (handles USDJPY, EURGBP, EURJPY/GBPJPY accurately)."""
    spec = get_instrument_spec(symbol)
    raw_diff = (exit_fill - entry_fill) if direction.upper() == "LONG" else (entry_fill - exit_fill)
    if spec.quote_in_usd:
        return raw_diff * size_units
    if spec.base_is_usd:
        return ((raw_diff * size_units) / exit_fill) if exit_fill > 0 else 0.0
    rate = float(quote_usd_rate) if (quote_usd_rate and quote_usd_rate > 0) else default_quote_usd_rate(symbol)
    return raw_diff * size_units * rate


@dataclass(frozen=True)
class RiskInvariants:
    """Hard-coded mathematical guardrails that no LLM agent can override."""

    max_risk_per_trade_pct: float = 0.01     # Default 1.0% (overridden up to 10% dynamic in forex_desk)
    min_risk_per_trade_pct: float = 0.025    # Floor risk for qualifying setups when dynamic_risk_enabled=True
    dynamic_risk_enabled: bool = False       # Variable risk scaled by setup quality/conviction
    max_daily_loss_pct: float = 0.025        # Daily drawdown kill-switch
    max_total_drawdown_pct: float = 0.10     # Total drawdown hard stop
    equity_pause_dd_pct: float = 0.08        # Equity curve pause threshold
    dd_scale_tier1_pct: float = 0.03         # First drawdown step-down
    dd_scale_tier2_pct: float = 0.06         # Second drawdown step-down
    min_atr_stop_mult: float = 0.8           # Reject ultra-tight stops inside market noise
    max_atr_stop_mult: float = 4.0           # Reject absurdly wide stops
    min_reward_to_risk: float = 2.0          # Asymmetric positive-expectancy R:R minimum (>= 2:1)
    min_tp_move_usd: float = 10.0            # Gold default 100 pips; Forex uses InstrumentSpec.min_tp_move
    min_confidence: float = 0.65             # Reject ambiguous/low-conviction entries
    max_leverage: float = 8.0                # Gold cap 8x; Forex desk uses 150x; Crypto 24/7 uses 15x
    dynamic_leverage_enabled: bool = False   # Scale effective leverage cap smoothly by confidence score
    min_leverage_mult: float = 0.35          # Floor leverage fraction at min_confidence (e.g. 0.35 * max_leverage)
    min_lot_oz: float = 0.0001               # Micro-lot precision floor
    min_stop_friction_mult: float = 4.0      # Stop must exceed 4x (spread + slippage)
    max_allowed_spread_usd: float = 1.20     # Reject entries during abnormal spread blowouts
    news_blackout_minutes_before: int = 15   # Post-news strategy: wait after release
    news_blackout_minutes_after: int = 5
    max_open_positions: int = 1


def _interpolate_conviction_curve(confidence: float, floor: float, peak: float, min_conf: float) -> float:
    """Shared smooth piecewise-linear conviction curve across [min_conf..0.90+]."""
    conf = min(1.0, max(min_conf, float(confidence)))
    mid_low = max(floor, peak * 0.55)
    mid_high = max(mid_low, peak * 0.90)
    if conf >= 0.90:
        return peak
    if conf >= 0.85:
        t = (conf - 0.85) / 0.05
        return min(peak, mid_high + t * (peak - mid_high))
    if conf >= 0.75:
        t = (conf - 0.75) / 0.10
        return mid_low + t * (mid_high - mid_low)
    span = max(1e-6, 0.75 - min_conf)
    t = max(0.0, (conf - min_conf) / span)
    return floor + t * (mid_low - floor)


def compute_dynamic_risk_pct(confidence: float, total_dd: float, inv: RiskInvariants) -> float:
    """Compute conviction-scaled risk % (varies smoothly from floor 2.5% up to peak 8-10% for A++ setups, scaled by DD)."""
    if not inv.dynamic_risk_enabled:
        dd_scale = 0.25 if total_dd >= inv.dd_scale_tier2_pct else (0.50 if total_dd >= inv.dd_scale_tier1_pct else 1.0)
        return inv.max_risk_per_trade_pct * min(1.0, max(0.35, confidence)) * dd_scale

    floor = min(inv.min_risk_per_trade_pct, inv.max_risk_per_trade_pct)
    peak = inv.max_risk_per_trade_pct
    base_risk = _interpolate_conviction_curve(confidence, floor, peak, inv.min_confidence)
    dd_scale = 0.35 if total_dd >= inv.dd_scale_tier2_pct else (0.60 if total_dd >= inv.dd_scale_tier1_pct else 1.0)
    return min(peak, max(0.005, base_risk * dd_scale))


def compute_dynamic_leverage(confidence: float, total_dd: float, inv: RiskInvariants) -> float:
    """Scale maximum allowed leverage smoothly by setup confidence score and drawdown."""
    if not inv.dynamic_leverage_enabled:
        return float(inv.max_leverage)
    peak_lev = max(1.0, float(inv.max_leverage))
    floor_lev = max(1.0, peak_lev * max(0.10, min(1.0, float(inv.min_leverage_mult))))
    base_lev = _interpolate_conviction_curve(confidence, floor_lev, peak_lev, inv.min_confidence)
    dd_scale = 0.50 if total_dd >= inv.dd_scale_tier2_pct else (0.75 if total_dd >= inv.dd_scale_tier1_pct else 1.0)
    return round(min(peak_lev, max(1.0, base_lev * dd_scale)), 2)


@dataclass(frozen=True)
class ProfitLockConfig:
    """Weekly + daily profit lock without prematurely cutting active winners."""

    mode: Literal[
        "weekly_runner",
        "weekly_trailing",
        "daily_soft_runner",
        "daily_strict",
    ] = "weekly_runner"
    never_hard_cut_winner: bool = True
    daily_soft_target_usd: float = 4.00
    daily_runner_trail_trigger_usd: float = 4.50
    daily_hard_cap_usd: float = 5.00
    weekly_soft_target_usd: float = 18.00
    weekly_hard_cap_usd: float = 25.00
    weekly_trailing_trigger_usd: float = 16.00
    weekly_trailing_floor_usd: float = 11.00
    # Dynamic equity-indexed percentages (active when use_dynamic_pct_limits=True; USD values act as $110 phase floors)
    use_dynamic_pct_limits: bool = False
    daily_soft_target_pct: float = 0.040
    daily_hard_cap_pct: float = 0.055
    weekly_soft_target_pct: float = 0.140
    weekly_hard_cap_pct: float = 0.220
    weekly_trailing_trigger_pct: float = 0.145
    weekly_trailing_floor_pct: float = 0.100


@dataclass(frozen=True)
class LossBreathingConfig:
    """Adaptive loss breathing (Half-Risk, cooldown, A+ DD filter, USD correlation cap)."""

    emergency_daily_loss_usd: float = 9.00
    emergency_daily_loss_pct: float = 0.08
    emergency_weekly_loss_usd: float = 15.00
    emergency_weekly_loss_pct: float = 0.12
    max_risk_per_trade_usd: float = 5.00
    cooldown_after_consec_losses: int = 2
    cooldown_minutes: int = 45
    enable_dynamic_halfrisk: bool = True
    halfrisk_daily_trigger_usd: float = -3.50
    halfrisk_weekly_trigger_usd: float = -7.00
    halfrisk_multiplier: float = 0.50
    enable_a_plus_filter_in_dd: bool = False
    a_plus_trigger_pnl_usd: float = -3.00
    a_plus_min_confidence: float = 0.80
    max_trades_per_day: int = 6
    max_net_currency_exposure: int = 2
    block_rollover_utc_hours: tuple[int, ...] = (21, 22)
    # Compounding & microstructure extensions
    use_dynamic_pct_limits: bool = False
    max_risk_per_trade_pct_cap: float = 0.045
    halfrisk_daily_trigger_pct: float = 0.032
    halfrisk_weekly_trigger_pct: float = 0.065
    enable_confidence_sizing: bool = False
    enable_anti_triple_swap: bool = False
    max_cost_to_sl_ratio: float = 0.0


@dataclass(frozen=True)
class StrategyFeatureConfig:
    """Toggleable roadmap modules for single-variable A/B walk-forward validation across 2024-2026."""

    use_atr_sl_floor: bool = False
    enable_ranging_mean_reversion: bool = False
    enable_trend_pullback: bool = False
    enable_ny_overlap_continuation: bool = False
    enable_adr_exhaustion_filter: bool = False
    adr_exhaustion_cap_pct: float = 1.15
    use_limit_pullback_entries: bool = False
    limit_pullback_fraction: float = 0.382
    limit_ttl_bars: int = 4
    partial_tp_r: float = 0.0
    partial_tp_fraction: float = 0.50
    be_after_partial_r: float = 0.10
    partial_tp_tiers: tuple[tuple[float, float, float], ...] = ()
    time_stop_bars: int = 0
    time_stop_band_r: float = 0.40
    use_pearson_correlation: bool = False
    use_ratchet_compounding: bool = False


def resolve_partial_tp_tiers(strat: StrategyFeatureConfig) -> tuple[tuple[float, float, float], ...]:
    """Return ordered (target_r, close_fraction_of_initial, stop_lock_r) partial TP stages."""
    if strat.partial_tp_r <= 0 or strat.partial_tp_fraction <= 0:
        return ()
    if strat.partial_tp_tiers:
        return tuple(strat.partial_tp_tiers)
    return ((float(strat.partial_tp_r), float(strat.partial_tp_fraction), float(strat.be_after_partial_r)),)


def detect_hit_partial_tp_stages(
    direction: str,
    entry_fill: float,
    init_risk: float,
    bar_favorable_exec: float,
    initial_size: float,
    remaining_size: float,
    current_sl: float,
    stages_done: int,
    tiers: Sequence[tuple[float, float, float]],
) -> tuple[list[tuple[float, float, float]], int, float, float]:
    """Evaluate triggered partial TP tiers in order -> (fills[(ptp, psz, trg_r)], next_stage, next_rem, next_sl)."""
    if init_risk <= 0 or not tiers or stages_done >= len(tiers):
        return [], stages_done, remaining_size, current_sl
    is_long = direction == "LONG"
    single_stage = len(tiers) == 1
    rem = float(remaining_size)
    sl = float(current_sl)
    idx = int(stages_done)
    fills: list[tuple[float, float, float]] = []
    while idx < len(tiers):
        trg_r, frac, lock_r = tiers[idx]
        ptp = (entry_fill + trg_r * init_risk) if is_long else (entry_fill - trg_r * init_risk)
        hit = (bar_favorable_exec >= ptp) if is_long else (bar_favorable_exec <= ptp)
        if not hit:
            break
        psz = round(rem * frac, 4) if single_stage else min(rem, round(initial_size * frac, 4))
        if psz <= 0 or rem <= psz:
            break
        rem -= psz
        idx += 1
        lock_px = (entry_fill + lock_r * init_risk) if is_long else (entry_fill - lock_r * init_risk)
        sl = max(sl, lock_px) if is_long else min(sl, lock_px)
        fills.append((ptp, psz, float(trg_r)))
    return fills, idx, rem, sl


def compute_weighted_r_multiple(
    partial_r_sum: float,
    stages_done: int,
    tiers: Sequence[tuple[float, float, float]],
    initial_size: float,
    remaining_size: float,
    raw_diff: float,
    init_risk: float,
) -> float:
    """Compute exact R-multiple weighted across closed partial stages plus remaining exit."""
    rem_frac = (remaining_size / initial_size) if initial_size > 0 else 1.0
    if partial_r_sum > 0:
        part_r = float(partial_r_sum)
    elif stages_done > 0 and tiers:
        part_r = (1.0 - rem_frac) * float(tiers[0][0])
    else:
        part_r = 0.0
    rem_r = rem_frac * (raw_diff / init_risk) if init_risk > 1e-9 else 0.0
    return part_r + rem_r


@dataclass(frozen=True)
class SystemConfig:
    db_path: Path = DEFAULT_DB_PATH
    initial_equity_usd: float = 10.0
    sessions: SessionWindowsGMT = field(default_factory=SessionWindowsGMT)
    costs: ExecutionCostModel = field(default_factory=ExecutionCostModel)
    risk: RiskInvariants = field(default_factory=RiskInvariants)
    trailing: TrailingConfig = field(default_factory=TrailingConfig)
    profit_lock: ProfitLockConfig = field(default_factory=ProfitLockConfig)
    loss_breathing: LossBreathingConfig = field(default_factory=LossBreathingConfig)
    strategy: StrategyFeatureConfig = field(default_factory=StrategyFeatureConfig)
    yahoo_user_agent: str = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
    request_timeout_sec: int = 20

    @classmethod
    def forex_desk(cls, initial_equity_usd: float = 110.0) -> "SystemConfig":
        """3Y OOS-validated 6-pair Forex desk (EURUSD, USDCAD, USDJPY, EURGBP, EURJPY, GBPUSD): Ratchet + Partial 1.8R + TimeStop + Pearson 20d."""
        return cls(
            initial_equity_usd=float(initial_equity_usd),
            risk=RiskInvariants(
                max_risk_per_trade_pct=0.035,
                min_risk_per_trade_pct=0.025,
                dynamic_risk_enabled=True,
                max_daily_loss_pct=0.20,
                max_total_drawdown_pct=0.45,
                equity_pause_dd_pct=0.40,
                dd_scale_tier1_pct=0.12,
                dd_scale_tier2_pct=0.25,
                max_leverage=150.0,
                dynamic_leverage_enabled=True,
                min_leverage_mult=0.25,
                min_lot_oz=10.0,
                max_open_positions=4,
            ),
            trailing=TrailingConfig(
                be_trigger_r=1.8,
                be_offset_r=0.05,
                lock_trigger_r=2.5,
                lock_profit_r=1.10,
                runner_tiers=((2.5, 1.10), (4.0, 2.50), (6.0, 4.20)),
            ),
            profit_lock=ProfitLockConfig(
                mode="weekly_runner",
                never_hard_cut_winner=True,
                daily_soft_target_usd=0.0,
                daily_runner_trail_trigger_usd=0.0,
                daily_hard_cap_usd=0.0,
                daily_soft_target_pct=0.0,
                daily_hard_cap_pct=0.0,
                use_dynamic_pct_limits=True,
            ),
            loss_breathing=LossBreathingConfig(
                emergency_daily_loss_usd=12.00,
                emergency_weekly_loss_usd=20.00,
                cooldown_minutes=0,
                enable_dynamic_halfrisk=False,
                max_trades_per_day=10,
                max_net_currency_exposure=2,
                max_risk_per_trade_usd=5.00,
                use_dynamic_pct_limits=True,
                enable_confidence_sizing=True,
                enable_anti_triple_swap=True,
                max_cost_to_sl_ratio=0.0,
            ),
            strategy=StrategyFeatureConfig(
                partial_tp_r=1.5,
                partial_tp_fraction=0.33,
                be_after_partial_r=0.10,
                partial_tp_tiers=((1.5, 0.33, 0.10), (3.0, 0.33, 1.50)),
                time_stop_bars=20,
                time_stop_band_r=0.40,
                use_limit_pullback_entries=True,
                limit_pullback_fraction=0.382,
                limit_ttl_bars=4,
                use_pearson_correlation=True,
                use_ratchet_compounding=True,
            ),
        )

    @classmethod
    def crypto_24_7_desk(cls, initial_equity_usd: float = 110.0, max_leverage: float = 15.0) -> "SystemConfig":
        """24/7 perpetuals desk with confidence-scaled dynamic leverage and realistic Binance Futures friction."""
        return cls(
            initial_equity_usd=float(initial_equity_usd),
            risk=RiskInvariants(
                max_risk_per_trade_pct=0.035,
                min_risk_per_trade_pct=0.018,
                dynamic_risk_enabled=True,
                max_daily_loss_pct=0.15,
                max_total_drawdown_pct=0.35,
                equity_pause_dd_pct=0.30,
                dd_scale_tier1_pct=0.10,
                dd_scale_tier2_pct=0.20,
                min_atr_stop_mult=0.8,
                max_atr_stop_mult=4.0,
                min_reward_to_risk=2.0,
                min_confidence=0.65,
                max_leverage=float(max_leverage),
                dynamic_leverage_enabled=True,
                min_leverage_mult=0.25,
                min_lot_oz=0.0001,
                max_open_positions=5,
            ),
            trailing=TrailingConfig(
                be_trigger_r=1.5,
                be_offset_r=0.10,
                lock_trigger_r=2.2,
                lock_profit_r=1.00,
                runner_tiers=((2.2, 1.00), (3.5, 2.00)),
            ),
            profit_lock=ProfitLockConfig(
                mode="weekly_runner",
                never_hard_cut_winner=True,
                use_dynamic_pct_limits=True,
            ),
            loss_breathing=LossBreathingConfig(
                emergency_daily_loss_usd=10.00,
                emergency_weekly_loss_usd=20.00,
                cooldown_minutes=0,
                enable_dynamic_halfrisk=False,
                max_trades_per_day=16,
                max_net_currency_exposure=3,
                max_risk_per_trade_usd=5.00,
                use_dynamic_pct_limits=True,
                enable_confidence_sizing=True,
                enable_anti_triple_swap=False,
            ),
            strategy=StrategyFeatureConfig(
                partial_tp_r=1.5,
                partial_tp_fraction=0.50,
                be_after_partial_r=0.10,
                time_stop_bars=24,
                time_stop_band_r=0.35,
                use_pearson_correlation=True,
                use_ratchet_compounding=True,
            ),
        )

    @classmethod
    def desk_preset(
        cls,
        preset: Literal[
            "weekly_runner",
            "weekly_trailing",
            "breathing",
            "a_plus",
            "profit_only",
            "conservative",
            "daily_strict_baseline",
        ] = "weekly_runner",
        initial_equity_usd: float = 110.0,
        use_asymmetric_runner: bool = True,
    ) -> "SystemConfig":
        """Factory returning comparable A/B stabilization presets for the multi-pair Forex desk."""
        runner_trail = (
            TrailingConfig(
                be_trigger_r=1.8,
                be_offset_r=0.05,
                lock_trigger_r=2.5,
                lock_profit_r=1.10,
                runner_tiers=((2.5, 1.10), (4.0, 2.50), (6.0, 4.20)),
            )
            if use_asymmetric_runner
            else TrailingConfig(be_trigger_r=1.2, be_offset_r=0.05, lock_trigger_r=2.0, lock_profit_r=0.90)
        )
        profit_lock = ProfitLockConfig(mode="weekly_runner", never_hard_cut_winner=True)
        loss_breathing = LossBreathingConfig()
        max_risk = 0.035 if use_asymmetric_runner else 0.020
        min_risk = 0.025 if use_asymmetric_runner else 0.015
        max_dd = 0.35
        max_open = 4

        if preset == "weekly_runner":
            loss_breathing = LossBreathingConfig(cooldown_minutes=30, enable_dynamic_halfrisk=True, max_risk_per_trade_usd=4.50)
        elif preset == "weekly_trailing":
            profit_lock = ProfitLockConfig(
                mode="weekly_trailing",
                never_hard_cut_winner=True,
                weekly_trailing_trigger_usd=16.00,
                weekly_trailing_floor_usd=11.00,
            )
            loss_breathing = LossBreathingConfig(enable_dynamic_halfrisk=True, max_risk_per_trade_usd=4.50)
        elif preset == "breathing":
            loss_breathing = LossBreathingConfig(
                cooldown_minutes=45,
                enable_dynamic_halfrisk=False,
                max_net_currency_exposure=1,
                max_risk_per_trade_usd=4.50,
            )
        elif preset == "a_plus":
            max_risk = 0.030 if use_asymmetric_runner else 0.016
            loss_breathing = LossBreathingConfig(
                cooldown_minutes=0,
                enable_dynamic_halfrisk=False,
                enable_a_plus_filter_in_dd=True,
                a_plus_min_confidence=0.80,
                max_risk_per_trade_usd=4.00,
            )
        elif preset == "profit_only":
            loss_breathing = LossBreathingConfig(
                emergency_daily_loss_usd=12.00,
                emergency_weekly_loss_usd=20.00,
                cooldown_minutes=0,
                enable_dynamic_halfrisk=False,
                max_trades_per_day=10,
                max_risk_per_trade_usd=5.00,
            )
        elif preset == "conservative":
            max_risk = 0.015
            min_risk = 0.010
            max_open = 2
            max_dd = 0.20
            loss_breathing = LossBreathingConfig(
                emergency_daily_loss_usd=4.50,
                emergency_weekly_loss_usd=9.00,
                max_risk_per_trade_usd=1.80,
                cooldown_minutes=60,
                halfrisk_daily_trigger_usd=-2.50,
                max_net_currency_exposure=1,
            )
        elif preset == "daily_strict_baseline":
            profit_lock = ProfitLockConfig(
                mode="daily_strict",
                never_hard_cut_winner=False,
                daily_hard_cap_usd=5.00,
            )

        return cls(
            initial_equity_usd=float(initial_equity_usd),
            risk=RiskInvariants(
                max_risk_per_trade_pct=max_risk,
                min_risk_per_trade_pct=min_risk,
                dynamic_risk_enabled=True,
                max_daily_loss_pct=0.20,
                max_total_drawdown_pct=max_dd,
                equity_pause_dd_pct=max(0.15, max_dd - 0.05),
                dd_scale_tier1_pct=0.12,
                dd_scale_tier2_pct=0.25,
                max_leverage=150.0,
                min_lot_oz=10.0,
                max_open_positions=max_open,
            ),
            trailing=runner_trail,
            profit_lock=profit_lock,
            loss_breathing=loss_breathing,
        )
