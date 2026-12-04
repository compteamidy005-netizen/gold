"""Ratchet capital tiering & dynamic percentage risk limits (unblocks compounding past $145)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RatchetCompoundingConfig:
    """Ratchet tier promotion/demotion & percentage-indexed safety caps."""

    initial_tier_usd: float = 110.0
    step_up_pct: float = 0.20             # Promote tier every +20%
    step_down_drawdown_pct: float = 0.10  # Demote tier if equity drops >= 10% below active tier
    min_wins_to_promote: int = 3          # Require 3 winning closes above next tier
    risk_per_trade_pct: float = 0.030
    max_risk_per_trade_pct: float = 0.045
    daily_soft_target_pct: float = 0.040
    daily_soft_floor_usd: float = 4.00
    weekly_soft_target_pct: float = 0.140
    weekly_soft_floor_usd: float = 18.00
    weekly_hard_cap_pct: float = 0.220
    weekly_hard_floor_usd: float = 25.00
    emergency_daily_loss_pct: float = 0.080
    emergency_daily_floor_usd: float = 9.00


class RatchetCapitalManager:
    """
    Unlocks compound growth beyond fixed USD caps while protecting equity after drawdowns.
    Promotes tier in +20% steps after `min_wins_to_promote` qualifying winning closes,
    and steps down one tier on a 10% drawdown below the active tier.
    """

    def __init__(
        self,
        cfg: RatchetCompoundingConfig | None = None,
        current_tier_usd: float | None = None,
        wins_above_next_tier: int = 0,
    ) -> None:
        self.cfg = cfg or RatchetCompoundingConfig()
        self.current_tier_usd: float = round(
            max(self.cfg.initial_tier_usd, float(current_tier_usd or self.cfg.initial_tier_usd)), 2
        )
        self.wins_above_next_tier: int = max(0, int(wins_above_next_tier))

    def update_on_trade_close(self, current_equity: float, pnl_usd: float) -> float:
        """Update active capital tier after a realized trade closure."""
        next_tier = self.current_tier_usd * (1.0 + self.cfg.step_up_pct)
        floor_demote = self.current_tier_usd * (1.0 - self.cfg.step_down_drawdown_pct)

        if current_equity >= next_tier and pnl_usd > 0:
            self.wins_above_next_tier += 1
            if self.wins_above_next_tier >= self.cfg.min_wins_to_promote:
                while current_equity >= self.current_tier_usd * (1.0 + self.cfg.step_up_pct):
                    self.current_tier_usd = round(self.current_tier_usd * (1.0 + self.cfg.step_up_pct), 2)
                    break
                self.wins_above_next_tier = 0
        elif current_equity <= floor_demote:
            prev_tier = max(self.cfg.initial_tier_usd, self.current_tier_usd / (1.0 + self.cfg.step_up_pct))
            self.current_tier_usd = round(prev_tier, 2)
            self.wins_above_next_tier = 0

        return self.current_tier_usd

    def dynamic_limits(self, equity_start_of_day: float, equity_start_of_week: float) -> dict[str, float]:
        """Return dynamic USD caps scaled to current equity/tier with USD floors for $110 phase."""
        day_eq = max(self.cfg.initial_tier_usd, float(equity_start_of_day))
        week_eq = max(self.cfg.initial_tier_usd, float(equity_start_of_week))
        return {
            "active_tier_usd": round(self.current_tier_usd, 2),
            "base_risk_usd": round(self.current_tier_usd * self.cfg.risk_per_trade_pct, 4),
            "max_risk_per_trade_usd": round(
                max(5.00, self.current_tier_usd * self.cfg.max_risk_per_trade_pct), 4
            ),
            "daily_soft_target_usd": round(
                max(self.cfg.daily_soft_floor_usd, day_eq * self.cfg.daily_soft_target_pct), 2
            ),
            "weekly_soft_target_usd": round(
                max(self.cfg.weekly_soft_floor_usd, week_eq * self.cfg.weekly_soft_target_pct), 2
            ),
            "weekly_hard_cap_usd": round(
                max(self.cfg.weekly_hard_floor_usd, week_eq * self.cfg.weekly_hard_cap_pct), 2
            ),
            "emergency_daily_loss_usd": round(
                max(self.cfg.emergency_daily_floor_usd, day_eq * self.cfg.emergency_daily_loss_pct), 2
            ),
        }
