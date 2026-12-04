"""Atomic Day + ISO-Week persistence for AdaptivePeriodGuard across Termux/tmux restarts."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


@dataclass
class PeriodTradingState:
    date_utc: str
    iso_week: str
    equity_start_of_day: float
    equity_start_of_week: float
    daily_realized_pnl_usd: float = 0.0
    weekly_realized_pnl_usd: float = 0.0
    peak_weekly_pnl_usd: float = 0.0
    trades_today: int = 0
    consecutive_losses_today: int = 0
    cooldown_until_iso: Optional[str] = None
    ratchet_tier_usd: float = 0.0
    ratchet_wins_above: int = 0


class PeriodStateStore:
    """Persists daily and ISO-weekly desk counters via atomic os.replace writes."""

    def __init__(self, filepath: str | Path = "/data/data/com.termux/files/home/gold_ai_trader/storage/period_state.json") -> None:
        self.path = Path(filepath)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _current_keys(now_utc: Optional[datetime] = None) -> tuple[str, str]:
        now = now_utc or datetime.now(timezone.utc)
        iso = now.isocalendar()
        return now.strftime("%Y-%m-%d"), f"{iso.year}-W{iso.week:02d}"

    def load_or_rollover(self, current_equity: float, now_utc: Optional[datetime] = None) -> PeriodTradingState:
        today, week_key = self._current_keys(now_utc)
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                state = PeriodTradingState(**data)

                if state.iso_week != week_key:
                    state = PeriodTradingState(
                        date_utc=today,
                        iso_week=week_key,
                        equity_start_of_day=float(current_equity),
                        equity_start_of_week=float(current_equity),
                        ratchet_tier_usd=float(state.ratchet_tier_usd),
                        ratchet_wins_above=int(state.ratchet_wins_above),
                    )
                    self.save(state)
                    return state

                if state.date_utc != today:
                    state.date_utc = today
                    state.equity_start_of_day = float(current_equity)
                    state.daily_realized_pnl_usd = 0.0
                    state.trades_today = 0
                    state.consecutive_losses_today = 0
                    state.cooldown_until_iso = None
                    self.save(state)
                return state
            except (json.JSONDecodeError, TypeError, KeyError, ValueError):
                pass

        state = PeriodTradingState(
            date_utc=today,
            iso_week=week_key,
            equity_start_of_day=float(current_equity),
            equity_start_of_week=float(current_equity),
        )
        self.save(state)
        return state

    def record_trade_open(self, current_equity: float, now_utc: Optional[datetime] = None) -> PeriodTradingState:
        state = self.load_or_rollover(current_equity, now_utc=now_utc)
        state.trades_today += 1
        self.save(state)
        return state

    def record_trade_close(
        self,
        pnl_usd: float,
        new_equity: float,
        now_utc: Optional[datetime] = None,
        cooldown_until: Optional[datetime] = None,
        ratchet_tier_usd: Optional[float] = None,
        ratchet_wins_above: Optional[int] = None,
    ) -> PeriodTradingState:
        state = self.load_or_rollover(new_equity, now_utc=now_utc)
        state.daily_realized_pnl_usd = round(state.daily_realized_pnl_usd + float(pnl_usd), 4)
        state.weekly_realized_pnl_usd = round(state.weekly_realized_pnl_usd + float(pnl_usd), 4)
        state.peak_weekly_pnl_usd = round(max(state.peak_weekly_pnl_usd, state.weekly_realized_pnl_usd), 4)
        if pnl_usd < 0:
            state.consecutive_losses_today += 1
        elif pnl_usd > 0:
            state.consecutive_losses_today = 0
        if cooldown_until is not None:
            state.cooldown_until_iso = cooldown_until.isoformat()
        if ratchet_tier_usd is not None:
            state.ratchet_tier_usd = round(float(ratchet_tier_usd), 2)
        if ratchet_wins_above is not None:
            state.ratchet_wins_above = int(ratchet_wins_above)
        self.save(state)
        return state

    def save(self, state: PeriodTradingState) -> None:
        tmp_path = self.path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(asdict(state), indent=2), encoding="utf-8")
        os.replace(tmp_path, self.path)
