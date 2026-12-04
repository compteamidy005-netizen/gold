"""Unit tests for AdaptivePeriodGuard, PeriodStateStore, Spot SHORT guard, USDxxx simulator PnL, and presets."""

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from gold_ai_trader.agent.live_broker import BinanceExecutionAdapter
from gold_ai_trader.agent.memory import MIN_AFFECTED_TRADES
from gold_ai_trader.agent.orchestrator import build_macro_analyst_prompt, clamp_realistic_tp, manage_active_winner
from gold_ai_trader.agent.period_state import PeriodStateStore
from gold_ai_trader.agent.risk import AdaptivePeriodGuard, extract_currency_exposure
from gold_ai_trader.config import LossBreathingConfig, ProfitLockConfig, SystemConfig
from gold_ai_trader.data.store import Bar
from gold_ai_trader.engine.simulator import ExecutionSimulator


class TestAdaptiveGuardAndFixes(unittest.TestCase):
    def test_weekly_runner_never_cuts_active_winner_but_tightens_trail(self) -> None:
        guard = AdaptivePeriodGuard(
            ProfitLockConfig(
                mode="weekly_runner",
                never_hard_cut_winner=True,
                daily_runner_trail_trigger_usd=4.50,
                weekly_hard_cap_usd=25.00,
            ),
            LossBreathingConfig(),
        )
        now = datetime(2026, 11, 30, 14, 0, tzinfo=timezone.utc)

        d1 = guard.evaluate(now, 110.0, 110.0, daily_realized_pnl_usd=0.0, weekly_realized_pnl_usd=0.0, unrealized_pnl_usd=7.50, trades_today=0)
        self.assertFalse(d1.should_flatten_all)
        self.assertTrue(d1.tighten_trailing_stop)

        d2 = guard.evaluate(now, 110.0, 110.0, daily_realized_pnl_usd=0.0, weekly_realized_pnl_usd=18.50, unrealized_pnl_usd=7.50, trades_today=0)
        self.assertFalse(d2.should_flatten_all)
        self.assertFalse(d2.can_open_new_trade)
        self.assertTrue(d2.tighten_trailing_stop)

    def test_weekly_soft_target_and_trailing_floor(self) -> None:
        guard = AdaptivePeriodGuard(
            ProfitLockConfig(mode="weekly_trailing", weekly_trailing_trigger_usd=16.00, weekly_trailing_floor_usd=11.00),
            LossBreathingConfig(),
        )
        now = datetime(2026, 12, 2, 15, 0, tzinfo=timezone.utc)
        d_peak = guard.evaluate(now, 120.0, 110.0, daily_realized_pnl_usd=4.0, weekly_realized_pnl_usd=17.0, unrealized_pnl_usd=0.0, trades_today=1)
        self.assertGreaterEqual(guard.peak_weekly_pnl_usd, 17.0)
        self.assertFalse(d_peak.should_flatten_all)

        d_floor = guard.evaluate(now, 121.0, 110.0, daily_realized_pnl_usd=-6.0, weekly_realized_pnl_usd=10.5, unrealized_pnl_usd=0.0, trades_today=2)
        self.assertTrue(d_floor.should_flatten_all)
        self.assertIn("WEEKLY_TRAILING_FLOOR_LOCKED", d_floor.reason)

    def test_halfrisk_and_cooldown_preserve_then_resume_opportunities(self) -> None:
        guard = AdaptivePeriodGuard(
            ProfitLockConfig(),
            LossBreathingConfig(
                emergency_daily_loss_usd=9.0,
                enable_dynamic_halfrisk=True,
                halfrisk_daily_trigger_usd=-3.50,
                halfrisk_multiplier=0.50,
                cooldown_minutes=0,
            ),
        )
        now = datetime(2026, 11, 30, 11, 0, tzinfo=timezone.utc)
        d = guard.evaluate(now, 110.0, 110.0, -3.60, -3.60, 0.0, trades_today=2)
        self.assertTrue(d.can_open_new_trade)
        self.assertFalse(d.should_flatten_all)
        self.assertEqual(d.risk_multiplier, 0.50)

        guard_cd = AdaptivePeriodGuard(
            ProfitLockConfig(),
            LossBreathingConfig(cooldown_after_consec_losses=2, cooldown_minutes=45, emergency_daily_loss_usd=9.0),
        )
        t0 = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)
        guard_cd.on_trade_closed(pnl_usd=-1.80, consecutive_losses_today=2, now_utc=t0)
        d_pause = guard_cd.evaluate(t0 + timedelta(minutes=20), 110.0, 110.0, -3.60, -3.60, 0.0, trades_today=2)
        self.assertFalse(d_pause.can_open_new_trade)
        self.assertIn("COOLDOWN_ACTIVE", d_pause.reason)
        d_resume = guard_cd.evaluate(t0 + timedelta(minutes=50), 110.0, 110.0, -3.60, -3.60, 0.0, trades_today=2)
        self.assertTrue(d_resume.can_open_new_trade)

    def test_currency_exposure_and_period_state_iso_rollover(self) -> None:
        self.assertEqual(extract_currency_exposure("EURUSD", "LONG"), {"EUR": 1, "USD": -1})
        self.assertEqual(extract_currency_exposure("USDJPY", "LONG"), {"USD": 1, "JPY": -1})

        guard = AdaptivePeriodGuard(ProfitLockConfig(), LossBreathingConfig(max_net_currency_exposure=1))
        ok, _ = guard.check_currency_exposure("AUDUSD", "LONG", [("EURUSD", "LONG")])
        self.assertFalse(ok)
        ok_hedge, _ = guard.check_currency_exposure("USDJPY", "LONG", [("EURUSD", "LONG")])
        self.assertTrue(ok_hedge)

        with tempfile.TemporaryDirectory() as td:
            pstore = PeriodStateStore(Path(td) / "period_state.json")
            t_mon = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)
            s1 = pstore.record_trade_close(6.25, 116.25, now_utc=t_mon)
            self.assertEqual(s1.weekly_realized_pnl_usd, 6.25)
            # Next day same week -> daily resets, weekly retained
            s2 = pstore.load_or_rollover(116.25, now_utc=t_mon + timedelta(days=1))
            self.assertEqual(s2.daily_realized_pnl_usd, 0.0)
            self.assertEqual(s2.weekly_realized_pnl_usd, 6.25)
            # Next Monday (new ISO week) -> weekly resets cleanly
            s3 = pstore.load_or_rollover(116.25, now_utc=t_mon + timedelta(days=7))
            self.assertEqual(s3.weekly_realized_pnl_usd, 0.0)

    def test_desk_presets_and_technical_fixes(self) -> None:
        # 1. All 7 presets instantiate validly
        for p in ("weekly_runner", "weekly_trailing", "breathing", "a_plus", "profit_only", "conservative", "daily_strict_baseline"):
            cfg = SystemConfig.desk_preset(p)
            self.assertEqual(cfg.initial_equity_usd, 110.0)

        # 2. ExecutionSimulator converts USD-base Forex pairs (USDJPY) to USD PnL instead of raw JPY!
        cfg_fx = SystemConfig.forex_desk()
        sim = ExecutionSimulator(cfg_fx, initial_equity=110.0)
        base = 1791158400
        bars = [Bar("USDJPY", "15m", base + i * 900, 150.00, 150.05, 149.95, 150.00, 0.0) for i in range(5)]
        bars[2] = Bar("USDJPY", "15m", base + 2 * 900, 150.00, 151.05, 149.95, 151.00, 0.0)

        def sig(idx: int, _b: Bar, _eq: float):
            if idx == 0:
                return {"symbol": "USDJPY", "direction": "LONG", "stop_loss": 149.50, "take_profit": 151.00, "size_oz": 1500.0, "atr": 0.15}
            return None

        trades, _ = sim.run(bars, sig, [0.15] * len(bars), start_idx=0)
        self.assertEqual(len(trades), 1)
        # +1.00 JPY * 1500 / 151.00 = ~$9.93 USD, NEVER +$1,500 USD!
        self.assertGreater(trades[0].net_pnl_usd, 8.0)
        self.assertLess(trades[0].net_pnl_usd, 11.0)

        # 3. Spot SHORT blocked + rule promotion floor raised to 30
        adapter = BinanceExecutionAdapter(SystemConfig(), mode="PAPER", market_type="SPOT")
        with self.assertRaises(ValueError):
            adapter.place_limit_order("PAXGUSDT", "SHORT", 0.01, 3650.0, "cid_short")
        self.assertEqual(MIN_AFFECTED_TRADES, 30)

        # 4. Macro prompt matches Forex pair instead of hardcoded Gold
        self.assertIn("EUR/USD", build_macro_analyst_prompt("EURUSD"))
        self.assertAlmostEqual(clamp_realistic_tp("LONG", 1.1000, 1.0980, 1.1160, min_rr=1.8, max_rr=3.5), 1.1070, places=6)
        w = manage_active_winner("LONG", 1.1000, 1.1030, 1.0980, 0.0020, 0.0010, partial_already_taken=False, tighten_trailing=True)
        self.assertEqual(w["close_fraction"], 0.5)
        self.assertGreaterEqual(w["new_sl"], 1.1022)


if __name__ == "__main__":
    unittest.main()
