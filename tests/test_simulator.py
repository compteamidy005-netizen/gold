"""Unit tests for physical Bid/Ask simulator, 3x Wednesday swap, MAE/MFE, and Monte Carlo."""

import unittest
from datetime import datetime, timezone

from gold_ai_trader.config import SystemConfig, compute_updated_stop_loss
from gold_ai_trader.data.store import Bar
from gold_ai_trader.engine.simulator import ExecutionSimulator, compute_overnight_swap, monte_carlo_bootstrap


class TestSimulator(unittest.TestCase):
    def test_triple_wednesday_swap_and_bid_ask_friction(self) -> None:
        cfg = SystemConfig()
        # Wednesday 2026-10-07 22:00:00 UTC (weekday() == 2)
        wed_22 = int(datetime(2026, 10, 7, 22, 0, tzinfo=timezone.utc).timestamp())
        swap_wed = compute_overnight_swap("LONG", 2.0, wed_22, cfg.costs)
        # rate=-0.18 * 2 oz * 3x = -1.08
        self.assertAlmostEqual(swap_wed, -1.08)

        # Thursday 22:00 UTC -> 1x
        thu_22 = int(datetime(2026, 10, 8, 22, 0, tzinfo=timezone.utc).timestamp())
        swap_thu = compute_overnight_swap("LONG", 2.0, thu_22, cfg.costs)
        self.assertAlmostEqual(swap_thu, -0.36)

    def test_mae_mfe_and_next_bar_open_fill(self) -> None:
        cfg = SystemConfig()
        sim = ExecutionSimulator(cfg, initial_equity=10_000.0)
        base = 1791158400
        bars = [
            Bar("GC_F", "15m", base + i * 900, 3600.0, 3605.0, 3595.0, 3600.0, 100.0)
            for i in range(10)
        ]
        # Bar 4 adverse dip to 3592 before Bar 5 rallies to TP 3625
        bars[4] = Bar("GC_F", "15m", base + 4 * 900, 3600.0, 3602.0, 3592.0, 3599.0, 100.0)
        bars[5] = Bar("GC_F", "15m", base + 5 * 900, 3599.0, 3630.0, 3598.0, 3628.0, 100.0)

        def sig(idx: int, bar: Bar, equity: float):
            if idx == 2:
                return {"direction": "LONG", "stop_loss": 3585.0, "take_profit": 3625.0, "size_oz": 2.0, "atr": 10.0}
            return None

        trades, curve = sim.run(bars, sig, [10.0] * len(bars), start_idx=0)
        self.assertEqual(len(trades), 1)
        t = trades[0]
        # Signal at idx=2 -> fills at bar[3].ts_utc
        self.assertEqual(t.entry_ts, bars[3].ts_utc)
        self.assertEqual(t.exit_reason, "TAKE_PROFIT")
        self.assertGreater(t.mae_usd, 7.5)   # adverse excursion from ~3600.25 to (3592 - half_spread)
        self.assertGreater(t.mfe_usd, 25.0)
        self.assertGreater(t.net_pnl_usd, 0.0)
        self.assertLess(t.net_pnl_usd, (3625.0 - 3600.0) * 2.0)  # friction strictly deducted

        mc = monte_carlo_bootstrap(trades * 6, 10_000.0, n_sims=50)
        self.assertEqual(mc["simulations"], 50)

    def test_trailing_stop_preserves_initial_risk_r_multiple(self) -> None:
        cfg = SystemConfig()
        sim = ExecutionSimulator(cfg, initial_equity=10_000.0)
        base = 1791158400
        bars = [
            Bar("GC_F", "15m", base + i * 900, 3600.0, 3602.0, 3598.0, 3600.0, 100.0)
            for i in range(8)
        ]
        # Bar 2 closes at +1.2R (triggers BE), Bar 3 pulls back to entry
        bars[2] = Bar("GC_F", "15m", base + 2 * 900, 3600.0, 3616.0, 3599.0, 3614.0, 100.0)
        bars[3] = Bar("GC_F", "15m", base + 3 * 900, 3614.0, 3614.0, 3597.0, 3598.0, 100.0)

        def sig(idx: int, bar: Bar, equity: float):
            if idx == 0:
                return {"direction": "LONG", "stop_loss": 3590.0, "take_profit": 3630.0, "size_oz": 1.0, "atr": 10.0}
            return None

        trades, _ = sim.run(bars, sig, [10.0] * len(bars), start_idx=0)
        self.assertEqual(len(trades), 1)
        t = trades[0]
        # R-multiple must be ~0.05..0.15 (against initial 10$ risk), NOT corrupted to +1.0+
        self.assertGreater(t.r_multiple, -0.05)
        self.assertLess(t.r_multiple, 0.5)

    def test_trailing_parity_helper_and_explicit_target_rr_guard(self) -> None:
        cfg = SystemConfig()
        sl1 = compute_updated_stop_loss("LONG", 3600.0, 3590.0, 10.0, 3612.5, 0.5, cfg.trailing)
        self.assertEqual(sl1, 3600.5)  # +1.25R -> BE + be_buffer
        sl2 = compute_updated_stop_loss("LONG", 3600.0, sl1, 10.0, 3621.0, 0.5, cfg.trailing)
        self.assertEqual(sl2, 3607.5)  # +2.10R -> +0.75R lock

        sim = ExecutionSimulator(cfg, initial_equity=10.0)
        base = 1791158400
        bars = [Bar("PAXGUSDT", "15m", base + i * 900, 3600.0, 3602.0, 3598.0, 3600.0, 10.0) for i in range(4)]

        def missing_rr(idx: int, bar: Bar, eq: float):
            if idx == 0:
                return {"direction": "LONG", "stop_loss": 3590.0, "take_profit": 3630.0, "size_oz": 0.01, "atr": 10.0, "reanchor_tp": True}
            return None

        with self.assertRaises(ValueError):
            sim.run(bars, missing_rr, [10.0] * len(bars), start_idx=0)

    def test_forex_desk_asymmetric_runner_tiers(self) -> None:
        fx = SystemConfig.forex_desk()
        # +1.2R must NOT trigger premature BE when be_trigger_r == 1.8
        sl0 = compute_updated_stop_loss("LONG", 1.1000, 1.0980, 0.0020, 1.1024, 0.0001, fx.trailing)
        self.assertAlmostEqual(sl0, 1.0980, places=5)
        # +1.85R triggers BE (+0.05R)
        sl1 = compute_updated_stop_loss("LONG", 1.1000, sl0, 0.0020, 1.1037, 0.0001, fx.trailing)
        self.assertAlmostEqual(sl1, 1.1001, places=5)
        # +2.6R -> +1.10R, +4.1R -> +2.50R, +6.1R -> +4.20R
        sl2 = compute_updated_stop_loss("LONG", 1.1000, sl1, 0.0020, 1.1052, 0.0001, fx.trailing)
        self.assertAlmostEqual(sl2, 1.1022, places=5)
        sl3 = compute_updated_stop_loss("LONG", 1.1000, sl2, 0.0020, 1.1082, 0.0001, fx.trailing)
        self.assertAlmostEqual(sl3, 1.1050, places=5)
        sl4 = compute_updated_stop_loss("LONG", 1.1000, sl3, 0.0020, 1.1122, 0.0001, fx.trailing)
        self.assertAlmostEqual(sl4, 1.1084, places=5)


if __name__ == "__main__":
    unittest.main()
