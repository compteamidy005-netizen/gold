import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from gold_ai_trader.agent.compounding import RatchetCapitalManager, RatchetCompoundingConfig
from gold_ai_trader.agent.orchestrator import (
    GoldAITraderAgent,
    detect_ranging_mean_reversion_setup,
    route_decision_mode,
)
from gold_ai_trader.agent.memory import CausalMemoryStore
from gold_ai_trader.agent.risk import (
    AdaptivePeriodGuard,
    bounded_quarter_kelly_pct,
    check_dynamic_pair_correlation,
    confidence_risk_multiplier,
    is_triple_swap_blocked,
    passes_cost_to_stop_filter,
)
from gold_ai_trader.config import (
    LossBreathingConfig,
    ProfitLockConfig,
    SystemConfig,
    compute_price_pnl_usd,
)
from gold_ai_trader.data.store import Bar, MarketStore
from gold_ai_trader.engine.mtf import CausalMTFBuilder
from gold_ai_trader.engine.portfolio_simulator import PortfolioSimulator
from gold_ai_trader.engine.simulator import ExecutionSimulator, should_trigger_time_stop


class TestRoadmapBuildingBlocks(unittest.TestCase):
    def test_ratchet_capital_manager_promotion_demotion_and_limits(self) -> None:
        mgr = RatchetCapitalManager(RatchetCompoundingConfig(initial_tier_usd=110.0, min_wins_to_promote=3))
        # Below next tier (132.0): stays at 110
        self.assertEqual(mgr.update_on_trade_close(125.0, 5.0), 110.0)
        # Need 3 winning closes >= 132.0 to promote
        self.assertEqual(mgr.update_on_trade_close(133.0, 8.0), 110.0)
        self.assertEqual(mgr.update_on_trade_close(136.0, 3.0), 110.0)
        self.assertEqual(mgr.update_on_trade_close(140.0, 4.0), 132.0)

        # Verify scaling on large account (past old $145 ceiling)
        lim = mgr.dynamic_limits(equity_start_of_day=400.0, equity_start_of_week=400.0)
        self.assertGreater(lim["daily_soft_target_usd"], 4.0)
        self.assertEqual(lim["daily_soft_target_usd"], 16.0)
        self.assertEqual(lim["weekly_soft_target_usd"], 56.0)
        self.assertEqual(lim["weekly_hard_cap_usd"], 88.0)

        # Demotion if equity drops >= 10% below tier (<= 118.8)
        self.assertEqual(mgr.update_on_trade_close(118.0, -5.0), 110.0)

    def test_dynamic_pct_guard_unblocks_above_145(self) -> None:
        guard = AdaptivePeriodGuard(
            ProfitLockConfig(mode="weekly_runner", use_dynamic_pct_limits=True),
            LossBreathingConfig(use_dynamic_pct_limits=True, enable_dynamic_halfrisk=False),
        )
        now = datetime(2026, 6, 3, 14, 0, tzinfo=timezone.utc)
        # At $400 start-of-day equity, +$6/day is only 1.5% (< 4% dynamic cap = $16) -> must NOT lock out!
        dec = guard.evaluate(
            now_utc=now,
            equity_start_of_day=400.0,
            equity_start_of_week=400.0,
            daily_realized_pnl_usd=6.0,
            weekly_realized_pnl_usd=6.0,
            unrealized_pnl_usd=0.0,
            trades_today=1,
        )
        self.assertTrue(dec.can_open_new_trade)
        # Risk USD scales beyond fixed $5.00 when tier = $400
        risk_usd = guard.compute_trade_risk_usd(400.0, 0.035, dec, effective_tier_usd=400.0)
        self.assertGreater(risk_usd, 10.0)

    def test_confidence_sizing_and_bounded_quarter_kelly(self) -> None:
        self.assertEqual(confidence_risk_multiplier(0.86, in_drawdown=False), 1.25)
        self.assertEqual(confidence_risk_multiplier(0.86, in_drawdown=True), 1.00)
        self.assertEqual(confidence_risk_multiplier(0.76), 1.00)
        self.assertEqual(confidence_risk_multiplier(0.68), 0.60)
        self.assertEqual(confidence_risk_multiplier(0.55), 0.0)

        k_low = bounded_quarter_kelly_pct(0.30, 1.0, 1.0)
        k_mid = bounded_quarter_kelly_pct(0.50, 2.5, 1.0)
        k_high = bounded_quarter_kelly_pct(0.75, 4.0, 1.0)
        self.assertEqual(k_low, 0.01)
        self.assertAlmostEqual(k_mid, 0.075 if False else 0.035)  # 0.25*(0.5 - 0.5/2.5)=0.075 clipped to 0.035
        self.assertEqual(k_high, 0.035)

    def test_eurgbp_pnl_conversion_and_microstructure_filters(self) -> None:
        pnl = compute_price_pnl_usd("EURGBP", "LONG", 0.85000, 0.85500, 1000.0, quote_usd_rate=1.27)
        self.assertAlmostEqual(pnl, 6.35, places=4)

        wed_roll = datetime(2026, 7, 1, 20, 0, tzinfo=timezone.utc)  # Wednesday
        self.assertEqual(wed_roll.weekday(), 2)
        blk_long, _ = is_triple_swap_blocked("EURUSD", "LONG", wed_roll, rr=2.0)
        blk_short, _ = is_triple_swap_blocked("EURUSD", "SHORT", wed_roll, rr=2.0)
        blk_high_rr, _ = is_triple_swap_blocked("EURUSD", "LONG", wed_roll, rr=3.5)
        self.assertTrue(blk_long)
        self.assertFalse(blk_short)
        self.assertFalse(blk_high_rr)

        ok_cost, _ = passes_cost_to_stop_filter("EURUSD", stop_dist=0.0025, current_spread=0.00014, max_cost_ratio=0.12)
        bad_cost, _ = passes_cost_to_stop_filter("EURUSD", stop_dist=0.0008, current_spread=0.00014, max_cost_ratio=0.12)
        self.assertTrue(ok_cost)
        self.assertFalse(bad_cost)

    def test_dynamic_pearson_correlation_and_time_stop(self) -> None:
        base_rets = [0.001 * ((i % 5) - 2) for i in range(40)]
        inv_rets = [-x for x in base_rets]
        ok_b, mult_b, _ = check_dynamic_pair_correlation("USDCAD", "LONG", base_rets, [("EURUSD", "LONG", base_rets)])
        self.assertFalse(ok_b)
        self.assertEqual(mult_b, 0.0)

        # Opposite positions on positively correlated pairs cancel directional overlap -> allowed!
        ok_opp, mult_opp, _ = check_dynamic_pair_correlation("USDCAD", "SHORT", base_rets, [("EURUSD", "LONG", base_rets)])
        self.assertTrue(ok_opp)
        self.assertEqual(mult_opp, 1.0)
        ok_same_inv, _, _ = check_dynamic_pair_correlation("USDCAD", "LONG", inv_rets, [("EURUSD", "LONG", base_rets)])
        self.assertTrue(ok_same_inv)

        self.assertTrue(should_trigger_time_stop(20, 0.15, max_stagnant_bars=20, stagnant_band_r=0.40))
        self.assertFalse(should_trigger_time_stop(20, 0.85, max_stagnant_bars=20, stagnant_band_r=0.40))

    def test_ranging_mean_reversion_and_hybrid_routing(self) -> None:
        # Bearish rejection above PDH/Asia High with strong upper wick + RSI >= 65 and R:R >= 1.8
        setup = detect_ranging_mean_reversion_setup(
            bar_open=1.0902,
            bar_high=1.0920,
            bar_low=1.0892,
            bar_close=1.0894,
            range_high=1.0905,
            range_low=1.0800,
            atr=0.0010,
            regime="RANGING",
            rsi_14=68.0,
            adr_consumed_pct=0.80,
        )
        self.assertIsNotNone(setup)
        assert setup is not None
        self.assertEqual(setup["side"], "SELL")
        self.assertGreaterEqual(setup["rr"], 1.8)

        self.assertEqual(route_decision_mode(0.55, False), "REJECT_FAST")
        self.assertEqual(route_decision_mode(0.86, False), "EXECUTE_FAST")
        self.assertEqual(route_decision_mode(0.86, True), "RUN_LLM_COUNCIL")
        self.assertEqual(route_decision_mode(0.75, False), "RUN_LLM_COUNCIL")

    def test_partial_tp_and_time_stop_in_execution_simulator(self) -> None:
        base_cfg = SystemConfig.forex_desk()
        cfg = SystemConfig(
            initial_equity_usd=110.0,
            risk=base_cfg.risk,
            trailing=base_cfg.trailing,
            profit_lock=base_cfg.profit_lock,
            loss_breathing=base_cfg.loss_breathing,
        )
        # Enable partial TP at +1.5R (50%) and verify execution runs cleanly on synthetic EURUSD bars
        from dataclasses import replace

        cfg = replace(
            cfg,
            strategy=replace(cfg.strategy, partial_tp_r=1.5, partial_tp_fraction=0.50, time_stop_bars=0),
        )
        bars = [
            Bar("EURUSD", "15m", 1_700_000_000 + i * 900, 1.1000, 1.1005, 1.0995, 1.1000, 100.0)
            for i in range(60)
        ]
        # Bar 52 rallies strongly (+35 pips -> hits +1.5R partial), Bar 54 hits +8R or drops back to BE
        bars[52] = Bar("EURUSD", "15m", bars[52].ts_utc, 1.1000, 1.1045, 1.1000, 1.1040, 200.0)
        bars[53] = Bar("EURUSD", "15m", bars[53].ts_utc, 1.1040, 1.1042, 1.1000, 1.1005, 150.0)
        atrs = [0.0010 for _ in bars]
        fired = [False]

        def sig(idx, bar, eq):
            if idx == 50 and not fired[0]:
                fired[0] = True
                return {
                    "symbol": "EURUSD",
                    "direction": "LONG",
                    "stop_loss": 1.0980,
                    "take_profit": 1.1160,
                    "target_rr": 8.0,
                    "size_oz": 1000.0,
                    "atr": 0.0010,
                    "reanchor_tp": True,
                }
            return None

        trades, _ = ExecutionSimulator(cfg, initial_equity=110.0).run(bars, sig, atrs, start_idx=48)
        self.assertEqual(len(trades), 1)
        self.assertGreater(trades[0].partial_realized_pnl_usd, 1.0)
        self.assertGreater(trades[0].net_pnl_usd, 0.5)

    def test_portfolio_simulator_multi_pair_chronological(self) -> None:
        from dataclasses import replace

        base_cfg = SystemConfig.forex_desk(initial_equity_usd=110.0)
        cfg = replace(
            base_cfg,
            strategy=replace(base_cfg.strategy, use_ratchet_compounding=True, use_pearson_correlation=False),
        )
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.db"
            store = MarketStore(db)
            # Build 90 bars of EURUSD & EURGBP in London Open/NY Killzone
            t0 = int(datetime(2026, 6, 1, 7, 0, tzinfo=timezone.utc).timestamp())
            eu_15, eg_15, eu_1h, eg_1h, eu_1d, eg_1d, gb_15 = [], [], [], [], [], [], []
            for i in range(90):
                ts = t0 + i * 900
                px_eu = 1.1000 + (0.0004 * max(0, i - 55))
                px_eg = 0.8500 + (0.0003 * max(0, i - 55))
                eu_15.append(Bar("EURUSD", "15m", ts, px_eu - 0.0001, px_eu + 0.0005, px_eu - 0.0004, px_eu, 100.0))
                eg_15.append(Bar("EURGBP", "15m", ts, px_eg - 0.0001, px_eg + 0.0004, px_eg - 0.0003, px_eg, 100.0))
                gb_15.append(Bar("GBPUSD", "15m", ts, 1.29, 1.29, 1.29, 1.29, 100.0))
            for i in range(40):
                ts_h = t0 - (30 - i) * 3600
                eu_1h.append(Bar("EURUSD", "1h", ts_h, 1.1000, 1.1010, 1.0990, 1.1005, 300.0))
                eg_1h.append(Bar("EURGBP", "1h", ts_h, 0.8500, 0.8508, 0.8492, 0.8503, 300.0))
            for i in range(15):
                ts_d = t0 - (15 - i) * 86400
                eu_1d.append(Bar("EURUSD", "1d", ts_d, 1.098, 1.102, 1.097, 1.101, 1000.0))
                eg_1d.append(Bar("EURGBP", "1d", ts_d, 0.848, 0.852, 0.847, 0.851, 1000.0))

            store.upsert_bars([*eu_15, *eg_15, *gb_15, *eu_1h, *eg_1h, *eu_1d, *eg_1d])

            from gold_ai_trader.agent.schemas import TradeProposal

            fired: set[str] = set()

            def mock_policy(structure, macro, news_cal, c, sym):
                px = float(structure["liquidity_and_session"]["current_price"])
                if sym not in fired and structure["as_of_ts"] >= t0 + 50 * 900:
                    fired.add(sym)
                    return TradeProposal("LONG", px, px - 0.0025, px + 0.0060, 0.85, "test", "inv", "SIG", ["TEST"], "quant_baseline")
                return TradeProposal("WAIT", px, px, px, 0.0, "wait", "none", "SIG", [], "quant_baseline")

            res = PortfolioSimulator(cfg).run(store, ("EURUSD", "EURGBP"), mock_policy)
            self.assertIn("overall", res)
            self.assertGreaterEqual(res["trades_count"], 1)

            # With max_open_positions=1 and simultaneous signals on EURUSD (conf=0.65) vs EURGBP (conf=0.90),
            # ranking must select EURGBP even though EURUSD comes first in the symbol list.
            cfg1 = replace(cfg, risk=replace(cfg.risk, max_open_positions=1))
            chosen_syms: list[str] = []

            def sim_policy(structure, macro, news_cal, c, sym):
                px = float(structure["liquidity_and_session"]["current_price"])
                if int(structure["as_of_ts"]) == t0 + 50 * 900:
                    conf = 0.90 if sym == "EURGBP" else 0.65
                    return TradeProposal("LONG", px, px - 0.0025, px + 0.0100, conf, f"{sym} sig", "inv", "SIG", ["SWEEP"], "quant_baseline")
                return TradeProposal("WAIT", px, px, px, 0.0, "wait", "none", "SIG", [], "quant_baseline")

            res1 = PortfolioSimulator(cfg1).run(store, ("EURUSD", "EURGBP"), sim_policy)
            chosen_syms = [yr_t for yr_t in res1["by_year_pnl_flow"].values()]
            self.assertGreaterEqual(res1["trades_count"], 1)
            res_eu_only = PortfolioSimulator(cfg1).run(store, ("EURUSD",), sim_policy)
            res_eg_only = PortfolioSimulator(cfg1).run(store, ("EURGBP",), sim_policy)
            self.assertEqual(res1["overall"]["net_pnl_usd"], res_eg_only["overall"]["net_pnl_usd"])
            self.assertNotEqual(res_eu_only["overall"]["net_pnl_usd"], res_eg_only["overall"]["net_pnl_usd"])

    def test_paper_broker_partial_tp_and_timestop_parity(self) -> None:
        from dataclasses import replace
        from gold_ai_trader.agent.paper_broker import PaperBroker

        # Legacy 1-stage 1.8R @ 50% backward compatibility
        base_cfg = SystemConfig.forex_desk(110.0)
        cfg_legacy = replace(
            base_cfg,
            strategy=replace(base_cfg.strategy, partial_tp_r=1.8, partial_tp_fraction=0.50, partial_tp_tiers=()),
        )
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "pb.db"
            store = MarketStore(db)
            broker = PaperBroker(db, cfg_legacy, initial_equity=110.0)
            t0 = int(datetime(2026, 6, 1, 8, 0, tzinfo=timezone.utc).timestamp())
            # Bar 0 open at 1.1000, SL 1.0975 (-25p), TP 1.1200 (+8R)
            # Bar 1 spikes +50p -> hits +1.8R partial (1.1045+), moves SL to BE +0.1R (1.1004)
            # Bar 2 returns to 1.1000 -> remainder exits near BE while partial gain stays banked!
            bars = [
                Bar("EURUSD", "15m", t0, 1.1000, 1.1005, 1.0998, 1.1002, 100.0),
                Bar("EURUSD", "15m", t0 + 900, 1.1002, 1.1052, 1.1000, 1.1048, 100.0),
                Bar("EURUSD", "15m", t0 + 1800, 1.1048, 1.1050, 1.0995, 1.1000, 100.0),
            ]
            store.upsert_bars(bars)
            broker.open_position("ep_pt", "EURUSD", "LONG", t0, 1.1000, 1.0975, 1.1200, 1000.0, 0.0010, 0.00014)
            res = broker.check_closures_and_waits(store, "EURUSD")
            self.assertEqual(len(res["closed_trades"]), 1)
            ct = res["closed_trades"][0]
            self.assertGreater(ct["net_pnl_usd"], 2.0)
            self.assertEqual(ct["exit_reason"], "STOP_LOSS")

        # 3-TP forex_desk parity: TP1 1.5R (33% -> BE +0.1R), TP2 3.0R (33% -> SL +1.5R), TP3 runner (34%)
        with tempfile.TemporaryDirectory() as td3:
            db3 = Path(td3) / "pb3.db"
            store3 = MarketStore(db3)
            broker3 = PaperBroker(db3, base_cfg, initial_equity=110.0)
            t0 = int(datetime(2026, 6, 1, 8, 0, tzinfo=timezone.utc).timestamp())
            # Risk 25p (SL 1.0975). TP1=1.10375 (+1.5R), TP2=1.1075 (+3.0R), locks SL at +1.5R (1.10375)
            bars3 = [
                Bar("EURUSD", "15m", t0, 1.1000, 1.1005, 1.0998, 1.1002, 100.0),
                Bar("EURUSD", "15m", t0 + 900, 1.1002, 1.1045, 1.1000, 1.1040, 100.0),
                Bar("EURUSD", "15m", t0 + 1800, 1.1040, 1.1082, 1.1038, 1.1078, 100.0),
            ]
            store3.upsert_bars(bars3)
            broker3.open_position("ep_3tp", "EURUSD", "LONG", t0, 1.1000, 1.0975, 1.1200, 1000.0, 0.0010, 0.00014)
            res3 = broker3.check_closures_and_waits(store3, "EURUSD")
            self.assertEqual(res3["closed_trades"], [])
            with broker3.connect() as conn:
                pos_row = dict(conn.execute("SELECT * FROM paper_positions WHERE episode_id = 'ep_3tp'").fetchone())
            self.assertEqual(int(pos_row["partial_done"]), 2)
            self.assertAlmostEqual(float(pos_row["size_oz"]), 340.0, places=2)
            self.assertGreaterEqual(float(pos_row["stop_loss"]), 1.10375 - 1e-6)
            self.assertGreater(float(pos_row["partial_pnl_usd"]), 3.5)


if __name__ == "__main__":
    unittest.main()
