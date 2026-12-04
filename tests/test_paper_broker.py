"""Unit tests for PaperBroker persistence, Bid/Ask fills, equity updates, and WAIT counterfactuals."""

import tempfile
import unittest
from pathlib import Path

from gold_ai_trader.agent.memory import CausalMemoryStore
from gold_ai_trader.agent.paper_broker import PaperBroker
from gold_ai_trader.agent.risk import RiskEnforcer
from gold_ai_trader.agent.schemas import TradeProposal
from gold_ai_trader.config import SystemConfig
from gold_ai_trader.data.store import Bar, MarketStore


class TestPaperBroker(unittest.TestCase):
    def test_open_and_close_paper_position_updates_equity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "pb.db"
            cfg = SystemConfig()
            store = MarketStore(db)
            broker = PaperBroker(db, cfg, initial_equity=10_000.0)

            base = 1791158400
            bars = [
                Bar("GC_F", "15m", base + i * 900, 3600.0, 3605.0, 3595.0, 3600.0, 100.0)
                for i in range(6)
            ]
            # Bar 3 dips, Bar 4 hits TP 3625
            bars[3] = Bar("GC_F", "15m", base + 3 * 900, 3600.0, 3602.0, 3592.0, 3599.0, 100.0)
            bars[4] = Bar("GC_F", "15m", base + 4 * 900, 3599.0, 3630.0, 3598.0, 3628.0, 100.0)
            store.upsert_bars(bars)

            broker.open_position(
                episode_id="ep_tp_1",
                symbol="GC_F",
                direction="LONG",
                entry_ts=bars[2].ts_utc,
                mid_price=3600.0,
                stop_loss=3585.0,
                take_profit=3625.0,
                size_oz=2.0,
                atr_at_entry=10.0,
                spread_usd=0.30,
            )

            res = broker.check_closures_and_waits(store, "GC_F")
            self.assertEqual(len(res["closed_trades"]), 1)
            ct = res["closed_trades"][0]
            self.assertEqual(ct["exit_reason"], "TAKE_PROFIT")
            self.assertGreater(ct["net_pnl_usd"], 0.0)
            self.assertGreater(ct["mae_atr"], 0.7)
            self.assertGreater(ct["mfe_atr"], 2.4)

            acct = broker.get_account_state(bars[-1].ts_utc + 900)
            self.assertGreater(acct["current_equity_usd"], 10_000.0)
            self.assertEqual(acct["open_positions"], 0)

    def test_matured_wait_counterfactual_detected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "wait.db"
            cfg = SystemConfig()
            store = MarketStore(db)
            mem = CausalMemoryStore(db)
            broker = PaperBroker(db, cfg)

            base = 1791158400
            bars = [
                Bar("GC_F", "15m", base + i * 900, 3600.0, 3620.0 if i == 5 else 3604.0, 3596.0, 3600.0, 100.0)
                for i in range(20)
            ]
            store.upsert_bars(bars)

            prop = TradeProposal("WAIT", 3600.0, 3600.0, 3600.0, 0.0, "wait", "none", "SIG")
            verdict = RiskEnforcer(cfg).validate(prop, 10_000.0, 10_000.0, 0.0, 10.0, 0.3, "CLEAR")
            mem.record_episode("ep_w1", base, "GC_F", {"structure": {"timeframes": {"1d": {"bias": "NEUTRAL"}, "4h": {"bias": "NEUTRAL"}}, "liquidity_and_session": {"session": "ASIA"}, "sweep_mss": {"signal": "NONE"}}}, prop, verdict)

            res = broker.check_closures_and_waits(store, "GC_F")
            self.assertEqual(len(res["matured_waits"]), 1)
            self.assertEqual(res["matured_waits"][0]["episode_id"], "ep_w1")
            self.assertGreater(res["matured_waits"][0]["up_atr_4h"], 1.0)

    def test_pending_limit_order_fills_and_captures_100pips_on_10usd_account(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "pend.db"
            cfg = SystemConfig()
            store = MarketStore(db)
            broker = PaperBroker(db, cfg, initial_equity=10.0)
            base = 1791158400

            broker.place_pending_order(
                episode_id="ep_pend_1",
                symbol="PAXGUSDT",
                direction="LONG",
                created_ts=base,
                limit_price=3652.5,
                stop_loss=3645.5,
                take_profit=3673.0,
                size_oz=0.01,
                atr_at_entry=3.0,
            )
            # Price hasn't dipped to 3652.5 yet
            self.assertEqual(broker.check_live_pending_fills("PAXGUSDT", 3657.0, 3657.1, base + 60), [])
            # Price dips into limit order
            filled = broker.check_live_pending_fills("PAXGUSDT", 3652.4, 3652.5, base + 120)
            self.assertEqual(len(filled), 1)
            self.assertEqual(filled[0]["entry_fill"], 3652.5)

            # Future bar hits TP 3673.0 (+205 pips)
            bars = [
                Bar("PAXGUSDT", "15m", base + 900, 3653.0, 3675.0, 3651.0, 3674.0, 50.0),
            ]
            store.upsert_bars(bars)
            res = broker.check_closures_and_waits(store, "PAXGUSDT")
            self.assertEqual(len(res["closed_trades"]), 1)
            self.assertEqual(res["closed_trades"][0]["exit_reason"], "TAKE_PROFIT")
            acct = broker.get_account_state(base + 1800)
            self.assertGreater(acct["current_equity_usd"], 10.18)


if __name__ == "__main__":
    unittest.main()
