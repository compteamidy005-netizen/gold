"""Unit tests for RiskEnforcer invariants, counterfactual WAIT audit, and anti-regression rule gate."""

import tempfile
import unittest
from pathlib import Path

from gold_ai_trader.agent.memory import CausalMemoryStore
from gold_ai_trader.agent.risk import RiskEnforcer, classify_entry_execution
from gold_ai_trader.agent.schemas import CausalPostMortem, TradeProposal
from gold_ai_trader.config import SystemConfig


class TestMemoryAndRisk(unittest.TestCase):
    def test_risk_enforcer_blocks_violations(self) -> None:
        rf = RiskEnforcer(SystemConfig())
        prop = TradeProposal("LONG", 3600.0, 3598.0, 3605.0, 0.8, "tight stop", "inv", "SIG")
        # Stop=2$ vs ATR=10$ (0.2x ATR < 0.8x min) -> MUST reject!
        v_tight = rf.validate(prop, 10_000.0, 10_000.0, 0.0, atr_15m=10.0, current_spread_usd=0.3, calendar_status="CLEAR")
        self.assertFalse(v_tight.approved)
        self.assertTrue(any("STOP_INSIDE_NOISE" in r for r in v_tight.rejection_reasons))

        # Valid geometry & stop=15$ (1.5x ATR), TP=3630$ (R:R=2.0), but PRE_NEWS_BLACKOUT -> MUST reject!
        prop_ok = TradeProposal("LONG", 3600.0, 3585.0, 3630.0, 0.8, "clean", "inv", "SIG")
        v_news = rf.validate(prop_ok, 10_000.0, 10_000.0, 0.0, atr_15m=10.0, current_spread_usd=0.3, calendar_status="PRE_NEWS_BLACKOUT")
        self.assertFalse(v_news.approved)

        # Valid all-clear -> approves with risk <= 1%
        v_ok = rf.validate(prop_ok, 10_000.0, 10_000.0, 0.0, atr_15m=10.0, current_spread_usd=0.3, calendar_status="CLEAR")
        self.assertTrue(v_ok.approved)
        self.assertLessEqual(v_ok.risk_pct, 0.01)
        self.assertGreater(v_ok.size_oz, 0.0)

    def test_ten_dollar_micro_account_survival_guards(self) -> None:
        rf = RiskEnforcer(SystemConfig())
        # 1. Valid A+ setup on $10 equity: capped at <= 1% risk ($0.10) and <= 8x leverage ($80 notional)
        prop_a = TradeProposal("LONG", 3650.0, 3642.0, 3666.0, 0.80, "A+ setup", "inv", "SIG")
        v = rf.validate(prop_a, 10.0, 10.0, 0.0, atr_15m=5.0, current_spread_usd=0.05, calendar_status="CLEAR")
        self.assertTrue(v.approved)
        self.assertLessEqual(v.risk_usd, 0.10)
        self.assertLessEqual(v.size_oz * 3650.0, 80.0 + 1e-6)
        self.assertGreaterEqual(v.size_oz, 0.0001)

        # 2. Tight stop on $10 account triggers leverage cap instead of 25x over-leverage (TP >= 100 pips)
        prop_tight = TradeProposal("LONG", 3650.0, 3647.5, 3660.0, 0.90, "tight valid 100p", "inv", "SIG")
        v_lev = rf.validate(prop_tight, 10.0, 10.0, 0.0, atr_15m=2.5, current_spread_usd=0.05, calendar_status="CLEAR")
        self.assertTrue(v_lev.approved)
        self.assertLessEqual(v_lev.size_oz * 3650.0, 80.0 + 1e-3)
        self.assertLessEqual(v_lev.risk_usd, 0.10)

        # 2b. Small 30-pip scalp ($3.00 TP move) is rejected (< 100 pips minimum)
        prop_scalp = TradeProposal("LONG", 3650.0, 3648.5, 3653.0, 0.85, "30-pip scalp", "inv", "SIG")
        v_scalp = rf.validate(prop_scalp, 10.0, 10.0, 0.0, atr_15m=1.5, current_spread_usd=0.05, calendar_status="CLEAR")
        self.assertFalse(v_scalp.approved)
        self.assertTrue(any("TARGET_TOO_SMALL_NO_SCALP" in r for r in v_scalp.rejection_reasons))

        # 3. Low confidence (< 0.65) is rejected
        prop_low = TradeProposal("LONG", 3650.0, 3642.0, 3666.0, 0.55, "low conf", "inv", "SIG")
        v_low = rf.validate(prop_low, 10.0, 10.0, 0.0, atr_15m=5.0, current_spread_usd=0.05, calendar_status="CLEAR")
        self.assertFalse(v_low.approved)
        self.assertTrue(any("LOW_CONFIDENCE" in r for r in v_low.rejection_reasons))

        # 4. Daily loss killswitch (-$0.25 on $10 = -2.5%) & Total drawdown floor ($9.00)
        v_day = rf.validate(prop_a, 9.75, 10.0, -0.25, atr_15m=5.0, current_spread_usd=0.05, calendar_status="CLEAR")
        self.assertFalse(v_day.approved)
        self.assertTrue(any("DAILY_LOSS_KILLSWITCH" in r for r in v_day.rejection_reasons))

        v_dd = rf.validate(prop_a, 9.00, 10.0, 0.0, atr_15m=5.0, current_spread_usd=0.05, calendar_status="CLEAR")
        self.assertFalse(v_dd.approved)
        self.assertTrue(any("TOTAL_DRAWDOWN_LIMIT_HIT" in r for r in v_dd.rejection_reasons))

    def test_anti_regression_rule_promotion_and_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = CausalMemoryStore(Path(td) / "mem.db")
            rf = RiskEnforcer(SystemConfig())
            ctx_bad = {"structure": {"timeframes": {"1d": {"bias": "BEARISH"}, "4h": {"bias": "BEARISH"}}, "liquidity_and_session": {"session": "ASIA"}, "sweep_mss": {"signal": "BULLISH_SWEEP_MSS"}}}
            ctx_good = {"structure": {"timeframes": {"1d": {"bias": "BULLISH"}, "4h": {"bias": "BULLISH"}}, "liquidity_and_session": {"session": "LONDON_OPEN"}, "sweep_mss": {"signal": "BULLISH_SWEEP_MSS"}}}

            # Record 6 losing LONGs in ASIA and 6 winning LONGs in LONDON_OPEN
            for i in range(6):
                ep = f"bad_{i}"
                p = TradeProposal("LONG", 3600.0, 3585.0, 3630.0, 0.8, "t", "inv", "NORMAL_INVERSE|ASIA")
                v = rf.validate(p, 10_000.0, 10_000.0, 0.0, 10.0, 0.3, "CLEAR")
                mem.record_episode(ep, 1000 + i * 100, "GC_F", ctx_bad, p, v)
                mem.finalize_trade_episode(ep, -100.0, -1.0, 1.5, 0.2, CausalPostMortem(ep, "BAD_TIMING_SL_HUNT", False, "d", "s", "Avoid ASIA longs"))

            for i in range(6):
                ep = f"good_{i}"
                p = TradeProposal("LONG", 3600.0, 3585.0, 3630.0, 0.8, "t", "inv", "NORMAL_INVERSE|LONDON_OPEN")
                v = rf.validate(p, 10_000.0, 10_000.0, 0.0, 10.0, 0.3, "CLEAR")
                mem.record_episode(ep, 2000 + i * 100, "GC_F", ctx_good, p, v)
                mem.finalize_trade_episode(ep, 200.0, 2.0, 0.4, 2.5, CausalPostMortem(ep, "GOOD_PROCESS_WIN", True, "d", "s", "Keep London"))

            # Candidate blocking ASIA -> improves expectancy from +0.5R to +2.0R -> MUST PROMOTE
            mem.add_candidate_rule("R_NO_ASIA", 5000, "ASIA", "Block ASIA entries", "ASIA lost -1.0R", {"session": "ASIA"})
            res_good = mem.evaluate_and_promote_rule("R_NO_ASIA", min_affected_trades=5)
            self.assertTrue(res_good["promoted"])
            self.assertEqual(res_good["status"], "ACTIVE")

            # Candidate blocking LONDON_OPEN -> destroys winning trades -> MUST REVOKE!
            mem.add_candidate_rule("R_NO_LONDON", 5001, "LONDON_OPEN", "Bad rule", "Test revocation", {"session": "LONDON_OPEN"})
            res_bad = mem.evaluate_and_promote_rule("R_NO_LONDON", min_affected_trades=5)
            self.assertFalse(res_bad["promoted"])
            self.assertEqual(res_bad["status"], "REVOKED")

    def test_forward_readiness_excludes_walkforward_and_gates_live(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = CausalMemoryStore(Path(td) / "fwd.db")
            rf = RiskEnforcer(SystemConfig())
            ctx = {"structure": {"timeframes": {"1d": {"bias": "BULLISH"}, "4h": {"bias": "BULLISH"}}, "liquidity_and_session": {"session": "LONDON_OPEN"}, "sweep_mss": {"signal": "BULLISH_SWEEP_MSS"}}}
            # Seed 30 historical walkforward trades (must NOT count as live forward)
            for i in range(30):
                ep = f"hist_{i}"
                p = TradeProposal("LONG", 3650.0, 3640.0, 3672.0, 0.8, "h", "inv", "SIG", [], "historical_walkforward")
                v = rf.validate(p, 10.0, 10.0, 0.0, 5.0, 0.1, "CLEAR")
                mem.record_episode(ep, 1000 + i, "PAXGUSDT", ctx, p, v)
                mem.finalize_trade_episode(ep, 0.22, 2.2, 0.3, 2.5, CausalPostMortem(ep, "GOOD_PROCESS_WIN", True, "d", "s", "l"))
            rd0 = mem.get_forward_readiness(min_trades=5)
            self.assertEqual(rd0["closed_forward_trades"], 0)
            self.assertFalse(rd0["ready_for_real_capital"])

            # Add 5 real forward wins -> unlocks ready_for_real_capital when min_trades=5
            for i in range(5):
                ep = f"live_{i}"
                p = TradeProposal("LONG", 3650.0, 3640.0, 3672.0, 0.8, "live", "inv", "SIG", [], "antigravity_live_brain")
                v = rf.validate(p, 10.0, 10.0, 0.0, 5.0, 0.1, "CLEAR")
                mem.record_episode(ep, 2000 + i, "PAXGUSDT", ctx, p, v)
                mem.finalize_trade_episode(ep, 0.20, 2.0, 0.3, 2.4, CausalPostMortem(ep, "GOOD_PROCESS_WIN", True, "d", "s", "l"))
            rd1 = mem.get_forward_readiness(min_trades=5)
            self.assertEqual(rd1["closed_forward_trades"], 5)
            self.assertTrue(rd1["ready_for_real_capital"])
            self.assertEqual(rd1["status"], "READY_FOR_LIVE")

    def test_entry_drift_classifier_and_equity_curve_scaling(self) -> None:
        ok_mkt, mode_mkt, _ = classify_entry_execution(3650.5, 3650.0, atr=4.0)
        self.assertTrue(ok_mkt)
        self.assertEqual(mode_mkt, "MARKET")

        ok_pend, mode_pend, _ = classify_entry_execution(3646.0, 3650.0, atr=4.0)
        self.assertTrue(ok_pend)
        self.assertEqual(mode_pend, "PENDING")

        ok_bad, mode_bad, _ = classify_entry_execution(3600.0, 3650.0, atr=4.0)
        self.assertFalse(ok_bad)
        self.assertEqual(mode_bad, "REJECT")

        rf = RiskEnforcer(SystemConfig())
        prop = TradeProposal("LONG", 3650.0, 3640.0, 3680.0, 0.80, "scaled", "inv", "SIG")
        v_full = rf.validate(prop, 10.0, 10.0, 0.0, atr_15m=5.0, current_spread_usd=0.05, calendar_status="CLEAR")
        v_half = rf.validate(prop, 9.60, 10.0, 0.0, atr_15m=5.0, current_spread_usd=0.05, calendar_status="CLEAR")
        v_pause = rf.validate(prop, 9.15, 10.0, 0.0, atr_15m=5.0, current_spread_usd=0.05, calendar_status="CLEAR")
        self.assertTrue(v_full.approved)
        self.assertTrue(v_half.approved)
        self.assertLess(v_half.risk_pct, v_full.risk_pct * 0.6)
        self.assertFalse(v_pause.approved)
        self.assertTrue(any("EQUITY_CURVE_PAUSE" in r for r in v_pause.rejection_reasons))


if __name__ == "__main__":
    unittest.main()
