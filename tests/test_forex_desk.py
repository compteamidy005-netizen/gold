"""Unit and integration tests for EURUSD & USDJPY forex desk, dynamic quality risk, and JPY->USD PnL."""

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from gold_ai_trader.agent.orchestrator import (
    quant_baseline_policy,
    rank_and_filter_simultaneous_signals,
    score_trade_candidate,
)
from gold_ai_trader.agent.paper_broker import PaperBroker
from gold_ai_trader.agent.risk import AdaptivePeriodGuard, RiskEnforcer, evaluate_live_position_protection
from gold_ai_trader.agent.schemas import TradeProposal
from gold_ai_trader.config import SystemConfig, compute_price_pnl_usd
from gold_ai_trader.data.store import Bar, MarketStore
from gold_ai_trader.engine.mtf import CausalMTFBuilder
from gold_ai_trader.engine.quant_tools import analyze_macro_regime, analyze_structure_mtf
from gold_ai_trader.termux_panel import SYMBOLS, render_termux_panel


class TestForexDesk(unittest.TestCase):
    def test_symbols_default_to_specialized_6_validated_pairs(self) -> None:
        self.assertEqual(SYMBOLS, ["EURUSD", "USDCAD", "USDJPY", "EURGBP", "EURJPY", "GBPUSD"])

    def test_forex_desk_killzones_and_be_1r_policy(self) -> None:
        cfg = SystemConfig.forex_desk()
        self.assertEqual(cfg.initial_equity_usd, 110.0)
        self.assertEqual(cfg.risk.max_open_positions, 4)
        self.assertEqual(cfg.risk.max_risk_per_trade_pct, 0.035)
        self.assertEqual(cfg.trailing.be_trigger_r, 1.8)
        self.assertEqual(cfg.trailing.lock_trigger_r, 2.5)
        self.assertEqual(cfg.trailing.lock_profit_r, 1.10)
        self.assertEqual(cfg.trailing.runner_tiers, ((2.5, 1.10), (4.0, 2.50), (6.0, 4.20)))

        base_struct = {
            "timeframes": {
                "1w": {"bias": "BULLISH"},
                "1d": {"bias": "BULLISH"},
                "4h": {"bias": "BULLISH"},
                "1h": {"bias": "BULLISH"},
                "15m": {"bias": "BULLISH"},
            },
            "liquidity_and_session": {
                "session": "LONDON_OPEN",
                "current_price": 1.09200,
                "atr_budget_used_pct": 40.0,
            },
            "sweep_mss": {
                "signal": "BULLISH_SWEEP_MSS",
                "swept_pool": "ASIA_LOW",
                "sweep_extreme": 1.09080,
                "displacement_atr": 1.1,
                "atr_15m": 0.00080,
            },
            "asia_breakout": {"signal": "NONE"},
        }
        macro = {"regime": "NORMAL_INVERSE", "macro_divergence": "NONE", "changes_24h_pct": {"dxy": -0.20}}
        cal = {"calendar_status": "CLEAR"}

        # 1. LONDON_OPEN + aligned SWEEP_MSS -> approved LONG with high confluence (>= 0.85) & 8.0R runner TP
        p_ok = quant_baseline_policy(base_struct, macro, cal, cfg, symbol="EURUSD")
        self.assertEqual(p_ok.action, "LONG")
        self.assertGreaterEqual(p_ok.confidence, 0.85)
        self.assertGreaterEqual((p_ok.take_profit - p_ok.entry_price) / (p_ok.entry_price - p_ok.stop_loss), 7.99)

        # 2. ASIA or LONDON_MID dead chop -> blocked WAIT on Forex
        for dead_sess in ("ASIA", "LONDON_MID"):
            s_dead = {**base_struct, "liquidity_and_session": {**base_struct["liquidity_and_session"], "session": dead_sess}}
            p_dead = quant_baseline_policy(s_dead, macro, cal, cfg, symbol="USDJPY")
            self.assertEqual(p_dead.action, "WAIT", f"{dead_sess} must be blocked on Forex")

        # 3. Raw ASIA_BREAKOUT blocked on EURUSD/AUDUSD (negative over 11M HistData); specialized LONDON_ORB approved on USDCAD
        s_brk = {
            **base_struct,
            "sweep_mss": {"signal": "NONE", "atr_15m": 0.00080},
            "asia_breakout": {"signal": "BULLISH_ASIA_BREAK", "break_level": 1.0915, "stop_anchor": 1.0905, "displacement_atr": 1.2, "volume_ratio": 1.0},
        }
        self.assertEqual(quant_baseline_policy(s_brk, macro, cal, cfg, symbol="AUDUSD").action, "WAIT")
        self.assertEqual(quant_baseline_policy(s_brk, macro, cal, cfg, symbol="EURUSD").action, "WAIT")
        p_cad_orb = quant_baseline_policy(s_brk, macro, cal, cfg, symbol="USDCAD")
        self.assertEqual(p_cad_orb.action, "LONG")
        self.assertEqual(p_cad_orb.rules_applied, ["SA_LONDON_ORB_SPECIALIZED"])

        # 4. Double NEUTRAL D1 & H4 -> blocked WAIT on Forex
        s_neut = {
            **base_struct,
            "timeframes": {**base_struct["timeframes"], "1d": {"bias": "NEUTRAL"}, "4h": {"bias": "NEUTRAL"}},
        }
        self.assertEqual(quant_baseline_policy(s_neut, macro, cal, cfg, symbol="EURUSD").action, "WAIT")

        # 5. VOLATILITY_SHOCK or ATR > 105% or D1=NEUTRAL & H4!=H1 -> blocked WAIT
        s_shock = {**base_struct, "market_regime": {"regime": "VOLATILITY_SHOCK"}}
        self.assertEqual(quant_baseline_policy(s_shock, macro, cal, cfg, symbol="EURUSD").action, "WAIT")
        s_atr = {**base_struct, "liquidity_and_session": {**base_struct["liquidity_and_session"], "atr_budget_used_pct": 110.0}}
        self.assertEqual(quant_baseline_policy(s_atr, macro, cal, cfg, symbol="EURUSD").action, "WAIT")
        s_split = {**base_struct, "timeframes": {**base_struct["timeframes"], "1d": {"bias": "NEUTRAL"}, "4h": {"bias": "BULLISH"}, "1h": {"bias": "BEARISH"}}}
        self.assertEqual(quant_baseline_policy(s_split, macro, cal, cfg, symbol="EURUSD").action, "WAIT")

        # 6. Delayed 2h Sweep+MSS fires when signal == NONE and delayed_signal is valid
        s_del = {
            **base_struct,
            "sweep_mss": {
                "signal": "NONE",
                "delayed_signal": "BULLISH_DELAYED_SWEEP",
                "delayed_pool": "PDL",
                "delayed_extreme": 1.09080,
                "displacement_atr": 0.7,
                "atr_15m": 0.00080,
            },
        }
        p_del = quant_baseline_policy(s_del, macro, cal, cfg, symbol="EURUSD")
        self.assertEqual(p_del.action, "LONG")
        self.assertEqual(p_del.rules_applied, ["ST1_DELAYED_2H_SWEEP_MSS"])

        # 7. Compression Breakout strict fires on USDJPY when 1D==4H==1H aligned
        s_comp = {
            **base_struct,
            "liquidity_and_session": {"session": "LONDON_OPEN", "current_price": 159.500, "atr_budget_used_pct": 40.0},
            "sweep_mss": {"signal": "NONE", "atr_15m": 0.150},
            "compression_breakout": {"signal": "BULLISH_COMP_BREAK", "stop_anchor": 159.250, "atr_15m": 0.150},
        }
        p_comp = quant_baseline_policy(s_comp, macro, cal, cfg, symbol="USDJPY")
        self.assertEqual(p_comp.action, "LONG")
        self.assertEqual(p_comp.rules_applied, ["SA_COMP_BREAK_STRICT"])

        # 8. JPY Cross (EURJPY) exact JPY->USD PnL conversion
        pnl_jpy_cross = compute_price_pnl_usd("EURJPY", "LONG", 174.000, 174.500, 1000.0, quote_usd_rate=1.0 / 160.0)
        self.assertAlmostEqual(pnl_jpy_cross, 500.0 / 160.0, places=4)

    def test_dynamic_quality_risk_scales_from_2_5pct_to_3_5pct_on_110usd(self) -> None:
        cfg = SystemConfig.forex_desk()
        rf = RiskEnforcer(cfg)

        # Standard B (conf=0.65) -> 2.5% * 0.60x = 1.5% ($1.65 on $110)
        p_a = TradeProposal("LONG", 1.09200, 1.09050, 1.09550, 0.65, "A", "inv", "SIG")
        v_a = rf.validate(p_a, 110.0, 110.0, 0.0, atr_15m=0.0010, current_spread_usd=0.00014, calendar_status="CLEAR", symbol="EURUSD")
        self.assertTrue(v_a.approved)
        self.assertAlmostEqual(v_a.risk_pct, 0.015, delta=0.002)

        # Strong A (conf=0.80) -> scaled cleanly at 1.00x (between 2.5% and 3.5%)
        p_ap = TradeProposal("LONG", 1.09200, 1.09050, 1.09550, 0.80, "A+", "inv", "SIG")
        v_ap = rf.validate(p_ap, 110.0, 110.0, 0.0, atr_15m=0.0010, current_spread_usd=0.00014, calendar_status="CLEAR", symbol="EURUSD")
        self.assertTrue(v_ap.approved)
        self.assertGreater(v_ap.risk_pct, v_a.risk_pct)
        self.assertLess(v_ap.risk_pct, 0.034)

        # Exceptional A++ (conf=0.92) -> 3.5% * 1.25x = 4.375% (~$4.81 on $110)
        p_app = TradeProposal("LONG", 1.09200, 1.09050, 1.09550, 0.92, "A++", "inv", "SIG")
        v_app = rf.validate(p_app, 110.0, 110.0, 0.0, atr_15m=0.0010, current_spread_usd=0.00014, calendar_status="CLEAR", symbol="EURUSD")
        self.assertTrue(v_app.approved)
        self.assertAlmostEqual(v_app.risk_pct, 0.0438, delta=0.003)
        self.assertLessEqual(v_app.risk_usd, 5.001)

        # Drawdown scaling tapers risk gracefully instead of locking after one 15% drawdown
        v_dd15 = rf.validate(p_app, 93.5, 110.0, 0.0, atr_15m=0.0010, current_spread_usd=0.00014, calendar_status="CLEAR", symbol="EURUSD")
        self.assertTrue(v_dd15.approved)
        self.assertLess(v_dd15.risk_pct, 0.025)

        # Scalp < 25 pips on EURUSD is rejected
        p_scalp = TradeProposal("LONG", 1.09200, 1.09120, 1.09380, 0.90, "scalp", "inv", "SIG")
        v_scalp = rf.validate(p_scalp, 110.0, 110.0, 0.0, atr_15m=0.0008, current_spread_usd=0.00014, calendar_status="CLEAR", symbol="EURUSD")
        self.assertFalse(v_scalp.approved)
        self.assertTrue(any("TARGET_TOO_SMALL_NO_SCALP" in r for r in v_scalp.rejection_reasons))

    def test_usdjpy_and_usdcad_sizing_and_usd_pnl_conversion(self) -> None:
        cfg = SystemConfig.forex_desk()
        rf = RiskEnforcer(cfg)
        # USDJPY @ 159.500, SL = 159.300 (-20 pips), TP = 160.100 (+60 pips, 3.0R), $110 equity, A++ 1.25x risk ($4.81)
        prop = TradeProposal("LONG", 159.500, 159.300, 160.100, 0.90, "A++ JPY", "inv", "SIG")
        v = rf.validate(prop, 110.0, 110.0, 0.0, atr_15m=0.150, current_spread_usd=0.016, calendar_status="CLEAR", symbol="USDJPY")
        self.assertTrue(v.approved)
        # $4.81 risk with 0.20 JPY stop at 159.50 -> ~3,838 units (~35x lev <= 150x)
        self.assertGreater(v.size_oz, 3600.0)
        self.assertLess(v.size_oz, 4050.0)
        self.assertAlmostEqual(v.risk_usd, 4.81, delta=0.05)

        # USDCAD @ 1.40000, SL = 1.39700 (-30 pips), TP = 1.40700 (+70 pips, 2.33R), $110 equity, A++ 1.25x risk
        prop_cad = TradeProposal("LONG", 1.40000, 1.39700, 1.40700, 0.90, "A++ CAD", "inv", "SIG")
        v_cad = rf.validate(prop_cad, 110.0, 110.0, 0.0, atr_15m=0.0018, current_spread_usd=0.00018, calendar_status="CLEAR", symbol="USDCAD")
        self.assertTrue(v_cad.approved)
        self.assertGreater(v_cad.size_oz, 2100.0)
        self.assertLess(v_cad.size_oz, 2400.0)

        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "fx.db"
            store = MarketStore(db)
            broker = PaperBroker(db, cfg, initial_equity=110.0)
            base = 1791158400
            bars = [Bar("USDJPY", "15m", base + i * 900, 159.50, 159.60, 159.40, 159.50, 0.0) for i in range(4)]
            bars[3] = Bar("USDJPY", "15m", base + 3 * 900, 159.55, 160.15, 159.45, 160.12, 0.0)
            store.upsert_bars(bars)

            broker.open_position("ep_jpy", "USDJPY", "LONG", bars[1].ts_utc, 159.500, 159.300, 160.100, v.size_oz, 0.150, 0.016)
            res = broker.check_closures_and_waits(store, "USDJPY")
            self.assertEqual(len(res["closed_trades"]), 1)
            ct = res["closed_trades"][0]
            self.assertEqual(ct["exit_reason"], "TAKE_PROFIT")
            # Direct TP from bar 3 hits +3.0R on ~$4.81 risk -> ~$13.2-$15.0 USD (exact USD conversion, NOT raw JPY!)
            self.assertGreater(ct["net_pnl_usd"], 12.5)
            self.assertLess(ct["net_pnl_usd"], 15.5)

    def test_forex_structure_precision_and_macro_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = MarketStore(Path(td) / "m.db")
            base_ts = 1791158400
            eur_b, jpy_b, dxy_b, us10_b = [], [], [], []
            for i in range(60):
                ts = base_ts + i * 3600
                wave = 0.003 if i % 2 == 0 else -0.002
                dxy_p = 100.0 * (1.0 + 0.0005 * i + wave)
                eur_p = 1.10000 * (1.0 - 0.0004 * i - wave)
                jpy_p = 155.000 * (1.0 + 0.0004 * i + wave)
                eur_b.append(Bar("EURUSD", "1h", ts, eur_p, eur_p + 0.0006, eur_p - 0.0006, eur_p, 0.0))
                jpy_b.append(Bar("USDJPY", "1h", ts, jpy_p, jpy_p + 0.08, jpy_p - 0.08, jpy_p, 0.0))
                dxy_b.append(Bar("DXY", "1h", ts, dxy_p, dxy_p + 0.05, dxy_p - 0.05, dxy_p, 100.0))
                us10_b.append(Bar("US10Y", "1h", ts, 4.1, 4.12, 4.08, 4.1, 10.0))
            store.upsert_bars(eur_b + jpy_b + dxy_b + us10_b)

            m_eur = analyze_macro_regime(store, "EURUSD", base_ts + 60 * 3600)
            m_jpy = analyze_macro_regime(store, "USDJPY", base_ts + 60 * 3600)
            self.assertEqual(m_eur["regime"], "NORMAL_INVERSE")
            self.assertEqual(m_jpy["regime"], "NORMAL_USD_ALIGNED")

            mtf_eur = CausalMTFBuilder("EURUSD", eur_b)
            st_eur = analyze_structure_mtf(mtf_eur.snapshot(base_ts + 60 * 3600), SystemConfig.forex_desk())
            self.assertGreater(st_eur["timeframes"]["1h"]["atr"], 0.0005)
            self.assertLess(st_eur["timeframes"]["1h"]["atr"], 0.01)
            self.assertNotEqual(st_eur["timeframes"]["1h"]["atr"], round(st_eur["timeframes"]["1h"]["atr"], 2))

    def test_render_termux_panel_eurusd_and_usdjpy_mobile_widths(self) -> None:
        cfg = SystemConfig.forex_desk()
        for sym in ("EURUSD", "USDJPY"):
            for w in (46, 54, 80, 110):
                out = render_termux_panel(symbol=sym, cfg=cfg, with_live_quote=False, use_color=False, width=w)
                self.assertIn(sym, out)
                self.assertIn("STRUCTURE MTF", out)
                max_line = max(len(line) for line in out.splitlines())
                self.assertLessEqual(max_line, w, f"{sym} overflow at width={w}: {max_line} > {w}")

    def test_simultaneous_signal_ranking_and_daily_goal_filter(self) -> None:
        p_low = TradeProposal("LONG", 1.1000, 1.0970, 1.1090, 0.68, "eu", "inv", "S", ["SWEEP"], "quant")
        p_high = TradeProposal("LONG", 160.00, 159.50, 163.00, 0.86, "ej", "inv", "S", ["SWEEP", "LIMIT50"], "quant")
        p_mid = TradeProposal("SHORT", 1.2700, 1.2735, 1.2490, 0.78, "gu", "inv", "S", ["SWEEP", "LIMIT50"], "quant")

        sc_low = score_trade_candidate(p_low, atr=0.0020, spread=0.00014, cal_status="CLEAR", has_pair_news=False)
        sc_high = score_trade_candidate(p_high, atr=0.35, spread=0.020, cal_status="POST_NEWS_REACTION_WINDOW", has_pair_news=True)
        self.assertGreater(sc_high, sc_low)

        cands = [
            {"symbol": "EURUSD", "proposal": p_low, "atr": 0.0020, "spread": 0.00014, "cal_status": "CLEAR", "has_pair_news": False},
            {"symbol": "EURJPY", "proposal": p_high, "atr": 0.35, "spread": 0.020, "cal_status": "POST_NEWS_REACTION_WINDOW", "has_pair_news": True},
            {"symbol": "GBPUSD", "proposal": p_mid, "atr": 0.0025, "spread": 0.00018, "cal_status": "CLEAR", "has_pair_news": True},
        ]
        # List starts with EURUSD, but ranked slots must pick EURJPY (#1) then GBPUSD (#2)
        ranked = rank_and_filter_simultaneous_signals(cands, max_slots=2, daily_realized_pnl_usd=0.0, daily_soft_target_usd=5.0)
        self.assertEqual([c["symbol"] for c in ranked], ["EURJPY", "GBPUSD"])

        # At >= 70% of $5 daily goal ($3.80), only A+ (>= 0.80 confidence) survives -> EURJPY only
        aplus = rank_and_filter_simultaneous_signals(cands, max_slots=3, daily_realized_pnl_usd=3.80, daily_soft_target_usd=5.0)
        self.assertEqual([c["symbol"] for c in aplus], ["EURJPY"])

        # Once $5.00 daily goal is reached, new speculative entries stop
        halted = rank_and_filter_simultaneous_signals(cands, max_slots=3, daily_realized_pnl_usd=5.10, daily_soft_target_usd=5.0)
        self.assertEqual(halted, [])

    def test_live_position_protection_spread_and_news_exit(self) -> None:
        # 1. Spread shock closes flat/losing position; locks BE when already >= +0.50R
        prot_close = evaluate_live_position_protection(
            symbol="EURUSD", direction="LONG", entry_fill=1.1000, current_price=1.0998,
            current_sl=1.0975, initial_stop_loss=1.0975, current_spread=0.0009,
        )
        self.assertEqual(prot_close["action"], "CLOSE_NOW")
        self.assertEqual(prot_close["reason"], "LIQUIDITY_SPREAD_EXIT")

        prot_be = evaluate_live_position_protection(
            symbol="EURUSD", direction="LONG", entry_fill=1.1000, current_price=1.1020,
            current_sl=1.0975, initial_stop_loss=1.0975, current_spread=0.0009,
        )
        self.assertEqual(prot_be["action"], "TIGHTEN_SL")
        self.assertEqual(prot_be["reason"], "SPREAD_PROTECT_BE")
        self.assertGreater(prot_be["new_sl"], 1.1000)

        # 2. Fresh High-impact adverse surprise closes via PaperBroker.apply_live_protection
        cfg = SystemConfig.forex_desk(110.0)
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "prot.db"
            store = MarketStore(db)
            broker = PaperBroker(db, cfg, initial_equity=110.0)
            now_ts = 1796200000
            broker.open_position("ep_prot", "EURUSD", "LONG", now_ts - 600, 1.10000, 1.09750, 1.12000, 1000.0, 0.0010, 0.00014)
            evts = broker.apply_live_protection(
                store=store,
                symbol="EURUSD",
                current_price=1.09960,
                current_spread=0.00014,
                cal_status="IN_RELEASE_SPIKE",
                recent_surprises=[{
                    "country": "EUR",
                    "impact": "High",
                    "ts_utc": now_ts - 120,
                    "title": "Eurozone CPI",
                    "surprise_bias": "EUR_BEARISH",
                }],
                as_of_ts=now_ts,
            )
            self.assertEqual(len(evts), 1)
            self.assertEqual(evts[0]["reason"], "NEWS_REVERSAL_EXIT")
            acct = broker.get_account_state(now_ts)
            self.assertEqual(acct["open_positions"], 0)
            self.assertLess(acct["current_equity_usd"], 110.0)

    def test_live_1h_window_evaluation_tolerates_second_offset(self) -> None:
        from datetime import datetime, timezone
        from gold_ai_trader.agent.orchestrator import evaluate_portfolio_signal

        cfg = SystemConfig.forex_desk(110.0)
        with tempfile.TemporaryDirectory() as td:
            store = MarketStore(Path(td) / "h1win.db")
            # Simulate real live Spot time at 08:03:31 UTC (211s after 08:00 1H close, still inside <900s live window)
            ts_live = int(datetime(2026, 6, 1, 8, 3, 31, tzinfo=timezone.utc).timestamp())
            ts_hour = (ts_live // 3600) * 3600
            b1h = [
                Bar("EURJPY", "1h", ts_hour - (40 - i) * 3600, 174.0 + i * 0.02, 174.1 + i * 0.02, 173.9 + i * 0.02, 174.05 + i * 0.02, 100.0)
                for i in range(40)
            ]
            b1d = [Bar("EURJPY", "1d", ts_hour - (15 - i) * 86400, 173.0 + i * 0.1, 173.5 + i * 0.1, 172.8 + i * 0.1, 173.3 + i * 0.1, 500.0) for i in range(15)]
            store.upsert_bars([*b1h, *b1d])
            mtf15 = CausalMTFBuilder("EURJPY", [], [], b1h, b1d)
            mtf1h = CausalMTFBuilder("EURJPY", b1h, [], b1h, b1d)
            # Confirm it runs the 1H branch cleanly at +211s offset without falling out on `% 3600 != 0`
            prop, _ = evaluate_portfolio_signal(mtf15, mtf1h, store, "EURJPY", ts_live, cfg)
            self.assertIn(prop.action, ("LONG", "SHORT", "WAIT"))

    def test_evaluate_portfolio_signal_allows_london_mid_on_1h_pairs_while_blocking_asia(self) -> None:
        from datetime import datetime, timezone
        from gold_ai_trader.agent.orchestrator import evaluate_portfolio_signal

        cfg = SystemConfig.forex_desk(110.0)
        with tempfile.TemporaryDirectory() as td:
            store = MarketStore(Path(td) / "sess.db")
            ts_asia = int(datetime(2026, 6, 1, 3, 0, tzinfo=timezone.utc).timestamp())
            ts_lmid = int(datetime(2026, 6, 1, 11, 0, tzinfo=timezone.utc).timestamp())
            b1h = [
                Bar("EURUSD", "1h", ts_lmid - (45 - i) * 3600, 1.0900, 1.0910, 1.0890, 1.0902, 100.0)
                for i in range(45)
            ]
            b1d = [Bar("EURUSD", "1d", ts_lmid - (15 - i) * 86400, 1.088, 1.092, 1.087, 1.091, 500.0) for i in range(15)]
            store.upsert_bars([*b1h, *b1d])
            mtf15 = CausalMTFBuilder("EURUSD", [], [], b1h, b1d)
            mtf1h = CausalMTFBuilder("EURUSD", b1h, [], b1h, b1d)

            p_asia, _ = evaluate_portfolio_signal(mtf15, mtf1h, store, "EURUSD", ts_asia, cfg)
            self.assertEqual(p_asia.action, "WAIT")
            self.assertEqual(p_asia.regime_signature, "OUTSIDE_SESSION")

            p_lmid, _ = evaluate_portfolio_signal(mtf15, mtf1h, store, "EURUSD", ts_lmid, cfg)
            self.assertNotEqual(p_lmid.regime_signature, "OUTSIDE_SESSION")

    def test_pending_fill_on_one_pair_preserves_pending_orders_on_other_pairs(self) -> None:
        cfg = SystemConfig.forex_desk(110.0)
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "oco_multi.db"
            store = MarketStore(db)
            broker = PaperBroker(db, cfg, initial_equity=110.0)
            t0 = 1796200000
            broker.place_pending_order("ep_ej", "EURJPY", "LONG", t0, 174.500, 174.100, 176.900, 100.0, 0.25)
            broker.place_pending_order("ep_ca", "USDCAD", "SHORT", t0, 1.42800, 1.43100, 1.40400, 1000.0, 0.0020)

            filled_ej = broker.check_live_pending_fills("EURJPY", bid_price=174.470, ask_price=174.500, now_ts=t0 + 60)
            self.assertEqual(len(filled_ej), 1)
            with broker.connect() as conn:
                ca_row = conn.execute("SELECT status FROM paper_positions WHERE episode_id = 'ep_ca'").fetchone()
                self.assertEqual(ca_row["status"], "PENDING")

            filled_ca = broker.check_live_pending_fills("USDCAD", bid_price=1.42810, ask_price=1.42830, now_ts=t0 + 120)
            self.assertEqual(len(filled_ca), 1)
            self.assertEqual(broker.get_account_state(t0 + 120)["open_positions"], 2)

    def test_offline_catchup_replay_updates_existing_and_activates_missed_trades(self) -> None:
        from datetime import datetime, timezone
        from gold_ai_trader.agent.catchup import run_offline_catchup_and_briefing
        from gold_ai_trader.agent.memory import CausalMemoryStore

        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "catchup.db"
            cfg = SystemConfig.forex_desk(110.0)
            cfg = SystemConfig(
                db_path=db,
                initial_equity_usd=110.0,
                risk=cfg.risk,
                trailing=cfg.trailing,
                profit_lock=cfg.profit_lock,
                loss_breathing=cfg.loss_breathing,
                strategy=cfg.strategy,
            )
            store = MarketStore(db)
            broker = PaperBroker(db, cfg, initial_equity=110.0)
            mem = CausalMemoryStore(db)

            # Build real-shape 15m/1h/1d history for EURUSD & USDCAD across an overnight/morning window
            t_start = int(datetime(2026, 6, 1, 7, 0, tzinfo=timezone.utc).timestamp())
            eu_1d = [Bar("EURUSD", "1d", t_start - (15 - i) * 86400, 1.095 - i * 0.0005, 1.097 - i * 0.0005, 1.092 - i * 0.0005, 1.094 - i * 0.0005, 500.0) for i in range(15)]
            ca_1d = [Bar("USDCAD", "1d", t_start - (15 - i) * 86400, 1.400, 1.403, 1.398, 1.401, 500.0) for i in range(15)]
            eu_1h = [Bar("EURUSD", "1h", t_start - (45 - i) * 3600, 1.090, 1.091, 1.089, 1.090, 100.0) for i in range(45)]
            ca_1h = [Bar("USDCAD", "1h", t_start - (45 - i) * 3600, 1.400, 1.401, 1.399, 1.400, 100.0) for i in range(45)]
            eu_15, ca_15 = [], []
            for i in range(20):
                ts = t_start + i * 900
                eu_15.append(Bar("EURUSD", "15m", ts, 1.0900, 1.0905, 1.0895, 1.0902, 50.0))
                # USDCAD drops cleanly to hit pre-existing SHORT TP
                ca_px = 1.4000 - i * 0.0010
                ca_15.append(Bar("USDCAD", "15m", ts, ca_px + 0.0002, ca_px + 0.0004, ca_px - 0.0008, ca_px, 50.0))
            store.upsert_bars([*eu_1d, *ca_1d, *eu_1h, *ca_1h, *eu_15, *ca_15])

            # Seed an open USDCAD SHORT position before the offline cutoff -> should close at TP during catchup
            broker.open_position("ep_pre_ca", "USDCAD", "SHORT", t_start - 900, 1.4010, 1.4040, 1.3920, 1000.0, 0.0015, 0.00018)

            rep1 = run_offline_catchup_and_briefing(
                cfg=cfg,
                symbols=("EURUSD", "USDCAD"),
                since_ts=t_start,
                sync=False,
                activate=True,
            )
            self.assertEqual(rep1["status"], "CAUGHT_UP")
            self.assertEqual(len(rep1["existing_trades_closed"]), 1)
            self.assertEqual(rep1["existing_trades_closed"][0]["exit_reason"], "TAKE_PROFIT")
            self.assertGreater(rep1["account_after"]["current_equity_usd"], 110.0)
            self.assertIn("BRIEFING RATTRAPAGE", rep1["briefing_text"])

            # Forward readiness must NOT be corrupted by offline catchup replay
            rd = mem.get_forward_readiness(min_trades=1)
            self.assertEqual(rd["closed_forward_trades"], 0)

            # Idempotent re-run must not double-count or advance twice
            rep2 = run_offline_catchup_and_briefing(
                cfg=cfg,
                symbols=("EURUSD", "USDCAD"),
                since_ts=None,
                sync=False,
                activate=True,
            )
            self.assertEqual(rep2["status"], "UP_TO_DATE")
            self.assertEqual(rep2["missed_trades"], [])

    def test_forex_desk_daily_profit_uncapped_while_loss_protected(self) -> None:
        cfg = SystemConfig.forex_desk()
        self.assertEqual(cfg.profit_lock.daily_soft_target_usd, 0.0)
        self.assertEqual(cfg.profit_lock.daily_soft_target_pct, 0.0)
        self.assertEqual(cfg.strategy.partial_tp_tiers, ((1.5, 0.33, 0.10), (3.0, 0.33, 1.50)))
        guard = AdaptivePeriodGuard(cfg.profit_lock, cfg.loss_breathing)
        now = datetime(2026, 12, 3, 14, 0, tzinfo=timezone.utc)

        # Even after +12.00 USD realized today, daily gain must NOT block additional A+ trades
        d_win = guard.evaluate(
            now_utc=now,
            equity_start_of_day=110.0,
            equity_start_of_week=110.0,
            daily_realized_pnl_usd=12.0,
            weekly_realized_pnl_usd=12.0,
            unrealized_pnl_usd=3.0,
            trades_today=3,
        )
        self.assertTrue(d_win.can_open_new_trade)
        self.assertFalse(d_win.should_flatten_all)
        self.assertNotIn("DAILY_WIN_LOCKED", d_win.reason)

        # Loss protection remains strictly enforced (emergency_daily_loss_usd=12.00)
        d_loss = guard.evaluate(
            now_utc=now,
            equity_start_of_day=110.0,
            equity_start_of_week=110.0,
            daily_realized_pnl_usd=-12.50,
            weekly_realized_pnl_usd=-12.50,
            unrealized_pnl_usd=0.0,
            trades_today=4,
        )
        self.assertFalse(d_loss.can_open_new_trade)
        self.assertTrue(d_loss.should_flatten_all)
        self.assertIn("EMERGENCY_DAILY_LOSS", d_loss.reason)


if __name__ == "__main__":
    unittest.main()
