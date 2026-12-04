"""Unit tests for confidence-scaled dynamic leverage, crypto specs, and 24/7 universe backtester."""

from __future__ import annotations

import unittest

from gold_ai_trader.agent.risk import RiskEnforcer
from gold_ai_trader.agent.schemas import TradeProposal
from gold_ai_trader.config import SystemConfig, compute_dynamic_leverage, get_instrument_spec
from gold_ai_trader.data.store import Bar
from gold_ai_trader.data.universe_scanner import (
    BacktestTrade247,
    backtest_24_7_pair,
    parse_binance_vision_csv,
    resample_15m_to_1h_arrays,
    simulate_24_7_portfolio,
)


class TestDynamicLeverageAndScanner(unittest.TestCase):
    def test_dynamic_leverage_scales_with_confidence_and_drawdown(self) -> None:
        cfg = SystemConfig.crypto_24_7_desk(initial_equity_usd=110.0, max_leverage=15.0)
        inv = cfg.risk

        lev_low = compute_dynamic_leverage(0.65, 0.0, inv)
        lev_mid = compute_dynamic_leverage(0.75, 0.0, inv)
        lev_high = compute_dynamic_leverage(0.85, 0.0, inv)
        lev_max = compute_dynamic_leverage(0.92, 0.0, inv)

        self.assertAlmostEqual(lev_low, 3.75, places=2)
        self.assertLess(lev_low, lev_mid)
        self.assertLess(lev_mid, lev_high)
        self.assertLess(lev_high, lev_max)
        self.assertAlmostEqual(lev_max, 15.0, places=2)

        # Drawdown step-down at >=10% and >=20% DD
        lev_dd10 = compute_dynamic_leverage(0.92, 0.12, inv)
        lev_dd20 = compute_dynamic_leverage(0.92, 0.22, inv)
        self.assertLess(lev_dd10, lev_max)
        self.assertLess(lev_dd20, lev_dd10)

    def test_risk_enforcer_caps_effective_leverage_by_confidence_on_crypto(self) -> None:
        cfg = SystemConfig.crypto_24_7_desk(initial_equity_usd=110.0, max_leverage=15.0)
        rf = RiskEnforcer(cfg)

        # Tight 0.5% stop on BTCUSDT ($60,000 -> SL $59,700, TP $61,000) pushes raw leverage up to cap
        p_low = TradeProposal("LONG", 60000.0, 59700.0, 61000.0, 0.65, "low", "inv", "SIG")
        v_low = rf.validate(
            p_low,
            equity_usd=110.0,
            peak_equity_usd=110.0,
            daily_pnl_usd=0.0,
            atr_15m=320.0,
            current_spread_usd=18.0,
            calendar_status="CLEAR",
            symbol="BTCUSDT",
        )
        self.assertTrue(v_low.approved)
        self.assertLessEqual(v_low.effective_leverage, 3.76)

        p_high = TradeProposal("LONG", 60000.0, 59700.0, 61000.0, 0.92, "high", "inv", "SIG")
        v_high = rf.validate(
            p_high,
            equity_usd=110.0,
            peak_equity_usd=110.0,
            daily_pnl_usd=0.0,
            atr_15m=320.0,
            current_spread_usd=18.0,
            calendar_status="CLEAR",
            symbol="BTCUSDT",
        )
        self.assertTrue(v_high.approved)
        self.assertGreater(v_high.effective_leverage, v_low.effective_leverage)
        self.assertLessEqual(v_high.effective_leverage, 15.01)

        # Sub-0.6% scalp target rejected on crypto
        p_scalp = TradeProposal("LONG", 60000.0, 59910.0, 60250.0, 0.90, "scalp", "inv", "SIG")
        v_scalp = rf.validate(
            p_scalp,
            equity_usd=110.0,
            peak_equity_usd=110.0,
            daily_pnl_usd=0.0,
            atr_15m=100.0,
            current_spread_usd=10.0,
            calendar_status="CLEAR",
            symbol="BTCUSDT",
        )
        self.assertFalse(v_scalp.approved)
        self.assertTrue(any("TARGET_TOO_SMALL_NO_SCALP" in r for r in v_scalp.rejection_reasons))
        self.assertEqual(get_instrument_spec("SOLUSDT").asset_class, "CRYPTO")

    def test_backtest_24_7_pair_and_portfolio_concurrency(self) -> None:
        # Build synthetic 1H uptrend + 15m pullback bars
        base_ts = 1795000000
        bars_1h = []
        px = 100.0
        for h in range(80):
            o = px
            c = px * 1.0025
            bars_1h.append(Bar("SOLUSDT", "1h", base_ts + h * 3600, o, c * 1.002, o * 0.999, c, 10000.0, 6000.0, 500, "test"))
            px = c

        bars_15m = []
        px15 = 100.0
        for k in range(320):
            ts = base_ts + k * 900
            if k % 25 == 0 and k > 60:
                # Pullback dip touching EMA20 followed by bullish rejection close
                o = px15 * 0.996
                lo = px15 * 0.985
                c = px15 * 1.004
                hi = c * 1.002
                vol = 2500.0
                tb = 1600.0
            else:
                o = px15
                c = px15 * 1.0007
                hi = c * 1.001
                lo = o * 0.999
                vol = 1000.0
                tb = 550.0
            bars_15m.append(Bar("SOLUSDT", "15m", ts, o, hi, lo, c, vol, tb, 100, "test"))
            px15 = c

        cfg = SystemConfig.crypto_24_7_desk(110.0, max_leverage=15.0)
        trades = backtest_24_7_pair("SOLUSDT", bars_15m, bars_1h, cfg=cfg)
        self.assertGreaterEqual(len(trades), 1)
        for tr in trades:
            self.assertGreater(tr.fees_usd, 0.0)
            self.assertGreaterEqual(tr.leverage, 1.0)
            self.assertLessEqual(tr.leverage, 15.0)

        # Concurrency cap check in portfolio simulator
        overlapping = [
            BacktestTrade247(f"PAIR{i}USDT", "TREND_PB_1H", "LONG", 1000, 2000, 10.0, 10.2, 9.8, 10.5, 10.0, 0.8, 5.0, 2.0, 1.5, 0.75, 0.1, "TP")
            for i in range(8)
        ]
        res = simulate_24_7_portfolio(overlapping, initial_equity_usd=110.0, max_open_positions=5, span_days=1.0)
        self.assertEqual(res["summary"]["total_trades"], 5)

        # Directional cap (max 2 LONGs simultaneously) & daily loss stop check
        res_dir = simulate_24_7_portfolio(overlapping, initial_equity_usd=110.0, max_open_positions=5, max_same_dir=2, span_days=1.0)
        self.assertEqual(res_dir["summary"]["total_trades"], 2)

        losing_day = [
            BacktestTrade247(f"L{i}USDT", "S", "LONG", 1796083200 + i * 3600, 1796083200 + i * 3600 + 600, 10, 9.8, 9.8, 10.5, 10, 0.8, 5, 4.0, -4.0, -1.0, 0.1, "SL")
            for i in range(4)
        ]
        res_stop = simulate_24_7_portfolio(losing_day, initial_equity_usd=100.0, daily_loss_stop_pct=0.06, compound=False, span_days=1.0)
        self.assertEqual(res_stop["summary"]["total_trades"], 2)  # -4 + -4 = -8 >= 6% daily stop

    def test_vision_csv_parser_and_lossless_15m_to_1h_resample(self) -> None:
        csv_txt = (
            "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
            "1700006400000,100.0,102.0,99.0,101.0,10.0,1700007299999,1000,50,6.0,600,0\n"
            "1700007300000,101.0,105.0,100.5,103.0,20.0,1700008199999,2000,70,11.0,1100,0\n"
            "1700008200000,103.0,104.0,98.0,99.5,15.0,1700009099999,1500,40,5.0,500,0\n"
            "1700009100000,99.5,102.5,99.0,102.0,5.0,1700009999999,500,20,3.0,300,0\n"
        )
        ts, o, h, l, c, v, tb = parse_binance_vision_csv(csv_txt)
        self.assertEqual(len(ts), 4)
        th, oh, hh, lh, ch, vh, tbh = resample_15m_to_1h_arrays(ts, o, h, l, c, v, tb)
        self.assertEqual(len(th), 1)
        self.assertEqual(int(th[0]), 1700006400)
        self.assertEqual(float(oh[0]), 100.0)
        self.assertEqual(float(hh[0]), 105.0)
        self.assertEqual(float(lh[0]), 98.0)
        self.assertEqual(float(ch[0]), 102.0)
        self.assertAlmostEqual(float(vh[0]), 50.0)
        self.assertAlmostEqual(float(tbh[0]), 25.0)


if __name__ == "__main__":
    unittest.main()
