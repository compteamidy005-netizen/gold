"""Unit tests for real XAUUSD Spot ingestor, candle builder, and transparent MTF fallback."""

import tempfile
import unittest
from pathlib import Path

from gold_ai_trader.data.store import Bar, MarketStore
from gold_ai_trader.data.xauusd_ingestor import (
    SpotCandleBuilder,
    is_forex_weekend_closed,
    load_mtf_inputs_for_symbol,
    next_forex_open_info,
    parse_swissquote_bbo,
)
from gold_ai_trader.engine.quant_tools import analyze_macro_regime


class TestXauUsdIngestor(unittest.TestCase):
    def test_parse_swissquote_bbo_and_market_hours(self) -> None:
        # 2026-11-29 19:40:00 UTC (Sunday before 23:00 UTC open)
        sun_ms = 1795981200_000
        payload = [
            {
                "topo": {"platform": "SwissquoteCapitalMarkets", "server": "Live7"},
                "spreadProfilePrices": [
                    {"spreadProfile": "premium", "bid": 3653.16, "ask": 3653.82},
                    {"spreadProfile": "elite", "bid": 3653.24, "ask": 3653.74},
                ],
                "ts": 1795816800_000,
            },
            {
                "topo": {"platform": "AT", "server": "AT"},
                "spreadProfilePrices": [
                    {"spreadProfile": "standard", "bid": 3653.10, "ask": 3653.80},
                ],
                "ts": 1795816800_000,
            },
        ]
        q_closed = parse_swissquote_bbo(payload, now_ms=sun_ms)
        self.assertAlmostEqual(q_closed.bid, 3653.10, places=2)
        self.assertAlmostEqual(q_closed.ask, 3653.80, places=2)
        self.assertAlmostEqual(q_closed.spread, 0.70, places=2)
        self.assertFalse(q_closed.is_market_open)
        self.assertTrue(is_forex_weekend_closed(sun_ms // 1000))

        nxt = next_forex_open_info(sun_ms // 1000)
        self.assertTrue(nxt["closed"])
        self.assertIn("23:00 UTC", nxt["label"])

        # Monday open tick within 5s age
        mon_sec = sun_ms // 1000 + 4 * 3600
        payload[0]["ts"] = mon_sec * 1000 - 2000
        q_open = parse_swissquote_bbo(payload, now_ms=mon_sec * 1000)
        self.assertTrue(q_open.is_market_open)
        self.assertLessEqual(q_open.age_sec, 5)

    def test_spot_candle_builder_aggregates_without_fake_data(self) -> None:
        builder = SpotCandleBuilder("XAUUSD")
        base = 1795993200  # Exact 5m / 15m / 1h / 1d aligned UTC boundary
        active, closed = builder.update(3654.0, base + 10)
        self.assertEqual(closed, [])
        self.assertEqual(active["5m"].open, 3654.0)

        active, closed = builder.update(3656.5, base + 120)
        self.assertEqual(closed, [])
        self.assertEqual(active["5m"].high, 3656.5)
        self.assertEqual(active["5m"].trade_count, 2)

        # Next 5m bucket closes previous 5m bar only, keeps 15m/1h active
        active, closed = builder.update(3655.0, base + 310)
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0].timeframe, "5m")
        self.assertEqual(closed[0].source, "swissquote_spot")
        self.assertEqual(closed[0].close, 3656.5)

    def test_mtf_proxy_honesty_until_spot_bars_warm_up(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = MarketStore(Path(td) / "test.db")
            base = 1795900000 - (1795900000 % 3600)
            gc_bars = [
                Bar("GC_F", "15m", base + i * 900, 3668.0, 3670.0, 3666.0, 3668.5 + i * 0.05, 100.0)
                for i in range(40)
            ]
            gc_1h = []
            dxy_1h = []
            gp, dp = 3665.0, 106.0
            for i in range(40):
                step = 3.5 if i % 2 == 0 else -1.5
                dstep = -0.35 if i % 2 == 0 else 0.15
                gp += step
                dp += dstep
                gc_1h.append(Bar("GC_F", "1h", base + i * 3600, gp, gp + 2.0, gp - 2.0, gp, 200.0))
                dxy_1h.append(Bar("DXY", "1h", base + i * 3600, dp, dp + 0.1, dp - 0.1, dp, 100.0))
            store.upsert_bars(gc_bars + gc_1h + dxy_1h)

            # Before Spot bars exist: chart_bars stays strictly empty, mtf_bars transparently uses GC_F
            bundle = load_mtf_inputs_for_symbol(store, "XAUUSD")
            self.assertTrue(bundle["mtf_proxy_used"])
            self.assertEqual(bundle["chart_bars"]["15m"], [])
            self.assertEqual(len(bundle["mtf_bars"]["15m"]), 40)

            macro = analyze_macro_regime(store, "XAUUSD", base + 40 * 3600)
            self.assertEqual(macro["macro_gold_source"], "GC_F_COMEX_PROXY")
            self.assertLess(macro["corr_xau_dxy_48h"], -0.5)

            # Once >= 30 Spot bars accumulate across 5m/15m/1h/1d, pure XAUUSD Spot takes over
            spot_5m = [Bar("XAUUSD", "5m", base + i * 300, 3653.0, 3654.0, 3652.0, 3653.5, 5.0, source="swissquote_spot") for i in range(32)]
            spot_15m = [Bar("XAUUSD", "15m", base + i * 900, 3653.0, 3654.0, 3652.0, 3653.5, 10.0, source="swissquote_spot") for i in range(32)]
            spot_1h = [Bar("XAUUSD", "1h", base + i * 3600, 3653.0, 3654.0, 3652.0, 3653.5, 20.0, source="swissquote_spot") for i in range(32)]
            spot_1d = [Bar("XAUUSD", "1d", base + i * 86400, 3653.0, 3654.0, 3652.0, 3653.5, 100.0, source="swissquote_spot") for i in range(32)]
            store.upsert_bars(spot_5m + spot_15m + spot_1h + spot_1d)

            bundle2 = load_mtf_inputs_for_symbol(store, "XAUUSD")
            self.assertFalse(bundle2["mtf_proxy_used"])
            self.assertEqual(bundle2["mtf_source"], "XAUUSD_SPOT")
            self.assertEqual(len(bundle2["chart_bars"]["15m"]), 32)
