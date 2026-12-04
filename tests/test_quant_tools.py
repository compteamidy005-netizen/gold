"""Unit tests for Sweep+MSS detection, session liquidity, and macro triangulation."""

import tempfile
import unittest
from pathlib import Path

from gold_ai_trader.config import SystemConfig
from gold_ai_trader.data.store import Bar, MarketStore
from gold_ai_trader.engine.mtf import CausalMTFBuilder
from gold_ai_trader.engine.quant_tools import analyze_macro_regime, analyze_news_and_calendar, analyze_structure_mtf, classify_session_gmt, compute_atr
from gold_ai_trader.engine.regime import detect_market_regime


class TestQuantTools(unittest.TestCase):
    def test_bullish_sweep_mss_and_asia_range(self) -> None:
        day0 = 1791158400  # 2026-10-05 00:00 UTC (Monday)
        day1 = day0 + 86400
        bars: list[Bar] = []

        # Day 0: range 3580..3620 -> PDL=3580, PDH=3620
        for i in range(96):
            ts = day0 + i * 900
            mid = 3600.0 + (20.0 if i == 10 else (-20.0 if i == 20 else 0.0))
            bars.append(Bar("GC_F", "15m", ts, 3600.0, max(3602.0, mid), min(3598.0, mid), 3600.0, 100.0))

        # Day 1 Asia [00:00..07:00) -> 28 bars in 3592..3612
        for i in range(28):
            ts = day1 + i * 900
            bars.append(Bar("GC_F", "15m", ts, 3600.0, 3612.0 if i == 5 else 3604.0, 3592.0 if i == 12 else 3596.0, 3600.0, 120.0))

        # London open bars [07:00..08:00): sweep below PDL (3580) down to 3574, then impulsive close back at 3608!
        t_lon = day1 + 28 * 900
        bars.append(Bar("GC_F", "15m", t_lon, 3598.0, 3599.0, 3588.0, 3590.0, 200.0))
        bars.append(Bar("GC_F", "15m", t_lon + 900, 3590.0, 3592.0, 3574.0, 3581.0, 350.0))   # Swept PDL=3580 & AsiaLow=3592
        bars.append(Bar("GC_F", "15m", t_lon + 1800, 3581.0, 3610.0, 3580.0, 3608.0, 500.0))  # Impulsive MSS close above 3580 & prior swing

        mtf = CausalMTFBuilder("GC_F", bars)
        as_of = t_lon + 2700
        snap = mtf.snapshot(as_of)
        struct = analyze_structure_mtf(snap, SystemConfig())

        liq = struct["liquidity_and_session"]
        self.assertEqual(liq["session"], "LONDON_OPEN")
        self.assertTrue(liq["asia_complete"])
        self.assertEqual(liq["asia_high"], 3612.0)
        self.assertEqual(liq["asia_low"], 3592.0)
        self.assertEqual(liq["pdl"], 3580.0)
        self.assertEqual(struct["sweep_mss"]["signal"], "BULLISH_SWEEP_MSS")

    def test_macro_divergence_and_triangulation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = MarketStore(Path(td) / "t.db")
            base_ts = 1791158400
            xau_b, dxy_b, us10_b, eur_b, jpy_b = [], [], [], [], []
            for i in range(60):
                ts = base_ts + i * 3600
                # Strong DXY & Yields over last 24h while Gold absorbs & holds up across USD/EUR/JPY!
                dxy_p = 100.0 + (0.04 * max(0, i - 30))
                y_p = 4.00 + (0.005 * max(0, i - 30))
                x_p = 3600.0 + (0.8 * max(0, i - 30))
                xau_b.append(Bar("GC_F", "1h", ts, x_p, x_p + 1, x_p - 1, x_p, 100.0))
                dxy_b.append(Bar("DXY", "1h", ts, dxy_p, dxy_p + 0.1, dxy_p - 0.1, dxy_p, 100.0))
                us10_b.append(Bar("US10Y", "1h", ts, y_p, y_p + 0.01, y_p - 0.01, y_p, 10.0))
                eur_b.append(Bar("XAU_EUR", "1h", ts, x_p / 1.1, x_p / 1.1 + 1, x_p / 1.1 - 1, x_p / 1.1, 100.0))
                jpy_b.append(Bar("XAU_JPY", "1h", ts, x_p * 150.0, x_p * 150.0 + 10, x_p * 150.0 - 10, x_p * 150.0, 100.0))

            store.upsert_bars(xau_b + dxy_b + us10_b + eur_b + jpy_b)
            macro = analyze_macro_regime(store, "GC_F", base_ts + 60 * 3600)
            self.assertEqual(macro["intrinsic_gold"], "GLOBAL_DEMAND_BULLISH")
            self.assertEqual(macro["macro_divergence"], "BULLISH_ABSORPTION_VS_STRONG_DXY_YIELDS")

    def test_asia_breakout_detection(self) -> None:
        day0 = 1791158400
        day1 = day0 + 86400
        bars: list[Bar] = []
        for i in range(96):
            bars.append(Bar("GC_F", "15m", day0 + i * 900, 3600.0, 3604.0, 3596.0, 3600.0, 100.0))
        for i in range(28):
            bars.append(Bar("GC_F", "15m", day1 + i * 900, 3600.0, 3610.0 if i == 6 else 3604.0, 3592.0 if i == 10 else 3596.0, 3602.0, 100.0))
        t_lon = day1 + 28 * 900
        bars.append(Bar("GC_F", "15m", t_lon, 3602.0, 3622.0, 3601.0, 3620.0, 320.0))
        mtf = CausalMTFBuilder("GC_F", bars)
        struct = analyze_structure_mtf(mtf.snapshot(t_lon + 900), SystemConfig())
        self.assertEqual(struct["asia_breakout"]["signal"], "BULLISH_ASIA_BREAK")
        self.assertEqual(struct["asia_breakout"]["break_level"], 3610.0)

    def test_news_and_upcoming_catalysts_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = MarketStore(Path(td) / "nc.db")
            now_ts = 1795962000
            store.upsert_calendar_events([
                {"event_id": "nfp1", "ts_utc": now_ts + 4 * 86400, "country": "USD", "impact": "High", "title": "Non-Farm Employment Change", "forecast": "92K", "previous": "165K", "source": "ff"},
                {"event_id": "cpi_rel", "ts_utc": now_ts - 1800, "country": "USD", "impact": "High", "title": "CPI m/m", "actual": "0.1%", "forecast": "0.3%", "previous": "0.3%", "source": "ff"},
            ])
            store.upsert_news_items([
                {"item_id": "fx1", "ts_utc": now_ts - 3600, "source": "fxstreet_news", "title": "NZD/USD quiet", "summary": "Pair flat", "link": "https://a"},
                {"item_id": "au1", "ts_utc": now_ts - 172800, "source": "fxstreet_news", "title": "Gold surges as Fed real yields drop", "summary": "XAU bullish demand", "link": "https://b"},
            ])
            nc = analyze_news_and_calendar(store, now_ts, SystemConfig())
            self.assertEqual(nc["calendar_status"], "POST_NEWS_REACTION_WINDOW")
            self.assertEqual(len(nc["upcoming_high_impact"]), 1)
            self.assertEqual(nc["upcoming_high_impact"][0]["title"], "Non-Farm Employment Change")
            self.assertEqual(nc["recent_headlines"][0]["title"], "Gold surges as Fed real yields drop")
            self.assertEqual(len(nc["recent_surprises"]), 1)
            self.assertEqual(nc["recent_surprises"][0]["surprise_bias"], "USD_BEARISH_GOLD_BULLISH")

    def test_per_pair_calendar_and_headline_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = MarketStore(Path(td) / "pair_nc.db")
            now_ts = 1795962000
            store.upsert_calendar_events([
                {"event_id": "cad_boc", "ts_utc": now_ts - 1200, "country": "CAD", "impact": "High", "title": "BoC Overnight Rate", "actual": "3.25%", "forecast": "3.00%", "previous": "3.00%", "source": "ff"},
                {"event_id": "eur_ecb", "ts_utc": now_ts + 7200, "country": "EUR", "impact": "High", "title": "ECB Main Refinancing Rate", "forecast": "2.50%", "previous": "2.50%", "source": "ff"},
                {"event_id": "jpy_boj", "ts_utc": now_ts + 14400, "country": "JPY", "impact": "High", "title": "BoJ Policy Rate", "forecast": "0.75%", "previous": "0.50%", "source": "ff"},
            ])
            store.upsert_news_items([
                {"item_id": "n_cad", "ts_utc": now_ts - 900, "source": "fxstreet_news", "title": "USD/CAD drops as Bank of Canada signals hawkish hold and WTI rises", "summary": "Loonie strengthens", "link": "https://cad"},
                {"item_id": "n_eur", "ts_utc": now_ts - 800, "source": "ecb_press", "title": "EUR/USD rebounds after ECB Lagarde flags sticky Eurozone services inflation", "summary": "Eurozone CPI", "link": "https://eur"},
                {"item_id": "n_jpy", "ts_utc": now_ts - 700, "source": "cnbc_world", "title": "USD/JPY swings sharply as BoJ governor hints yen intervention risk", "summary": "Japanese yen JGB", "link": "https://jpy"},
            ])

            nc_cad = analyze_news_and_calendar(store, now_ts, SystemConfig(), symbol="USDCAD")
            self.assertEqual(nc_cad["symbol_countries"], ["USD", "CAD", "All"])
            self.assertEqual(len(nc_cad["recent_surprises"]), 1)
            self.assertEqual(nc_cad["recent_surprises"][0]["country"], "CAD")
            self.assertEqual(nc_cad["recent_surprises"][0]["surprise_bias"], "CAD_BULLISH")
            self.assertEqual(nc_cad["upcoming_high_impact"], [])
            self.assertEqual(nc_cad["pair_matched_headlines"][0]["title"], "USD/CAD drops as Bank of Canada signals hawkish hold and WTI rises")

            nc_eur = analyze_news_and_calendar(store, now_ts, SystemConfig(), symbol="EURUSD")
            self.assertEqual(nc_eur["symbol_countries"], ["USD", "EUR", "All"])
            self.assertEqual([e["title"] for e in nc_eur["upcoming_high_impact"]], ["ECB Main Refinancing Rate"])
            self.assertEqual(nc_eur["recent_surprises"], [])
            self.assertIn("EUR/USD", nc_eur["pair_matched_headlines"][0]["title"])

            nc_jpy = analyze_news_and_calendar(store, now_ts, SystemConfig(), symbol="USDJPY")
            self.assertEqual([e["title"] for e in nc_jpy["upcoming_high_impact"]], ["BoJ Policy Rate"])
            self.assertIn("USD/JPY", nc_jpy["pair_matched_headlines"][0]["title"])

            nc_gbp = analyze_news_and_calendar(store, now_ts, SystemConfig(), symbol="EURGBP")
            self.assertEqual(nc_gbp["symbol_countries"], ["EUR", "GBP", "All"])
            self.assertEqual([e["title"] for e in nc_gbp["upcoming_high_impact"]], ["ECB Main Refinancing Rate"])
            self.assertIn("ECB", nc_gbp["pair_matched_headlines"][0]["title"])

    def test_wilder_atr_market_regime_and_london_mid_session(self) -> None:
        from datetime import datetime, timezone
        ts_11 = int(datetime(2026, 11, 25, 11, 30, tzinfo=timezone.utc).timestamp())
        self.assertEqual(classify_session_gmt(ts_11, SystemConfig()), "LONDON_MID")

        # Wilder ATR decays smoothly after a single spike bar
        bars = [Bar("GC_F", "15m", 1000 + i * 900, 3600.0, 3602.0, 3598.0, 3600.0, 10.0) for i in range(25)]
        bars[14] = Bar("GC_F", "15m", 1000 + 14 * 900, 3600.0, 3620.0, 3580.0, 3600.0, 50.0)
        atr_w = compute_atr(bars, 14)
        self.assertGreater(atr_w, 4.0)
        self.assertLess(atr_w, 12.0)

        trending_closes = [3600.0 + i * 2.0 for i in range(25)]
        reg_t = detect_market_regime(trending_closes, atr_fast=4.0, atr_slow=4.0)
        self.assertEqual(reg_t["regime"], "TRENDING")
        reg_c = detect_market_regime(trending_closes, atr_fast=2.0, atr_slow=4.0)
        self.assertEqual(reg_c["regime"], "COMPRESSION")
        reg_s = detect_market_regime(trending_closes, atr_fast=8.0, atr_slow=4.0)
        self.assertEqual(reg_s["regime"], "VOLATILITY_SHOCK")


if __name__ == "__main__":
    unittest.main()
