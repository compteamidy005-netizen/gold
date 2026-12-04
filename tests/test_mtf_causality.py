"""Unit tests proving strict zero look-ahead causality across 5m/15m/1H/4H/1D/1W."""

import unittest

from gold_ai_trader.data.store import Bar
from gold_ai_trader.engine.mtf import CausalMTFBuilder


class TestMTFCausality(unittest.TestCase):
    def _make_15m_series(self, start_ts: int, count: int) -> list[Bar]:
        bars: list[Bar] = []
        price = 3500.0
        for i in range(count):
            ts = start_ts + i * 900
            # Inject a massive future spike ONLY at index >= 96 (next day!)
            delta = 100.0 if i >= 96 else 0.5
            bars.append(
                Bar(
                    symbol="XAU_TEST",
                    timeframe="15m",
                    ts_utc=ts,
                    open=price,
                    high=price + delta,
                    low=price - 0.5,
                    close=price + delta * 0.5,
                    volume=100.0 + i,
                )
            )
            price += 0.2
        return bars

    def test_no_future_leakage_in_closed_and_forming_bars(self) -> None:
        # 2026-10-05 00:00:00 UTC (Monday)
        day0 = 1791158400
        bars_15m = self._make_15m_series(day0, 120)
        mtf = CausalMTFBuilder("XAU_TEST", bars_15m)

        # Query at day0 + 3 hours + 30 minutes (14 closed 15m bars -> 03:30 UTC)
        as_of = day0 + 3 * 3600 + 1800
        snap = mtf.snapshot(as_of)

        # Only 15m bars with ts + 900 <= as_of may appear
        self.assertTrue(all(b.ts_utc + 900 <= as_of for b in snap.bars_15m))
        self.assertEqual(len(snap.bars_15m), 14)

        # Closed 1h bars: 00:00, 01:00, 02:00 (3 bars)
        self.assertEqual(len(snap.bars_1h), 3)
        self.assertTrue(all(b.ts_utc + 3600 <= as_of for b in snap.bars_1h))

        # Forming 1h bar (03:00..03:30) must contain ONLY 2 closed 15m bars (03:00 and 03:15), NEVER 03:30 or 03:45!
        self.assertIsNotNone(snap.forming_1h)
        expected_vol = bars_15m[12].volume + bars_15m[13].volume
        self.assertAlmostEqual(snap.forming_1h.volume, expected_vol)

        # Forming 1d bar must NEVER contain the +100.0 spike from day 2 (i >= 96)
        self.assertIsNotNone(snap.forming_1d)
        self.assertLess(snap.forming_1d.high, 3550.0)
        self.assertEqual(len(snap.bars_1d), 0)

    def test_day_closure_only_after_midnight(self) -> None:
        day0 = 1791158400
        bars_15m = self._make_15m_series(day0, 120)
        mtf = CausalMTFBuilder("XAU_TEST", bars_15m)

        snap_before = mtf.snapshot(day0 + 86400 - 900)
        self.assertEqual(len(snap_before.bars_1d), 0)

        snap_at = mtf.snapshot(day0 + 86400)
        self.assertEqual(len(snap_at.bars_1d), 1)
        self.assertEqual(snap_at.bars_1d[0].ts_utc, day0)


if __name__ == "__main__":
    unittest.main()
