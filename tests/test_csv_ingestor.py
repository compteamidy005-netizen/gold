"""Unit tests for HistData/MT5 CSV ingestor, fixed EST->UTC conversion, and SQLite gap backfill."""

import io
import tempfile
import unittest
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from gold_ai_trader.data.csv_ingestor import import_csv_or_zip_to_store, parse_forex_csv_text
from gold_ai_trader.data.store import Bar, MarketStore


class TestCsvIngestor(unittest.TestCase):
    def test_parse_histdata_fixed_est_to_utc_and_aggregate_15m(self) -> None:
        # 2026-10-30 15:58 EST = 20:58 UTC (exact Fri NY close)
        sample = "\n".join([
            "20261030 154500;1.11600;1.11620;1.11590;1.11610;0",
            "20261030 155000;1.11610;1.11650;1.11605;1.11640;0",
            "20261030 155800;1.11640;1.11645;1.11580;1.11591;0",
        ])
        bars_1m = parse_forex_csv_text(sample, symbol="EURUSD", timeframe="1m", tz_offset_hours=-5)
        self.assertEqual(len(bars_1m), 3)
        expected_first = int(datetime(2026, 10, 30, 20, 45, tzinfo=timezone.utc).timestamp())
        expected_last = int(datetime(2026, 10, 30, 20, 58, tzinfo=timezone.utc).timestamp())
        self.assertEqual(bars_1m[0].ts_utc, expected_first)
        self.assertEqual(bars_1m[-1].ts_utc, expected_last)

        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "EURUSD_202610.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("DAT_ASCII_EURUSD_M1_202610.csv", sample)
            store = MarketStore(Path(td) / "fx.db")
            # Seed a live Swissquote bar at 20:45 UTC that must NOT be overwritten when overwrite_existing=False
            ts_bucket = int(datetime(2026, 10, 30, 20, 45, tzinfo=timezone.utc).timestamp())
            store.upsert_bars([Bar("EURUSD", "15m", ts_bucket, 1.99999, 1.99999, 1.99999, 1.99999, 0.0, source="swissquote_spot")])

            res = import_csv_or_zip_to_store(zpath, store, symbol="EURUSD", target_tfs=("5m", "15m", "1h"), overwrite_existing=False)
            self.assertEqual(res["5m"], 3)
            self.assertEqual(res["15m"], 0)  # existing bar preserved!
            self.assertEqual(res["1h"], 1)
            kept = store.load_bars("EURUSD", "15m")
            self.assertEqual(kept[0].source, "swissquote_spot")

    def test_parse_mt5_csv_export_two_columns(self) -> None:
        mt5 = "\n".join([
            "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>",
            "2026.05.04\t08:00:00\t155.100\t155.250\t155.050\t155.200\t412",
            "2026.05.04\t08:15:00\t155.200\t155.310\t155.180\t155.290\t390",
        ])
        bars = parse_forex_csv_text(mt5, symbol="USDJPY", timeframe="15m", tz_offset_hours=0, source="mt5")
        self.assertEqual(len(bars), 2)
        self.assertEqual(bars[0].ts_utc, int(datetime(2026, 5, 4, 8, 0, tzinfo=timezone.utc).timestamp()))
        self.assertEqual(bars[1].high, 155.310)


if __name__ == "__main__":
    unittest.main()
