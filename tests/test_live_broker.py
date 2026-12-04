"""Unit tests for Binance live execution quantization and ForwardReadiness safety gates."""

import tempfile
import unittest
from pathlib import Path

from gold_ai_trader.agent.live_broker import (
    BinanceExecutionAdapter,
    BinanceSymbolFilters,
    LiveExecutionError,
    build_oco_params,
    quantize_order,
)
from gold_ai_trader.config import SystemConfig


class TestLiveBroker(unittest.TestCase):
    def test_quantize_order_floors_step_and_checks_min_notional(self) -> None:
        flt = BinanceSymbolFilters("PAXGUSDT", min_qty=0.0001, step_size=0.0001, tick_size=0.01, min_notional=5.0)
        q_qty, q_px = quantize_order(0.01019, 3653.259, flt)
        self.assertEqual(q_qty, 0.0101)
        self.assertEqual(q_px, 3653.25)

        with self.assertRaises(LiveExecutionError):
            quantize_order(0.001, 3650.0, flt)  # $3.65 < $5.00 minNotional

    def test_live_gate_blocks_unvetted_real_capital(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = SystemConfig(db_path=Path(td) / "g.db")
            adapter = BinanceExecutionAdapter(cfg, mode="BINANCE_LIVE")
            adapter.api_key = "test_key"
            adapter.api_secret = "test_secret"
            with self.assertRaises(LiveExecutionError):
                adapter.place_limit_order("PAXGUSDT", "BUY", 0.01, 3650.0, "cid_1")

    def test_build_oco_params_bidirectional_symmetry(self) -> None:
        sell_oco = build_oco_params("PAXGUSDT", "SELL", "0.01", "3690.00", "3640.00", "3639.00", "id1")
        self.assertEqual(sell_oco["aboveType"], "LIMIT_MAKER")
        self.assertEqual(sell_oco["abovePrice"], "3690.00")
        self.assertEqual(sell_oco["belowType"], "STOP_LOSS_LIMIT")
        self.assertEqual(sell_oco["belowStopPrice"], "3640.00")

        buy_oco = build_oco_params("PAXGUSDT", "BUY", "0.01", "3610.00", "3665.00", "3666.00", "id2")
        self.assertEqual(buy_oco["aboveType"], "STOP_LOSS_LIMIT")
        self.assertEqual(buy_oco["aboveStopPrice"], "3665.00")
        self.assertEqual(buy_oco["belowType"], "LIMIT_MAKER")
        self.assertEqual(buy_oco["belowPrice"], "3610.00")


if __name__ == "__main__":
    unittest.main()
