"""Tests for Supabase state snapshot sync and Koyeb cloud_runner health endpoint."""

from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from gold_ai_trader.agent.memory import CausalMemoryStore
from gold_ai_trader.agent.paper_broker import PaperBroker
from gold_ai_trader.agent.risk import RiskVerdict
from gold_ai_trader.agent.schemas import TradeProposal
from gold_ai_trader.cloud_runner import _handle_telegram_command, _read_health_snapshot
from gold_ai_trader.telegram_assistant import enrich_trade_alert
from gold_ai_trader.config import SystemConfig
from gold_ai_trader.data.store import MarketStore
from gold_ai_trader.data.supabase_sync import (
    backup_state_to_supabase,
    export_state_snapshot,
    import_state_snapshot,
    restore_state_from_supabase,
)


class TestSupabaseAndCloud(unittest.TestCase):
    def test_export_and_import_state_snapshot_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as src_dir, tempfile.TemporaryDirectory() as dst_dir:
            src_cfg = SystemConfig.forex_desk()
            src_cfg = SystemConfig(
                db_path=Path(src_dir) / "src.db",
                initial_equity_usd=src_cfg.initial_equity_usd,
                profit_lock=src_cfg.profit_lock,
                risk=src_cfg.risk,
                trailing=src_cfg.trailing,
                loss_breathing=src_cfg.loss_breathing,
                strategy=src_cfg.strategy,
            )
            dst_cfg = SystemConfig(
                db_path=Path(dst_dir) / "dst.db",
                initial_equity_usd=src_cfg.initial_equity_usd,
                profit_lock=src_cfg.profit_lock,
                risk=src_cfg.risk,
                trailing=src_cfg.trailing,
                loss_breathing=src_cfg.loss_breathing,
                strategy=src_cfg.strategy,
            )

            MarketStore(src_cfg.db_path)
            mem = CausalMemoryStore(src_cfg.db_path)
            broker = PaperBroker(src_cfg.db_path, src_cfg)
            prop = TradeProposal("SHORT", 1.085, 1.0872, 1.0674, 0.85, "Test", "Inv", "SIG", ["TF_1H"], "autonomous_quant_engine")
            rv = RiskVerdict(True, 2000.0, 4.4, 2.0, [])
            mem.record_episode("ep_test_1", 1796000000, "EURUSD", {"macro": {}, "structure": {}}, prop, rv)
            broker.open_position("ep_test_1", "EURUSD", "SHORT", 1796000000, 1.085, 1.0872, 1.0674, 2000.0, 0.001, 0.0002)
            (Path(src_dir) / "period_state.json").write_text('{"daily_realized_pnl_usd": 1.25}', encoding="utf-8")
            (Path(src_dir) / "alerts.jsonl").write_text('{"title":"EURUSD SHORT"}\n', encoding="utf-8")

            gz = export_state_snapshot(src_cfg)
            raw = json.loads(gzip.decompress(gz).decode("utf-8"))
            self.assertEqual(len(raw["tables"]["episodes"]), 1)
            self.assertEqual(len(raw["tables"]["paper_positions"]), 1)

            restored = import_state_snapshot(dst_cfg, gz)
            self.assertEqual(restored["episodes"], 1)
            self.assertEqual(restored["paper_positions"], 1)
            dst_broker = PaperBroker(dst_cfg.db_path, dst_cfg)
            self.assertEqual(int(dst_broker.get_account_state(1796000000)["open_positions"]), 1)
            self.assertIn("1.25", (Path(dst_dir) / "period_state.json").read_text(encoding="utf-8"))
            self.assertIn("EURUSD SHORT", (Path(dst_dir) / "alerts.jsonl").read_text(encoding="utf-8"))

            snap = _read_health_snapshot(dst_cfg, {"phase": "RUNNING", "started_ts": 1.0})
            self.assertEqual(snap["status"], "ok")
            self.assertEqual(snap["open_positions"], 1)

    def test_backup_and_restore_http_flow(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = SystemConfig(db_path=Path(td) / "cloud.db", initial_equity_usd=110.0)
            gz_sample = export_state_snapshot(cfg)

            get_bucket_resp = MagicMock(status_code=200)
            post_upload_resp = MagicMock(status_code=200)
            get_obj_resp = MagicMock(status_code=200, content=gz_sample)

            with (
                patch.dict("os.environ", {"SUPABASE_URL": "https://example.supabase.co", "SUPABASE_SERVICE_ROLE_KEY": "secret"}),
                patch("gold_ai_trader.data.supabase_sync.requests.get", side_effect=[get_bucket_resp, get_obj_resp]),
                patch("gold_ai_trader.data.supabase_sync.requests.post", return_value=post_upload_resp),
            ):
                up = backup_state_to_supabase(cfg)
                self.assertEqual(up["status"], "UPLOADED")
                down = restore_state_from_supabase(cfg)
                self.assertEqual(down["status"], "RESTORED")

    def test_telegram_commands_formatting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = SystemConfig.forex_desk()
            cfg = SystemConfig(
                db_path=Path(td) / "tg.db",
                initial_equity_usd=100.0,
                profit_lock=cfg.profit_lock,
                risk=cfg.risk,
                trailing=cfg.trailing,
                loss_breathing=cfg.loss_breathing,
                strategy=cfg.strategy,
            )
            MarketStore(cfg.db_path)
            mem = CausalMemoryStore(cfg.db_path)
            broker = PaperBroker(cfg.db_path, cfg)
            prop = TradeProposal("SHORT", 1.085, 1.0872, 1.0674, 0.85, "Sweep PDH + MSS test", "Close above 1.0872", "SIG", ["TF_1H"], "autonomous_quant_engine")
            rv = RiskVerdict(True, 2000.0, 4.4, 2.0, [])
            mem.record_episode("ep_tg_1", 1796000000, "EURUSD", {"macro": {"regime": "NORMAL_INVERSE", "changes_24h_pct": {"dxy": 0.25}}, "structure": {}}, prop, rv)
            broker.open_position("ep_tg_1", "EURUSD", "SHORT", 1796000000, 1.085, 1.0872, 1.0674, 2000.0, 0.001, 0.0002)
            meta = {"phase": "RUNNING", "started_ts": 100.0, "last_backup": "2026-12-04T16:00:00+00:00"}

            self.assertIn("/status", _handle_telegram_command("/help", cfg, meta))
            status_txt = _handle_telegram_command("/status", cfg, meta)
            self.assertIn("RUNNING", status_txt)
            self.assertIn("position active", status_txt)
            self.assertEqual(status_txt, _handle_telegram_command("📊 Statut", cfg, meta))
            pos_txt = _handle_telegram_command("⚡ Positions", cfg, meta)
            self.assertIn("EURUSD SHORT", pos_txt)
            self.assertIn("Sweep PDH + MSS test", pos_txt)
            self.assertIn("Close above 1.0872", pos_txt)
            ana_txt = _handle_telegram_command("🧠 Analyse Marché", cfg, meta)
            self.assertIn("Analyse Multi-Paires", ana_txt)
            self.assertIn("EURUSD", ana_txt)
            self.assertIn("Aucun trade clôturé", _handle_telegram_command("📜 Historique", cfg, meta))
            bak_txt = _handle_telegram_command(
                "💾 Backup",
                cfg,
                meta,
                backup_fn=lambda _c: {"status": "UPLOADED", "bytes_gz": 1234, "ts_utc": "2026-12-04T17:00:00Z"},
            )
            self.assertIn("1.2 Ko", bak_txt)
            self.assertIn("Clavier mis à jour", _handle_telegram_command("▶️ Reprendre", cfg, meta))
            free_txt = _handle_telegram_command("pourquoi ce trade sur eurusd ?", cfg, meta)
            self.assertIn("Sweep PDH + MSS test", free_txt)
            alert_txt = enrich_trade_alert({"title": "EURUSD SHORT (MARKET)", "message": "Entrée 1.08500"}, cfg)
            self.assertIn("Nouveau trade placé", alert_txt)
            self.assertIn("Sweep PDH + MSS test", alert_txt)


if __name__ == "__main__":
    unittest.main()
