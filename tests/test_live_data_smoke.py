"""Integration smoke tests against real synced market database (isolated memory DB)."""

import tempfile
import unittest
from pathlib import Path

from gold_ai_trader.agent.llm_client import LLMProvider
from gold_ai_trader.agent.memory import CausalMemoryStore
from gold_ai_trader.agent.orchestrator import GoldAITraderAgent
from gold_ai_trader.config import SystemConfig
from gold_ai_trader.data.store import MarketStore
from gold_ai_trader.engine.mtf import CausalMTFBuilder


class _StructuredProtocolSmokeLLM(LLMProvider):
    """Protocol-only stub verifying orchestrator JSON wiring on real market context."""

    def complete_json(self, system_prompt: str, user_prompt: str, schema_hint=None):
        if "Macro Analyst" in system_prompt:
            return {"bias": "BULLISH", "confidence": 0.7, "key_observations": ["Real yield fell"], "risk_flags": [], "invalidation_notes": "US10Y spike"}
        if "Structure & Liquidity" in system_prompt:
            return {"bias": "NEUTRAL", "confidence": 0.5, "key_observations": ["4H neutral"], "risk_flags": [], "invalidation_notes": "Break 4H"}
        if "Catalyst" in system_prompt:
            return {"bias": "NEUTRAL", "confidence": 0.6, "key_observations": ["Calendar clear"], "risk_flags": [], "invalidation_notes": "Unscheduled Fed"}
        if "BULL Researcher" in system_prompt:
            return {"thesis": "Global gold demand bullish", "supporting_evidence": ["XAU/EUR/JPY up"], "vulnerabilities": ["D1 bearish"], "invalidation_level": 3580.0, "conviction": 0.65}
        if "BEAR Researcher" in system_prompt:
            return {"thesis": "HTF 1D/1W bearish", "supporting_evidence": ["Below 1D EMA20"], "vulnerabilities": ["Strong bounce"], "invalidation_level": 3700.0, "conviction": 0.7}
        return {"action": "WAIT", "entry_price": 3670.0, "stop_loss": 3670.0, "take_profit": 3670.0, "confidence": 0.4, "thesis_summary": "HTF/LTF conflict", "invalidation_condition": "H4 shift", "rules_applied": []}


class TestLiveDataIntegration(unittest.TestCase):
    def test_real_db_has_multi_year_gold_and_macro(self) -> None:
        cfg = SystemConfig()
        store = MarketStore(cfg.db_path)
        gc_15m = store.load_bars("GC_F", "15m")
        paxg_15m = store.load_bars("PAXGUSDT", "15m")
        self.assertGreater(len(gc_15m), 4000)
        self.assertGreater(len(paxg_15m), 15000)

        mtf = CausalMTFBuilder("GC_F", gc_15m, store.load_bars("GC_F", "5m"), store.load_bars("GC_F", "1h"), store.load_bars("GC_F", "1d"))
        with tempfile.TemporaryDirectory() as td:
            mem = CausalMemoryStore(Path(td) / "smoke_mem.db")
            agent = GoldAITraderAgent(store, mem, llm=_StructuredProtocolSmokeLLM(), cfg=cfg, symbol="GC_F")
            res = agent.run_decision_cycle(mtf, gc_15m[-1].ts_utc + 900)
            self.assertEqual(res["proposal"]["action"], "WAIT")
            self.assertIsNotNone(res["bull_debate"])
            self.assertIsNotNone(res["bear_debate"])


if __name__ == "__main__":
    unittest.main()
