"""Strict typed data contracts for every role in the Gold AI Trader Agent."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class AnalystReport:
    role: str                    # "MACRO" | "STRUCTURE" | "CATALYST"
    bias: str                    # "BULLISH" | "BEARISH" | "NEUTRAL"
    confidence: float            # 0.0 .. 1.0
    key_observations: list[str]
    risk_flags: list[str]
    invalidation_notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DebateTurn:
    side: str                    # "BULL" | "BEAR"
    thesis: str
    supporting_evidence: list[str]
    vulnerabilities: list[str]
    invalidation_level: float | None
    conviction: float            # 0.0 .. 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TradeProposal:
    action: str                  # "LONG" | "SHORT" | "WAIT"
    entry_price: float
    stop_loss: float
    take_profit: float
    confidence: float
    thesis_summary: str
    invalidation_condition: str
    regime_signature: str
    rules_applied: list[str] = field(default_factory=list)
    reasoning_source: str = "llm_multi_agent"  # or "deterministic_fallback"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RiskVerdict:
    approved: bool
    size_oz: float
    risk_usd: float
    risk_pct: float
    reward_to_risk: float
    rejection_reasons: list[str] = field(default_factory=list)
    effective_leverage: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CausalPostMortem:
    episode_id: str
    outcome_class: str           # "GOOD_PROCESS_WIN" | "GOOD_PROCESS_LOSS" | "BAD_TIMING_SL_HUNT" | "MACRO_CONTRADICTION" | "BAD_EXECUTION" | "WAIT_SAVED_LOSS" | "WAIT_MISSED_MOVE"
    thesis_validated: bool
    timing_diagnosis: str
    macro_drift_notes: str
    proposed_lesson: str
    proposed_rule_candidate: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
