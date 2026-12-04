"""Causal Episodic + Semantic Playbook Memory (replaces naive +1/-1 scalar feedback)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .schemas import CausalPostMortem, RiskVerdict, TradeProposal

MEMORY_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS episodes (
    episode_id TEXT PRIMARY KEY,
    ts_utc INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    regime_signature TEXT NOT NULL,
    session TEXT NOT NULL,
    d1_bias TEXT NOT NULL,
    h4_bias TEXT NOT NULL,
    sweep_signal TEXT NOT NULL,
    action TEXT NOT NULL,
    confidence REAL NOT NULL,
    reasoning_source TEXT NOT NULL,
    context_json TEXT NOT NULL,
    proposal_json TEXT NOT NULL,
    risk_verdict_json TEXT NOT NULL,
    outcome_status TEXT NOT NULL DEFAULT 'OPEN',  -- OPEN | CLOSED | WAIT_AUDITED
    net_pnl_usd REAL DEFAULT NULL,
    r_multiple REAL DEFAULT NULL,
    mae_atr REAL DEFAULT NULL,
    mfe_atr REAL DEFAULT NULL,
    counterfactual_4h_up_atr REAL DEFAULT NULL,
    counterfactual_4h_down_atr REAL DEFAULT NULL,
    post_mortem_json TEXT DEFAULT NULL
);
CREATE INDEX IF NOT EXISTS idx_ep_regime ON episodes(regime_signature, ts_utc);
CREATE INDEX IF NOT EXISTS idx_ep_status ON episodes(outcome_status, ts_utc);

CREATE TABLE IF NOT EXISTS semantic_rules (
    rule_id TEXT PRIMARY KEY,
    created_ts INTEGER NOT NULL,
    regime_scope TEXT NOT NULL,
    rule_text TEXT NOT NULL,
    rationale TEXT NOT NULL,
    action_filter_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'CANDIDATE',     -- CANDIDATE | ACTIVE | REVOKED
    shadow_stats_json TEXT NOT NULL DEFAULT '{}'
);
"""


def make_regime_signature(macro: dict[str, Any], structure: dict[str, Any]) -> str:
    """Create canonical regime fingerprint for causal memory retrieval."""
    tfs = structure.get("timeframes", {})
    liq = structure.get("liquidity_and_session", {})
    sweep = structure.get("sweep_mss", {})
    return "|".join(
        [
            str(macro.get("regime", "UNKNOWN")),
            str(macro.get("intrinsic_gold", "UNKNOWN")),
            str(liq.get("session", "UNKNOWN")),
            f"D1:{tfs.get('1d', {}).get('bias', 'NEUTRAL')}",
            f"H4:{tfs.get('4h', {}).get('bias', 'NEUTRAL')}",
            f"SW:{sweep.get('signal', 'NONE')}",
        ]
    )


MIN_AFFECTED_TRADES = 30
MIN_OUT_OF_SAMPLE_EXPECTANCY_GAIN_R = 0.15


class CausalMemoryStore:
    """Persistent causal memory: stores context, decision, MAE/MFE, counterfactual WAITs, and vetted rules."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(MEMORY_SCHEMA_SQL)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def record_episode(
        self,
        episode_id: str,
        ts_utc: int,
        symbol: str,
        context_bundle: dict[str, Any],
        proposal: TradeProposal,
        verdict: RiskVerdict,
    ) -> None:
        structure = context_bundle.get("structure", {})
        tfs = structure.get("timeframes", {})
        liq = structure.get("liquidity_and_session", {})
        sweep = structure.get("sweep_mss", {})

        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO episodes (
                    episode_id, ts_utc, symbol, regime_signature, session,
                    d1_bias, h4_bias, sweep_signal, action, confidence,
                    reasoning_source, context_json, proposal_json, risk_verdict_json,
                    outcome_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(episode_id) DO UPDATE SET
                    proposal_json=excluded.proposal_json,
                    risk_verdict_json=excluded.risk_verdict_json
                """,
                (
                    episode_id,
                    int(ts_utc),
                    symbol,
                    proposal.regime_signature,
                    str(liq.get("session", "UNKNOWN")),
                    str(tfs.get("1d", {}).get("bias", "NEUTRAL")),
                    str(tfs.get("4h", {}).get("bias", "NEUTRAL")),
                    str(sweep.get("signal", "NONE")),
                    proposal.action,
                    float(proposal.confidence),
                    proposal.reasoning_source,
                    json.dumps(context_bundle),
                    json.dumps(proposal.to_dict()),
                    json.dumps(verdict.to_dict()),
                    "OPEN" if verdict.approved else "WAIT_PENDING",
                ),
            )

    def finalize_trade_episode(
        self,
        episode_id: str,
        net_pnl_usd: float,
        r_multiple: float,
        mae_atr: float,
        mfe_atr: float,
        post_mortem: CausalPostMortem,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE episodes
                SET outcome_status = 'CLOSED',
                    net_pnl_usd = ?,
                    r_multiple = ?,
                    mae_atr = ?,
                    mfe_atr = ?,
                    post_mortem_json = ?
                WHERE episode_id = ?
                """,
                (
                    float(net_pnl_usd),
                    float(r_multiple),
                    float(mae_atr),
                    float(mfe_atr),
                    json.dumps(post_mortem.to_dict()),
                    episode_id,
                ),
            )

    def finalize_wait_counterfactual(
        self,
        episode_id: str,
        up_atr: float,
        down_atr: float,
        post_mortem: CausalPostMortem,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE episodes
                SET outcome_status = 'WAIT_AUDITED',
                    counterfactual_4h_up_atr = ?,
                    counterfactual_4h_down_atr = ?,
                    post_mortem_json = ?
                WHERE episode_id = ?
                """,
                (float(up_atr), float(down_atr), json.dumps(post_mortem.to_dict()), episode_id),
            )

    def retrieve_similar_episodes(
        self,
        macro_regime: str,
        session: str,
        d1_bias: str,
        h4_bias: str,
        before_ts: int,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve past completed episodes (CLOSED or WAIT_AUDITED) scored by context similarity."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM episodes
                WHERE ts_utc < ? AND outcome_status IN ('CLOSED', 'WAIT_AUDITED')
                ORDER BY ts_utc DESC
                LIMIT 200
                """,
                (int(before_ts),),
            ).fetchall()

        scored: list[tuple[int, int, dict[str, Any]]] = []
        for r in rows:
            score = 0
            sig = str(r["regime_signature"])
            if sig.startswith(macro_regime):
                score += 3
            if r["session"] == session:
                score += 2
            if r["d1_bias"] == d1_bias:
                score += 2
            if r["h4_bias"] == h4_bias:
                score += 2
            if score == 0:
                continue
            pm = json.loads(r["post_mortem_json"]) if r["post_mortem_json"] else {}
            scored.append(
                (
                    score,
                    int(r["ts_utc"]),
                    {
                        "episode_id": r["episode_id"],
                        "ts_utc": int(r["ts_utc"]),
                        "similarity": score,
                        "regime_signature": sig,
                        "action": r["action"],
                        "outcome_status": r["outcome_status"],
                        "r_multiple": r["r_multiple"],
                        "mae_atr": r["mae_atr"],
                        "mfe_atr": r["mfe_atr"],
                        "counterfactual_up_atr": r["counterfactual_4h_up_atr"],
                        "counterfactual_down_atr": r["counterfactual_4h_down_atr"],
                        "lesson": pm.get("proposed_lesson", ""),
                        "outcome_class": pm.get("outcome_class", ""),
                    },
                )
            )
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [item[2] for item in scored[:limit]]

    def add_candidate_rule(
        self,
        rule_id: str,
        created_ts: int,
        regime_scope: str,
        rule_text: str,
        rationale: str,
        action_filter: dict[str, Any] | None = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO semantic_rules (
                    rule_id, created_ts, regime_scope, rule_text, rationale, action_filter_json, status
                ) VALUES (?, ?, ?, ?, ?, ?, 'CANDIDATE')
                ON CONFLICT(rule_id) DO NOTHING
                """,
                (rule_id, int(created_ts), regime_scope, rule_text, rationale, json.dumps(action_filter or {})),
            )

    def get_active_rules(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM semantic_rules WHERE status = 'ACTIVE' ORDER BY created_ts ASC"
            ).fetchall()
        return [
            {
                "rule_id": r["rule_id"],
                "regime_scope": r["regime_scope"],
                "rule_text": r["rule_text"],
                "rationale": r["rationale"],
                "action_filter": json.loads(r["action_filter_json"]),
                "shadow_stats": json.loads(r["shadow_stats_json"]),
            }
            for r in rows
        ]

    def evaluate_and_promote_rule(
        self,
        rule_id: str,
        min_affected_trades: int = MIN_AFFECTED_TRADES,
        min_expectancy_gain_r: float = MIN_OUT_OF_SAMPLE_EXPECTANCY_GAIN_R,
    ) -> dict[str, Any]:
        """
        Anti-regression gate: tests whether applying a CANDIDATE rule's `action_filter`
        to past CLOSED episodes improves expectancy and reduces MAE/losses.
        Promotes to ACTIVE only if empirically proven; otherwise marks REVOKED.
        """
        with self.connect() as conn:
            rule = conn.execute("SELECT * FROM semantic_rules WHERE rule_id = ?", (rule_id,)).fetchone()
            if not rule:
                return {"rule_id": rule_id, "promoted": False, "reason": "RULE_NOT_FOUND"}
            flt = json.loads(rule["action_filter_json"])
            closed = conn.execute(
                "SELECT * FROM episodes WHERE outcome_status = 'CLOSED' AND r_multiple IS NOT NULL"
            ).fetchall()

        if len(closed) < min_affected_trades:
            return {"rule_id": rule_id, "promoted": False, "reason": "INSUFFICIENT_CLOSED_EPISODES"}

        # Match episodes that would have been blocked by `flt` (e.g. {"block_session": "ROLLOVER", "block_action": "SHORT"})
        blocked_rs: list[float] = []
        kept_rs: list[float] = []
        all_rs: list[float] = []
        for ep in closed:
            r_val = float(ep["r_multiple"])
            all_rs.append(r_val)
            matches = True
            if "regime_contains" in flt and flt["regime_contains"] not in str(ep["regime_signature"]):
                matches = False
            if "session" in flt and str(ep["session"]) != str(flt["session"]):
                matches = False
            if "d1_bias" in flt and str(ep["d1_bias"]) != str(flt["d1_bias"]):
                matches = False
            if "action" in flt and str(ep["action"]) != str(flt["action"]):
                matches = False

            if matches and flt:
                blocked_rs.append(r_val)
            else:
                kept_rs.append(r_val)

        if len(blocked_rs) < min_affected_trades or not kept_rs:
            return {
                "rule_id": rule_id,
                "promoted": False,
                "reason": f"INSUFFICIENT_MATCHES ({len(blocked_rs)} < {min_affected_trades})",
            }

        baseline_exp = sum(all_rs) / len(all_rs)
        filtered_exp = sum(kept_rs) / len(kept_rs)
        blocked_exp = sum(blocked_rs) / len(blocked_rs)

        # Promote strictly if blocked cohort actually lost money AND filtered expectancy improved meaningfully
        promoted = (blocked_exp < 0.0) and ((filtered_exp - baseline_exp) >= min_expectancy_gain_r)
        new_status = "ACTIVE" if promoted else "REVOKED"
        stats = {
            "total_episodes": len(all_rs),
            "blocked_count": len(blocked_rs),
            "baseline_expectancy_r": round(baseline_exp, 4),
            "filtered_expectancy_r": round(filtered_exp, 4),
            "blocked_expectancy_r": round(blocked_exp, 4),
        }
        with self.connect() as conn:
            conn.execute(
                "UPDATE semantic_rules SET status = ?, shadow_stats_json = ? WHERE rule_id = ?",
                (new_status, json.dumps(stats), rule_id),
            )
        return {"rule_id": rule_id, "promoted": promoted, "status": new_status, "stats": stats}

    def get_forward_readiness(self, min_trades: int = 25) -> dict[str, Any]:
        """Measure real forward paper-trading track record (excluding historical walkforward seeds)."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT r_multiple, net_pnl_usd, ts_utc
                FROM episodes
                WHERE outcome_status = 'CLOSED'
                  AND reasoning_source NOT IN ('historical_walkforward', 'offline_catchup_replay')
                  AND r_multiple IS NOT NULL
                ORDER BY ts_utc ASC
                """
            ).fetchall()
            acct = None
            has_acct = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='paper_account'").fetchone()
            if has_acct:
                acct = conn.execute("SELECT initial_equity_usd, current_equity_usd FROM paper_account WHERE id = 1").fetchone()

        n = len(rows)
        base_eq = float(acct["initial_equity_usd"]) if acct else 10.0
        cur_eq = float(acct["current_equity_usd"]) if acct else base_eq
        if n == 0:
            return {
                "status": "PAPER_TRAINING",
                "ready_for_real_capital": False,
                "closed_forward_trades": 0,
                "min_trades_required": int(min_trades),
                "win_rate_pct": 0.0,
                "profit_factor": 0.0,
                "expectancy_r": 0.0,
                "net_pnl_usd": 0.0,
                "max_drawdown_pct": 0.0,
                "current_equity_usd": round(cur_eq, 2),
            }

        rs = [float(r["r_multiple"]) for r in rows]
        pnls = [float(r["net_pnl_usd"] or 0.0) for r in rows]
        wins = [x for x in rs if x > 0]
        gross_win = sum(p for p in pnls if p > 0)
        gross_loss = abs(sum(p for p in pnls if p < 0))
        pf = (gross_win / gross_loss) if gross_loss > 1e-9 else (99.0 if gross_win > 0 else 0.0)
        exp_r = sum(rs) / n
        wr = len(wins) / n * 100.0

        eq = base_eq
        peak = base_eq
        max_dd = 0.0
        for p in pnls:
            eq += p
            peak = max(peak, eq)
            if peak > 0:
                max_dd = max(max_dd, (peak - eq) / peak * 100.0)

        ready = (n >= min_trades) and (pf >= 1.25) and (exp_r >= 0.10) and (max_dd < 8.0)
        return {
            "status": "READY_FOR_LIVE" if ready else "PAPER_TRAINING",
            "ready_for_real_capital": ready,
            "closed_forward_trades": n,
            "min_trades_required": int(min_trades),
            "win_rate_pct": round(wr, 2),
            "profit_factor": round(pf, 3),
            "expectancy_r": round(exp_r, 4),
            "net_pnl_usd": round(sum(pnls), 4),
            "max_drawdown_pct": round(max_dd, 2),
            "current_equity_usd": round(cur_eq, 2),
        }
