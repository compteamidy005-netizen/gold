"""Antigravity multi-agent Gold AI Trader workflow (zero external API keys)."""

import json
import subprocess


def _run_cli(cli_args: list[str]) -> dict:
    proc = subprocess.run(
        ["python3", "-m", "gold_ai_trader.main", *cli_args],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


symbol = args.get("symbol", "GC_F")
prep_args = ["prepare-cycle", "--symbol", symbol]
if args.get("no_sync", False):
    prep_args.append("--no-sync")

phase("Perception")
prep = _run_cli(prep_args)
ctx = prep["context"]
acct = prep["account"]
closures = prep["closures"]
log(
    f"Prepared {symbol}: price={ctx['structure']['liquidity_and_session']['current_price']} "
    f"session={ctx['structure']['liquidity_and_session']['session']} "
    f"regime={ctx['macro']['regime']} equity={acct['current_equity_usd']}"
)

ANALYST_SCHEMA = {
    "type": "object",
    "properties": {
        "bias": {"type": "string", "enum": ["BULLISH", "BEARISH", "NEUTRAL"]},
        "confidence": {"type": "number"},
        "key_observations": {"type": "array", "items": {"type": "string"}},
        "risk_flags": {"type": "array", "items": {"type": "string"}},
        "invalidation_notes": {"type": "string"},
    },
    "required": ["bias", "confidence", "key_observations", "risk_flags", "invalidation_notes"],
}

DEBATE_SCHEMA = {
    "type": "object",
    "properties": {
        "thesis": {"type": "string"},
        "supporting_evidence": {"type": "array", "items": {"type": "string"}},
        "vulnerabilities": {"type": "array", "items": {"type": "string"}},
        "invalidation_level": {"type": ["number", "null"]},
        "conviction": {"type": "number"},
    },
    "required": ["thesis", "supporting_evidence", "vulnerabilities", "invalidation_level", "conviction"],
}

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["LONG", "SHORT", "WAIT"]},
        "entry_price": {"type": "number"},
        "stop_loss": {"type": "number"},
        "take_profit": {"type": "number"},
        "confidence": {"type": "number"},
        "thesis_summary": {"type": "string"},
        "invalidation_condition": {"type": "string"},
        "rules_applied": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "action",
        "entry_price",
        "stop_loss",
        "take_profit",
        "confidence",
        "thesis_summary",
        "invalidation_condition",
        "rules_applied",
    ],
}

AUDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "outcome_class": {
            "type": "string",
            "enum": [
                "GOOD_PROCESS_WIN",
                "GOOD_PROCESS_LOSS",
                "BAD_TIMING_SL_HUNT",
                "MACRO_CONTRADICTION",
                "BAD_EXECUTION",
                "WAIT_SAVED_LOSS",
                "WAIT_MISSED_MOVE",
            ],
        },
        "thesis_validated": {"type": "boolean"},
        "timing_diagnosis": {"type": "string"},
        "macro_drift_notes": {"type": "string"},
        "proposed_lesson": {"type": "string"},
        "proposed_rule_candidate": {"type": ["string", "null"]},
    },
    "required": [
        "outcome_class",
        "thesis_validated",
        "timing_diagnosis",
        "macro_drift_notes",
        "proposed_lesson",
        "proposed_rule_candidate",
    ],
}

phase("Analysts")
analyst_specs = [
    (
        "Macro Analyst",
        f"You are an institutional Gold (XAU) Macro Analyst. Analyze ONLY the provided JSON facts (DXY, real yields DFII10, XAU/EUR/JPY intrinsic demand, macro divergence, similar past episodes). Output via finish().\nData:\n{json.dumps({'macro': ctx['macro'], 'similar_past_episodes': ctx['similar_past_episodes']})}",
    ),
    (
        "Structure Analyst",
        f"You are a Top-Down Gold Structure & Liquidity Analyst (1W->1D->4H->1H->15m, Asian/London/NY sessions, Sweep+MSS, ATR budget). Cite exact numbers. Output via finish().\nData:\n{json.dumps({'structure': ctx['structure'], 'active_playbook_rules': ctx['active_playbook_rules']})}",
    ),
    (
        "Catalyst Analyst",
        f"You are a Gold Macro Catalyst & News Analyst. Evaluate calendar blackout/post-news window and whether news aligns or is priced in vs 24h price change. Output via finish().\nData:\n{json.dumps({'news_calendar': ctx['news_calendar'], 'changes_24h_pct': ctx['macro']['changes_24h_pct']})}",
    ),
]
reports = await parallel(
    analyst_specs,
    lambda spec: agent(spec[1], schema=ANALYST_SCHEMA, role=spec[0], model="flash"),
)
log(f"Analysts biases: {[r['bias'] for r in reports]}")

phase("Debate")
debate_input = {
    "price": ctx["structure"]["liquidity_and_session"]["current_price"],
    "atr_15m": ctx["structure"]["sweep_mss"]["atr_15m"],
    "macro_report": reports[0],
    "structure_report": reports[1],
    "catalyst_report": reports[2],
    "similar_past_episodes": ctx["similar_past_episodes"],
    "active_playbook_rules": ctx["active_playbook_rules"],
}
debate_specs = [
    (
        "Bull Researcher",
        f"Argue the strongest objective BULLISH case (and state exact vulnerabilities/invalidation_level) from these reports. Do not invent numbers. Output via finish().\n{json.dumps(debate_input)}",
    ),
    (
        "Bear Researcher",
        f"Argue the strongest objective BEARISH case (and state exact vulnerabilities/invalidation_level) from these reports. Do not invent numbers. Output via finish().\n{json.dumps(debate_input)}",
    ),
]
bull_res, bear_res = await parallel(
    debate_specs,
    lambda spec: agent(spec[1], schema=DEBATE_SCHEMA, role=spec[0], model="inherit"),
)

phase("Decision")
strat_prompt = (
    "You are the Lead Gold (XAU) Strategist. Synthesize the 3 analyst reports, the Bull vs Bear debate, "
    "similar past episodes, and active playbook rules.\n"
    "Rules:\n"
    "- Default to WAIT if HTF (1D/4H) conflicts sharply, regime is DECOUPLED_TRANSITION without strong divergence, calendar is in blackout, or conviction < 0.65.\n"
    "- If LONG or SHORT: stop_loss MUST be 0.8x to 4.0x atr_15m away, R:R >= 2.0 (target >= 3.0R on Asia breakouts), and TP move >= $10.00 (100+ pips, zero 10-pip scalps).\n"
    "- Factor upcoming_high_impact & recent_surprises into directional conviction and event risk.\n"
    f"- Current account open_positions={acct['open_positions']} (if >= 1, choose WAIT).\n"
    "Output strictly via finish().\n"
    f"Input:\n{json.dumps({'account': acct, 'price': ctx['structure']['liquidity_and_session']['current_price'], 'atr_15m': ctx['structure']['sweep_mss']['atr_15m'], 'session': ctx['structure']['liquidity_and_session']['session'], 'asia_breakout': ctx['structure'].get('asia_breakout'), 'news_calendar': ctx['news_calendar'], 'reports': reports, 'bull': bull_res, 'bear': bear_res, 'active_rules': ctx['active_playbook_rules'], 'similar_episodes': ctx['similar_past_episodes']})}"
)
decision = await agent(strat_prompt, schema=DECISION_SCHEMA, role="Lead Strategist", model="inherit")

committed = _run_cli(["commit-decision", "--symbol", symbol, "--decision-json", json.dumps(decision)])
log(f"Decision committed: action={committed['proposal']['action']} approved={committed['risk_verdict']['approved']} reasons={committed['risk_verdict']['rejection_reasons']}")

phase("CausalAudit")
audit_results = []
for ct in closures.get("closed_trades", []):
    aud = await agent(
        f"You are a Causal Trading Post-Mortem Auditor. Diagnose WHY this trade had this MAE/MFE/PnL (never scalar +1/-1). Output via finish().\nTrade:\n{json.dumps(ct)}",
        schema=AUDIT_SCHEMA,
        role=f"Audit Trade {ct['episode_id'][:8]}",
        model="flash",
    )
    payload = {**aud, **ct, "kind": "TRADE", "ts_utc": ctx["as_of_ts"]}
    audit_results.append(_run_cli(["save-postmortem", "--audit-json", json.dumps(payload)]))

for mw in closures.get("matured_waits", [])[:5]:
    aud = await agent(
        f"You are a Counterfactual WAIT Auditor. Did waiting save us from a chop/loss or miss a clean move? Output via finish().\nWait episode:\n{json.dumps(mw)}",
        schema=AUDIT_SCHEMA,
        role=f"Audit WAIT {mw['episode_id'][:8]}",
        model="flash",
    )
    payload = {**aud, **mw, "kind": "WAIT", "ts_utc": ctx["as_of_ts"]}
    audit_results.append(_run_cli(["save-postmortem", "--audit-json", json.dumps(payload)]))

print(json.dumps({
    "symbol": symbol,
    "price": ctx["structure"]["liquidity_and_session"]["current_price"],
    "reports": reports,
    "bull": bull_res,
    "bear": bear_res,
    "committed": committed,
    "audits_saved": len(audit_results),
}, indent=2))
