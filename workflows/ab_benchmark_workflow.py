"""Blind historical A/B benchmark: Baseline Quant V2 vs Antigravity Multi-Agent Brain."""

import json
import subprocess

ANALYST_SCHEMA = {
    "type": "object",
    "properties": {
        "bias": {"type": "string", "enum": ["BULLISH", "BEARISH", "NEUTRAL"]},
        "confidence": {"type": "number"},
        "key_observations": {"type": "array", "items": {"type": "string"}},
        "risk_flags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["bias", "confidence", "key_observations", "risk_flags"],
}

DEBATE_SCHEMA = {
    "type": "object",
    "properties": {
        "thesis": {"type": "string"},
        "vulnerabilities": {"type": "array", "items": {"type": "string"}},
        "conviction": {"type": "number"},
    },
    "required": ["thesis", "vulnerabilities", "conviction"],
}

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["LONG", "SHORT", "WAIT"]},
        "confidence": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": ["action", "confidence", "rationale"],
}


async def evaluate_case(case: dict) -> dict:
    ts = int(case["sig_ts"])
    sym = args.get("symbol", "PAXGUSDT")
    proc = subprocess.run(
        ["python3", "-m", "gold_ai_trader.main", "context-at", "--symbol", sym, "--as-of-ts", str(ts)],
        capture_output=True,
        text=True,
        check=True,
    )
    ctx = json.loads(proc.stdout)

    # 2 parallel analysts (Macro + Structure)
    macro_r, struct_r = await parallel(
        [
            ("Macro", f"Gold Macro Analyst (blind historical snapshot, NO future info). Output via finish().\n{json.dumps(ctx['macro'])}"),
            ("Structure", f"Gold Top-Down Structure Analyst (1W/1D/4H/1H/15m + Sweep+MSS + Session). Output via finish().\n{json.dumps(ctx['structure'])}"),
        ],
        lambda spec: agent(spec[1], schema=ANALYST_SCHEMA, role=f"{spec[0]}@{ts}", model="flash"),
    )

    # Adversarial Bull vs Bear debate
    deb_in = {"macro": macro_r, "structure": struct_r, "sweep": ctx["structure"]["sweep_mss"], "session": ctx["structure"]["liquidity_and_session"]["session"]}
    bull_r, bear_r = await parallel(
        [
            ("Bull", f"Argue BULLISH case & vulnerabilities strictly from data. Output via finish().\n{json.dumps(deb_in)}"),
            ("Bear", f"Argue BEARISH case & vulnerabilities strictly from data. Output via finish().\n{json.dumps(deb_in)}"),
        ],
        lambda spec: agent(spec[1], schema=DEBATE_SCHEMA, role=f"{spec[0]}@{ts}", model="inherit"),
    )

    # Lead Strategist decision (blind to future!)
    dec = await agent(
        f"You are Lead Gold Strategist. A quantitative Sweep+MSS setup ({case['dir']}) triggered at price {ctx['structure']['liquidity_and_session']['current_price']}. "
        "Decide whether to TAKE it (`LONG` or `SHORT`) or VETO it (`WAIT`) based on HTF alignment, macro regime, intrinsic demand, and Bull vs Bear vulnerabilities. Output via finish().\n"
        f"{json.dumps({'macro_report': macro_r, 'structure_report': struct_r, 'bull': bull_r, 'bear': bear_r, 'raw_macro': ctx['macro'], 'raw_tfs': ctx['structure']['timeframes'], 'sweep': ctx['structure']['sweep_mss']})}",
        schema=DECISION_SCHEMA,
        role=f"Strategist@{ts}",
        model="inherit",
    )
    return {
        "fold": case["fold"],
        "sig_ts": ts,
        "baseline_dir": case["dir"],
        "baseline_pnl": case["pnl"],
        "baseline_r": case["r"],
        "agent_action": dec["action"],
        "agent_conf": dec["confidence"],
        "agent_rationale": dec["rationale"],
    }


cases = args["cases"]
phase("Blind A/B Evaluation")
results = await parallel(cases, evaluate_case)

baseline_sum = round(sum(r["baseline_pnl"] for r in results), 2)
agent_sum = round(sum(r["baseline_pnl"] for r in results if r["agent_action"] == r["baseline_dir"]), 2)
print(json.dumps({
    "cases": results,
    "baseline_total_pnl": baseline_sum,
    "agent_filtered_total_pnl": agent_sum,
    "delta_pnl": round(agent_sum - baseline_sum, 2),
}, indent=2))
