"""Unified CLI for Gold AI Trader: sync, inspect, purged walk-forward, and agent decision cycle."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace

from .agent.catchup import DEFAULT_CATCHUP_SYMBOLS, run_offline_catchup_and_briefing
from .agent.llm_client import build_default_llm_client
from .agent.live_broker import BinanceExecutionAdapter
from .agent.memory import CausalMemoryStore, make_regime_signature
from .agent.orchestrator import GoldAITraderAgent, quant_baseline_policy
from .agent.paper_broker import PaperBroker
from .agent.risk import RiskEnforcer
from .agent.schemas import CausalPostMortem, TradeProposal
from .config import SystemConfig, get_instrument_spec
from .data.csv_ingestor import import_csv_or_zip_to_store, sync_histdata_year
from .data.store import MarketStore
from .data.sync import sync_all
from .data.xauusd_ingestor import SWISSQUOTE_URLS, fetch_forex_bbo, load_mtf_inputs_for_symbol
from .engine.mtf import CausalMTFBuilder
from .engine.portfolio_simulator import PortfolioSimulator
from .engine.quant_tools import (
    CausalMacroCache,
    analyze_macro_regime,
    analyze_news_and_calendar,
    analyze_structure_mtf,
    compute_atr,
)
from .engine.simulator import (
    ExecutionSimulator,
    monte_carlo_bootstrap,
    summarize_performance,
)


def run_walkforward_audit(
    symbol: str = "EURUSD",
    n_folds: int = 3,
    embargo_bars: int = 16,
    cost_mult: float = 1.0,
    cfg_override: SystemConfig | None = None,
) -> dict:
    """
    Run Purged & Embargoed Walk-Forward audit on real stored 15m data + friction stress test.
    Note: Evaluates the deterministic quantitative baseline causally at every 15m bar close.
    """
    spec = get_instrument_spec(symbol)
    if cfg_override is not None:
        cfg = cfg_override
    elif spec.asset_class == "FOREX":
        cfg = SystemConfig.forex_desk()
    else:
        cfg = SystemConfig()
    if cost_mult != 1.0:
        cfg = replace(
            cfg,
            costs=replace(
                cfg.costs,
                base_half_spread_usd=cfg.costs.base_half_spread_usd * cost_mult,
                base_slippage_usd=cfg.costs.base_slippage_usd * cost_mult,
                commission_per_oz_round_trip=cfg.costs.commission_per_oz_round_trip * cost_mult,
            ),
        )
    store = MarketStore(cfg.db_path)
    bars_15m = store.load_bars(symbol, "15m")
    bars_5m = store.load_bars(symbol, "5m")
    bars_1h = store.load_bars(symbol, "1h")
    bars_1d = store.load_bars(symbol, "1d")

    if len(bars_15m) < 400:
        return {"error": f"Insufficient 15m bars for {symbol}: {len(bars_15m)}"}

    mtf = CausalMTFBuilder(symbol, bars_15m, bars_5m, bars_1h, bars_1d)
    macro_cache = CausalMacroCache(store, symbol)
    atr_series = [compute_atr(bars_15m[max(0, i - 20) : i + 1], 14) for i in range(len(bars_15m))]

    # Pre-build chronological fold slices (skip initial 200 bars warmup for 1D/4H EMAs)
    warmup = 200
    usable = len(bars_15m) - warmup
    fold_size = usable // n_folds
    fold_reports: list[dict] = []
    all_trades = []
    spread_ref = (spec.base_half_spread * 2.0) if spec.asset_class == "FOREX" else (cfg.costs.base_half_spread_usd * 2.0)

    for f in range(n_folds):
        f_start = warmup + f * fold_size + (embargo_bars if f > 0 else 0)
        f_end = warmup + (f + 1) * fold_size if f < n_folds - 1 else len(bars_15m)
        if f_end - f_start < 100:
            continue

        fold_bars = bars_15m[:f_end]  # simulator starts at f_start, sees only history <= idx
        init_eq = float(cfg.initial_equity_usd)
        sim = ExecutionSimulator(cfg, initial_equity=init_eq)
        peak_eq = [init_eq]
        day_track: dict[str, float | int] = {"day": -1, "start_eq": init_eq}
        rf_wf = RiskEnforcer(cfg)

        def signal_fn(idx: int, bar, equity: float):
            peak_eq[0] = max(peak_eq[0], equity)
            day_id = bar.ts_utc // 86400
            if day_id != day_track["day"]:
                day_track["day"] = day_id
                day_track["start_eq"] = equity
            daily_pnl_now = equity - float(day_track["start_eq"])
            as_of_ts = bar.ts_utc + 900
            snap = mtf.snapshot(as_of_ts, lookback=120)
            structure = analyze_structure_mtf(snap, cfg)
            macro = analyze_macro_regime(store, symbol, as_of_ts, cache=macro_cache)
            news_cal = analyze_news_and_calendar(store, as_of_ts, cfg, cache=macro_cache)
            prop = quant_baseline_policy(structure, macro, news_cal, cfg, symbol=symbol)
            if prop.action == "WAIT":
                return None
            atr_15 = float(structure["sweep_mss"].get("atr_15m") or (20.0 * spec.pip_size if spec.asset_class == "FOREX" else 10.0))
            stop_dist = abs(prop.entry_price - prop.stop_loss)
            if stop_dist <= 0 or atr_15 <= 0:
                return None
            verdict = rf_wf.validate(
                proposal=prop,
                equity_usd=equity,
                peak_equity_usd=peak_eq[0],
                daily_pnl_usd=daily_pnl_now,
                atr_15m=atr_15,
                current_spread_usd=spread_ref,
                calendar_status=news_cal["calendar_status"],
                open_positions=0,
                symbol=symbol,
            )
            if not verdict.approved:
                return None
            target_rr = round(abs(prop.take_profit - prop.entry_price) / stop_dist, 4)
            return {
                "symbol": symbol,
                "direction": prop.action,
                "stop_loss": prop.stop_loss,
                "take_profit": prop.take_profit,
                "target_rr": target_rr,
                "size_oz": verdict.size_oz,
                "atr": atr_15,
                "reanchor_tp": True,
                "metadata": {"thesis": prop.thesis_summary},
            }

        trades, eq_curve = sim.run(fold_bars, signal_fn, atr_series[:f_end], start_idx=f_start)
        perf = summarize_performance(trades, init_eq, eq_curve)
        fold_reports.append({
            "fold": f + 1,
            "start_ts": bars_15m[f_start].ts_utc,
            "end_ts": bars_15m[f_end - 1].ts_utc,
            "bars": f_end - f_start,
            "metrics": perf,
        })
        all_trades.extend(trades)

    overall = summarize_performance(all_trades, float(cfg.initial_equity_usd))
    mc = monte_carlo_bootstrap(all_trades, float(cfg.initial_equity_usd), n_sims=500)
    return {
        "symbol": symbol,
        "cost_multiplier": cost_mult,
        "total_15m_bars": len(bars_15m),
        "folds": fold_reports,
        "overall_oos": overall,
        "monte_carlo": mc,
    }


def benchmark_presets_on_history(
    symbol: str = "EURUSD",
    initial_capital: float = 110.0,
    use_asymmetric_runner: bool = True,
    n_folds: int = 3,
) -> list[dict]:
    """Compare all 7 SystemConfig.desk_preset profiles on real OOS bars ranked by daily USD avg & DD."""
    presets = (
        "weekly_runner",
        "weekly_trailing",
        "breathing",
        "a_plus",
        "profit_only",
        "conservative",
        "daily_strict_baseline",
    )
    summary: list[dict] = []
    for pname in presets:
        cfg = SystemConfig.desk_preset(
            preset=pname,  # type: ignore[arg-type]
            initial_equity_usd=initial_capital,
            use_asymmetric_runner=use_asymmetric_runner,
        )
        res = run_walkforward_audit(symbol=symbol, n_folds=n_folds, cfg_override=cfg)
        if "error" in res:
            summary.append({"preset": pname, "error": res["error"]})
            continue
        oos = res.get("overall_oos", {})
        folds = res.get("folds") or []
        span_sec = max(86400, sum(max(0, int(f["end_ts"]) - int(f["start_ts"])) for f in folds))
        trading_days = max(1.0, (span_sec / 86400.0) * (5.0 / 7.0))
        net_usd = float(oos.get("net_pnl_usd") or 0.0)
        summary.append({
            "preset": pname,
            "runner_mode": "BE1.8_8R" if use_asymmetric_runner else "BE1.2_3.5R",
            "avg_daily_pnl_usd": round(net_usd / trading_days, 2),
            "avg_weekly_pnl_usd": round((net_usd / trading_days) * 5.0, 2),
            "net_pnl_usd": round(net_usd, 2),
            "profit_factor": oos.get("profit_factor", 0.0),
            "max_dd_pct": oos.get("max_drawdown_pct", 0.0),
            "total_trades": oos.get("total_trades", 0),
        })
    return sorted(summary, key=lambda x: (x.get("avg_daily_pnl_usd", -9999.0), -x.get("max_dd_pct", 9999.0)), reverse=True)


def _prepare_symbol_mtf(store: MarketStore, symbol: str, cfg: SystemConfig) -> tuple[CausalMTFBuilder, int, dict]:
    bundle = load_mtf_inputs_for_symbol(store, symbol)
    mb = bundle["mtf_bars"]
    b15 = mb["15m"]
    b1h = mb["1h"]
    mtf = CausalMTFBuilder(symbol, b15, mb["5m"], b1h, mb["1d"])
    as_of = (b15[-1].ts_utc + 900) if b15 else (b1h[-1].ts_utc + 3600)
    meta: dict = {
        "spot_counts": bundle["spot_counts"],
        "mtf_proxy_used": bundle["mtf_proxy_used"],
        "mtf_source": bundle["mtf_source"],
    }
    if symbol.upper() in SWISSQUOTE_URLS:
        try:
            q = fetch_forex_bbo(symbol, cfg=cfg)
            meta["spot_quote"] = {
                "bid": q.bid,
                "ask": q.ask,
                "mid": q.mid,
                "spread": q.spread,
                "server": q.server,
                "profile": q.profile,
                "is_market_open": q.is_market_open,
                "age_sec": q.age_sec,
            }
            if q.ts_ms > 0:
                as_of = max(as_of, int(q.ts_ms // 1000))
        except Exception:
            meta["spot_quote"] = None
    return mtf, as_of, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Gold AI Trader CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("sync", help="Synchronize real market, macro, calendar, and news feeds")

    p_insp = sub.add_parser("inspect", help="Inspect current causal MTF, Macro, and News state")
    p_insp.add_argument("--symbol", default="GC_F")

    p_wf = sub.add_parser("walkforward", help="Run purged walk-forward + Monte Carlo audit")
    p_wf.add_argument("--symbol", default="GC_F")
    p_wf.add_argument("--folds", type=int, default=3)
    p_wf.add_argument("--cost-mult", type=float, default=1.0)

    p_ag = sub.add_parser("agent-cycle", help="Run one cognitive AI Trader decision cycle")
    p_ag.add_argument("--symbol", default="GC_F")

    p_prep = sub.add_parser("prepare-cycle", help="Sync data & output full causal JSON context for Antigravity workflow")
    p_prep.add_argument("--symbol", default="GC_F")
    p_prep.add_argument("--no-sync", action="store_true")

    p_com = sub.add_parser("commit-decision", help="Validate Strategist JSON via RiskEnforcer and persist paper position/episode")
    p_com.add_argument("--symbol", default="GC_F")
    p_com.add_argument("--decision-json", default="")
    p_com.add_argument("--decision-file", default="")

    p_chk = sub.add_parser("check-closures", help="Check open paper positions & matured WAIT episodes")
    p_chk.add_argument("--symbol", default="GC_F")

    p_pm = sub.add_parser("save-postmortem", help="Persist CausalAuditor JSON and run rule anti-regression gate")
    p_pm.add_argument("--audit-json", default="")
    p_pm.add_argument("--audit-file", default="")

    p_ctx = sub.add_parser("context-at", help="Output strictly causal historical context snapshot at exact UTC timestamp")
    p_ctx.add_argument("--symbol", default="PAXGUSDT")
    p_ctx.add_argument("--as-of-ts", type=int, required=True)

    p_rd = sub.add_parser("readiness", help="Report forward paper track record vs live capital gate")
    p_rd.add_argument("--min-trades", type=int, default=25)

    p_ex = sub.add_parser("check-exchange", help="Verify real Binance exchange filters, API key status, and live gate")
    p_ex.add_argument("--symbol", default="PAXGUSDT")
    p_ex.add_argument("--mode", default=None)

    sub.add_parser("parity", help="Report execution parity, slippage drift, playbook blocks, and WAIT precision")

    p_bm = sub.add_parser("benchmark-presets", help="Compare all 7 stabilization presets on real history")
    p_bm.add_argument("--symbol", default="EURUSD")
    p_bm.add_argument("--capital", type=float, default=110.0)
    p_bm.add_argument("--no-runner", action="store_true", help="Benchmark BE 1.2R / 3.5R mode instead of Asymmetric Runner")

    p_csv = sub.add_parser("import-csv", help="Import MT5/HistData CSV or ZIP into MarketStore SQLite")
    p_csv.add_argument("--path", required=True)
    p_csv.add_argument("--symbol", required=True)
    p_csv.add_argument("--source-tf", default="1m")
    p_csv.add_argument("--tz-offset", type=int, default=-5)
    p_csv.add_argument("--overwrite", action="store_true")

    p_hd = sub.add_parser("sync-histdata", help="Download HistData M1 ZIPs and backfill 5m/15m/1h in SQLite")
    p_hd.add_argument("--year", type=int, default=2026)
    p_hd.add_argument("--dest", default="/storage/emulated/0/IA TRADER/csv_2026")

    p_pa = sub.add_parser("portfolio-ab", help="Run chronological multi-pair PortfolioSimulator across stored years")
    p_pa.add_argument("--symbols", default="EURUSD,USDJPY,USDCAD")
    p_pa.add_argument("--capital", type=float, default=110.0)
    p_pa.add_argument("--year", type=int, default=0, help="0=all stored years, else 2024/2025/2026")

    p_cu = sub.add_parser("catchup", help="Sync missed data after offline gap, activate missed trades, and print French briefing")
    p_cu.add_argument("--symbols", default=",".join(DEFAULT_CATCHUP_SYMBOLS))
    p_cu.add_argument("--hours", type=float, default=0.0, help="Lookback hours override (0 = auto since last episode/cursor)")
    p_cu.add_argument("--no-sync", action="store_true", help="Skip live network sync (replay stored DB bars only)")
    p_cu.add_argument("--dry-run", action="store_true", help="Preview missed setups without opening paper positions")
    p_cu.add_argument("--json", action="store_true", help="Output full JSON report instead of concise French briefing")

    args = parser.parse_args()
    sym_arg = str(getattr(args, "symbol", "")).upper()
    cfg = SystemConfig.forex_desk() if get_instrument_spec(sym_arg).asset_class == "FOREX" else SystemConfig()

    if args.cmd == "sync":
        print(json.dumps(sync_all(cfg), indent=2))
    elif args.cmd == "inspect":
        store = MarketStore(cfg.db_path)
        mtf, as_of, meta = _prepare_symbol_mtf(store, args.symbol, cfg)
        snap = mtf.snapshot(as_of)
        out = {
            "structure": analyze_structure_mtf(snap, cfg),
            "macro": analyze_macro_regime(store, args.symbol, as_of),
            "news": analyze_news_and_calendar(store, as_of, cfg),
            "symbol_meta": meta,
        }
        print(json.dumps(out, indent=2))
    elif args.cmd == "walkforward":
        print(json.dumps(run_walkforward_audit(args.symbol, n_folds=args.folds, cost_mult=args.cost_mult), indent=2))
    elif args.cmd == "benchmark-presets":
        print(json.dumps(benchmark_presets_on_history(args.symbol, initial_capital=args.capital, use_asymmetric_runner=not args.no_runner), indent=2))
    elif args.cmd == "import-csv":
        store = MarketStore(cfg.db_path)
        print(json.dumps(import_csv_or_zip_to_store(args.path, store, args.symbol, source_tf=args.source_tf, tz_offset_hours=args.tz_offset, overwrite_existing=args.overwrite), indent=2))
    elif args.cmd == "sync-histdata":
        store = MarketStore(cfg.db_path)
        print(json.dumps(sync_histdata_year(store, year=args.year, dest_dir=args.dest), indent=2))
    elif args.cmd == "portfolio-ab":
        from datetime import datetime, timezone

        syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        pcfg = SystemConfig.forex_desk(initial_equity_usd=float(args.capital))
        store = MarketStore(pcfg.db_path)
        s_ts = int(datetime(args.year, 1, 1, tzinfo=timezone.utc).timestamp()) if args.year > 0 else None
        e_ts = int(datetime(args.year, 12, 31, 23, 59, tzinfo=timezone.utc).timestamp()) if args.year > 0 else None
        res = PortfolioSimulator(pcfg).run(store, syms, quant_baseline_policy, start_ts=s_ts, end_ts=e_ts)
        print(json.dumps(res, indent=2))
    elif args.cmd == "catchup":
        import time as _t

        syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        pcfg = SystemConfig.forex_desk()
        since_ts = int(_t.time() - float(args.hours) * 3600.0) if float(args.hours or 0.0) > 0 else None
        rep = run_offline_catchup_and_briefing(
            cfg=pcfg,
            symbols=syms,
            since_ts=since_ts,
            sync=not args.no_sync,
            activate=not args.dry_run,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False) if args.json else rep.get("briefing_text", ""))
    elif args.cmd == "agent-cycle":
        store = MarketStore(cfg.db_path)
        mem = CausalMemoryStore(cfg.db_path)
        mtf, as_of, _ = _prepare_symbol_mtf(store, args.symbol, cfg)
        agent = GoldAITraderAgent(store, mem, llm=build_default_llm_client(), cfg=cfg, symbol=args.symbol)
        res = agent.run_decision_cycle(mtf, as_of)
        print(json.dumps(res, indent=2))
    elif args.cmd == "prepare-cycle":
        sync_status = {} if args.no_sync else sync_all(cfg)
        store = MarketStore(cfg.db_path)
        mem = CausalMemoryStore(cfg.db_path)
        broker = PaperBroker(cfg.db_path, cfg)
        closures = broker.check_closures_and_waits(store, args.symbol)
        mtf, as_of, meta = _prepare_symbol_mtf(store, args.symbol, cfg)
        agent = GoldAITraderAgent(store, mem, llm=None, cfg=cfg, symbol=args.symbol)
        ctx = agent.gather_context(mtf, as_of)
        ctx["symbol_meta"] = meta
        acct = broker.get_account_state(as_of)
        print(json.dumps({"sync": sync_status, "account": acct, "closures": closures, "context": ctx}, indent=2))
    elif args.cmd == "commit-decision":
        raw_str = open(args.decision_file).read() if args.decision_file else args.decision_json
        dec = json.loads(raw_str)
        store = MarketStore(cfg.db_path)
        mem = CausalMemoryStore(cfg.db_path)
        broker = PaperBroker(cfg.db_path, cfg)
        mtf, as_of, meta = _prepare_symbol_mtf(store, args.symbol, cfg)
        agent = GoldAITraderAgent(store, mem, llm=None, cfg=cfg, symbol=args.symbol)
        ctx = agent.gather_context(mtf, as_of)
        liq = ctx["structure"]["liquidity_and_session"]
        sq = meta.get("spot_quote") or {}
        price = float(sq.get("mid") or liq["current_price"])
        atr_15 = float(ctx["structure"]["sweep_mss"].get("atr_15m") or 10.0)
        reg_sig = make_regime_signature(ctx["macro"], ctx["structure"])
        prop = TradeProposal(
            action=str(dec.get("action", "WAIT")).upper(),
            entry_price=float(dec.get("entry_price") or price),
            stop_loss=float(dec.get("stop_loss") or price),
            take_profit=float(dec.get("take_profit") or price),
            confidence=float(dec.get("confidence", 0.0)),
            thesis_summary=str(dec.get("thesis_summary", "")),
            invalidation_condition=str(dec.get("invalidation_condition", "")),
            regime_signature=reg_sig,
            rules_applied=list(dec.get("rules_applied", [])),
            reasoning_source="antigravity_workflow",
        )
        acct = broker.get_account_state(as_of)
        spread_usd = float(sq.get("spread") or (cfg.costs.base_half_spread_usd * 2.0))
        verdict = RiskEnforcer(cfg).validate(
            proposal=prop,
            equity_usd=float(acct["current_equity_usd"]),
            peak_equity_usd=float(acct["peak_equity_usd"]),
            daily_pnl_usd=float(acct["daily_pnl_usd"]),
            atr_15m=atr_15,
            current_spread_usd=spread_usd,
            calendar_status=ctx["news_calendar"]["calendar_status"],
            open_positions=int(acct["open_positions"]),
            symbol=args.symbol,
        )
        ep_id = hashlib.sha256(f"{args.symbol}:{as_of}:{prop.action}:{prop.entry_price}".encode()).hexdigest()[:20]
        mem.record_episode(ep_id, as_of, args.symbol, ctx, prop, verdict)
        opened = None
        if verdict.approved and prop.action in ("LONG", "SHORT"):
            opened = broker.open_position(
                episode_id=ep_id,
                symbol=args.symbol,
                direction=prop.action,
                entry_ts=as_of,
                mid_price=price,
                stop_loss=prop.stop_loss,
                take_profit=prop.take_profit,
                size_oz=verdict.size_oz,
                atr_at_entry=atr_15,
                spread_usd=spread_usd,
            )
        print(json.dumps({"episode_id": ep_id, "proposal": prop.to_dict(), "risk_verdict": verdict.to_dict(), "opened_position": opened}, indent=2))
    elif args.cmd == "check-closures":
        store = MarketStore(cfg.db_path)
        broker = PaperBroker(cfg.db_path, cfg)
        print(json.dumps(broker.check_closures_and_waits(store, args.symbol), indent=2))
    elif args.cmd == "save-postmortem":
        raw_str = open(args.audit_file).read() if args.audit_file else args.audit_json
        aud = json.loads(raw_str)
        mem = CausalMemoryStore(cfg.db_path)
        ep_id = str(aud["episode_id"])
        pm = CausalPostMortem(
            episode_id=ep_id,
            outcome_class=str(aud["outcome_class"]),
            thesis_validated=bool(aud["thesis_validated"]),
            timing_diagnosis=str(aud["timing_diagnosis"]),
            macro_drift_notes=str(aud["macro_drift_notes"]),
            proposed_lesson=str(aud["proposed_lesson"]),
            proposed_rule_candidate=aud.get("proposed_rule_candidate"),
        )
        if aud.get("kind") == "WAIT":
            mem.finalize_wait_counterfactual(ep_id, float(aud.get("up_atr_4h", 0.0)), float(aud.get("down_atr_4h", 0.0)), pm)
        else:
            mem.finalize_trade_episode(
                ep_id,
                float(aud.get("net_pnl_usd", 0.0)),
                float(aud.get("r_multiple", 0.0)),
                float(aud.get("mae_atr", 0.0)),
                float(aud.get("mfe_atr", 0.0)),
                pm,
            )
        promo = None
        if pm.proposed_rule_candidate and isinstance(aud.get("action_filter"), dict):
            rid = hashlib.sha256(pm.proposed_rule_candidate.encode()).hexdigest()[:12]
            mem.add_candidate_rule(rid, int(aud.get("ts_utc", 0)), str(aud.get("regime_scope", "ALL")), pm.proposed_rule_candidate, pm.proposed_lesson, aud["action_filter"])
            promo = mem.evaluate_and_promote_rule(rid, min_affected_trades=30)
        print(json.dumps({"saved": ep_id, "rule_gate": promo}, indent=2))
    elif args.cmd == "context-at":
        store = MarketStore(cfg.db_path)
        mem = CausalMemoryStore(cfg.db_path)
        b15 = store.load_bars(args.symbol, "15m")
        mtf = CausalMTFBuilder(args.symbol, b15, store.load_bars(args.symbol, "5m"), store.load_bars(args.symbol, "1h"), store.load_bars(args.symbol, "1d"))
        agent = GoldAITraderAgent(store, mem, llm=None, cfg=cfg, symbol=args.symbol)
        ctx = agent.gather_context(mtf, int(args.as_of_ts))
        print(json.dumps(ctx, indent=2))
    elif args.cmd == "readiness":
        mem = CausalMemoryStore(cfg.db_path)
        print(json.dumps({"forward_readiness": mem.get_forward_readiness(min_trades=args.min_trades), "active_rules": mem.get_active_rules()}, indent=2))
    elif args.cmd == "check-exchange":
        adapter = BinanceExecutionAdapter(cfg, mode=args.mode)
        print(json.dumps(adapter.status_report(args.symbol), indent=2))
    elif args.cmd == "parity":
        mem = CausalMemoryStore(cfg.db_path)
        with mem.connect() as conn:
            fwd_eps = conn.execute(
                "SELECT action, outcome_status, proposal_json, post_mortem_json FROM episodes WHERE reasoning_source != 'historical_walkforward'"
            ).fetchall()
            pos_rows = conn.execute(
                "SELECT p.entry_fill, p.atr_at_entry, e.proposal_json FROM paper_positions p JOIN episodes e ON p.episode_id = e.episode_id WHERE p.status IN ('OPEN', 'CLOSED')"
            ).fetchall()
        drifts: list[float] = []
        for pr in pos_rows:
            prop = json.loads(pr["proposal_json"])
            atr = float(pr["atr_at_entry"] or 1.0)
            if atr > 0:
                drifts.append(abs(float(pr["entry_fill"]) - float(prop.get("entry_price") or pr["entry_fill"])) / atr)
        blocked_pb = sum(1 for e in fwd_eps if "Blocked by vetted playbook rule" in str(json.loads(e["proposal_json"]).get("thesis_summary", "")))
        waits_saved = sum(1 for e in fwd_eps if e["outcome_status"] == "WAIT_AUDITED" and json.loads(e["post_mortem_json"] or "{}").get("outcome_class") == "WAIT_SAVED_LOSS")
        waits_missed = sum(1 for e in fwd_eps if e["outcome_status"] == "WAIT_AUDITED" and json.loads(e["post_mortem_json"] or "{}").get("outcome_class") == "WAIT_MISSED_MOVE")
        print(json.dumps({
            "forward_readiness": mem.get_forward_readiness(),
            "avg_entry_drift_atr": round(sum(drifts) / len(drifts), 4) if drifts else 0.0,
            "playbook_blocked_count": blocked_pb,
            "wait_saved_loss": waits_saved,
            "wait_missed_move": waits_missed,
        }, indent=2))


if __name__ == "__main__":
    main()
