"""Integration test for responsive real-time Termux terminal panel against real market store."""

import asyncio
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rich.console import Console

from gold_ai_trader.config import SystemConfig
from gold_ai_trader.utils.termux_notifier import TermuxNotifier
from gold_ai_trader.termux_panel import (
    LiveMarketState,
    PairState,
    _apply_snapshot_to_state,
    _append_funnel_event,
    _brain_watchdog_loop,
    _build_autonomous_decision,
    _compute_live_pair_edge,
    _detect_pair_trigger_reason,
    _dispatch_ctrl_hotkey,
    _load_db_snapshot_sync,
    _load_recent_funnel_events,
    _parse_agy_brain_output,
    _render_ai_panel,
    _render_macro_panel,
    _render_pairs_matrix_panel,
    _run_antigravity_brain_cycle,
    build_responsive_layout,
    render_termux_panel,
)


class TestTermuxPanel(unittest.TestCase):
    def test_render_termux_panel_real_data_and_mobile_widths(self) -> None:
        cfg = SystemConfig()
        for w in (46, 54, 80, 110):
            out = render_termux_panel(symbol="PAXGUSDT", cfg=cfg, with_live_quote=False, use_color=False, width=w)
            self.assertIn("PAXGUSDT", out)
            self.assertIn("STRUCTURE MTF", out)
            self.assertIn("MACRO", out)
            self.assertIn("DÉCISIONS IA", out)
            max_line = max(len(line) for line in out.splitlines())
            self.assertLessEqual(max_line, w, f"Line overflow at width={w}: {max_line} > {w}")

        out_gc = render_termux_panel(symbol="GC_F", cfg=cfg, with_live_quote=False, use_color=False, width=48)
        self.assertIn("GC_F", out_gc)

        out_xau = render_termux_panel(symbol="XAUUSD", cfg=cfg, with_live_quote=False, use_color=False, width=48)
        self.assertIn("XAUUSD", out_xau)
        self.assertIn("SPOT", out_xau)
        max_line_xau = max(len(line) for line in out_xau.splitlines())
        self.assertLessEqual(max_line_xau, 48)

    def test_responsive_layout_all_modes(self) -> None:
        cfg = SystemConfig()
        state = LiveMarketState(symbol="PAXGUSDT", chart_tf="15m")
        _apply_snapshot_to_state(state, _load_db_snapshot_sync("PAXGUSDT", cfg))
        state.bids = [(3649.0, 2.5), (3648.5, 4.1)]
        state.asks = [(3649.2, 1.8), (3649.7, 3.2)]
        state.best_bid = 3649.0
        state.best_ask = 3649.2
        state.spread = 0.2
        state.trades.appendleft((1795958100000, 3649.1, 0.5, False))

        for cols, rows in ((46, 14), (46, 24), (54, 16), (54, 28), (80, 24), (97, 30), (128, 34)):
            for mode in ("auto", "live", "book", "mtf", "ai"):
                state.view_mode = mode
                buf = io.StringIO()
                con = Console(file=buf, width=cols, height=rows, no_color=True, force_terminal=False)
                con.print(build_responsive_layout(state, cols, rows))
                rendered = buf.getvalue()
                self.assertTrue(len(rendered.strip()) > 0)
                eq_now = float(state.acct.get("current_equity_usd") or 10.0)
                self.assertIn(f"${eq_now:.2f}", rendered, f"Capital ${eq_now:.2f} missing at {cols}x{rows} ({mode})")
                max_line = max(len(line) for line in rendered.splitlines())
                self.assertLessEqual(max_line, cols, f"Overflow in {mode} at {cols}x{rows}: {max_line}")

    def test_brain_watchdog_triggers_on_sweep_mss_once(self) -> None:
        async def _run() -> list[str]:
            reasons: list[str] = []
            cfg = SystemConfig()
            state = LiveMarketState(symbol="PAXGUSDT", chart_tf="15m")
            state.brain_auto = True
            state.last_price = 3650.0
            state.brain_last_price = 3650.0
            state.as_of_ts = 1795960000
            state.struct = {
                "liquidity_and_session": {"asia_high": 3660.0, "asia_low": 3640.0},
                "sweep_mss": {"signal": "BULLISH_SWEEP_MSS"},
            }
            state.episodes = []
            stop_evt = asyncio.Event()

            async def fake_brain(st: LiveMarketState, _cfg: SystemConfig, reason: str = "", **_kw: object) -> None:
                reasons.append(reason)
                stop_evt.set()

            with patch("gold_ai_trader.termux_panel._run_antigravity_brain_cycle", side_effect=fake_brain):
                task = asyncio.create_task(_brain_watchdog_loop(state, cfg, stop_evt))
                await asyncio.wait_for(task, timeout=3.0)
            return reasons

        triggered = asyncio.run(_run())
        self.assertEqual(triggered, ["Sweep+MSS BULLISH_SWEEP_MSS"])

    def test_parse_agy_brain_output_handles_fences_and_extra_data(self) -> None:
        raw = (
            'ERROR: logging before google.Init: timezone\n'
            '{"conversation_id":"abc-123","status":"SUCCESS","response":"```json\\n'
            '{\\"action\\": \\"WAIT\\", \\"entry_price\\": 3655.0, \\"stop_loss\\": 3640.0, '
            '\\"take_profit\\": 3680.0, \\"confidence\\": 0.75, \\"thesis_summary\\": \\"Attente\\", '
            '\\"invalidation_condition\\": \\"Break 3660\\", \\"rules_applied\\": []}\\n```\\n'
            'Note supplementaire hors JSON"}\n'
            '{"extra_trailing": true}'
        )
        conv_id, dec = _parse_agy_brain_output(raw)
        self.assertEqual(conv_id, "abc-123")
        self.assertEqual(dec["action"], "WAIT")
        self.assertEqual(dec["confidence"], 0.75)

    def test_termux_notifier_logs_locally_without_status_bar_spam(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_file = Path(td) / "alerts.jsonl"
            n = TermuxNotifier(log_file)
            ev = n.send("TEST", "Trade fermé +2.0R", level="INFO", beep=False)
            self.assertEqual(ev["level"], "INFO")
            self.assertTrue(log_file.is_file())
            self.assertIn("Trade fermé +2.0R", log_file.read_text(encoding="utf-8"))

    def test_ctrl_only_hotkeys_ignore_plain_typing(self) -> None:
        st = LiveMarketState(symbol="EURUSD", chart_tf="15m")
        for bare in ("q", "Q", "a", "b", "c", "s", "t", "1", "2", "0", " "):
            self.assertIsNone(_dispatch_ctrl_hotkey(bare, st), f"Bare key {bare!r} must be ignored")
        self.assertEqual(st.symbol, "EURUSD")
        self.assertEqual(st.view_mode, "auto")
        self.assertTrue(st.brain_auto)

        self.assertEqual(_dispatch_ctrl_hotkey("\x10", st), "PAIR")      # Ctrl+P
        self.assertEqual(st.symbol, "USDCAD")
        self.assertEqual(_dispatch_ctrl_hotkey("\x10", st), "PAIR")      # Ctrl+P -> USDJPY
        self.assertEqual(st.symbol, "USDJPY")
        self.assertEqual(_dispatch_ctrl_hotkey("\x10", st), "PAIR")      # Ctrl+P -> EURGBP
        self.assertEqual(st.symbol, "EURGBP")
        self.assertEqual(_dispatch_ctrl_hotkey("\x10", st), "PAIR")      # Ctrl+P -> EURJPY
        self.assertEqual(st.symbol, "EURJPY")
        self.assertEqual(_dispatch_ctrl_hotkey("\x10", st), "PAIR")      # Ctrl+P -> GBPUSD
        self.assertEqual(st.symbol, "GBPUSD")
        self.assertEqual(_dispatch_ctrl_hotkey("\x16", st), "VIEW")      # Ctrl+V
        self.assertEqual(st.view_mode, "live")
        self.assertEqual(_dispatch_ctrl_hotkey("\x0f", st), "AUTO")      # Ctrl+O
        self.assertFalse(st.brain_auto)
        self.assertEqual(_dispatch_ctrl_hotkey("\x14", st), "TF")        # Ctrl+T
        self.assertEqual(st.chart_tf, "1h")
        self.assertEqual(_dispatch_ctrl_hotkey("\x01", st), "ANALYZE")   # Ctrl+A
        self.assertEqual(_dispatch_ctrl_hotkey("\x13", st), "SYNC")      # Ctrl+S
        self.assertEqual(_dispatch_ctrl_hotkey("\x11", st), "QUIT")      # Ctrl+Q

    def test_simultaneous_multi_pair_no_chart_display(self) -> None:
        cfg = SystemConfig.forex_desk()
        for w in (46, 80, 110):
            out = render_termux_panel(symbol="EURUSD", cfg=cfg, with_live_quote=False, use_color=False, width=w)
            for sym in ("EURUSD", "USDCAD", "USDJPY", "EURGBP", "EURJPY", "GBPUSD"):
                self.assertIn(sym, out, f"Missing simultaneous pair {sym} at width={w}")
            self.assertNotIn("GRAPHE LIVE", out)
            self.assertNotIn("Vol │", out)
            max_line = max(len(line) for line in out.splitlines())
            self.assertLessEqual(max_line, w, f"Multi-pair overflow at width={w}: {max_line} > {w}")

    def test_macro_panel_renders_pair_matched_news_without_overflow(self) -> None:
        st = LiveMarketState(symbol="USDCAD", chart_tf="15m")
        st.macro = {
            "regime": "TRENDING",
            "corr_xau_dxy_48h": -0.45,
            "intrinsic_gold": "NEUTRAL",
            "changes_24h_pct": {"eurusd": 0.12, "usdjpy": -0.25, "xau_usd": 0.30, "dxy": -0.10, "us10y": -0.05},
            "macro_divergence": "NONE",
            "us10y_real_yield_pct": 1.95,
            "us10y_real_yield_5d_delta": -0.04,
            "vix_latest": 16.5,
            "gold_silver_ratio": 84.2,
        }
        st.news_cal = {
            "symbol": "USDCAD",
            "symbol_countries": ["USD", "CAD", "All"],
            "calendar_status": "POST_NEWS_REACTION_WINDOW",
            "nearest_event": {"country": "CAD", "title": "BoC Overnight Rate Statement", "forecast": "3.00%", "previous": "3.00%", "hours_until": 0.2},
            "upcoming_high_impact": [],
            "recent_surprises": [{"country": "CAD", "title": "BoC Rate"}],
            "pair_matched_headlines": [{"title": "USD/CAD drops sharply as Bank of Canada holds hawkish tone on inflation", "source": "fxstreet_news"}],
        }
        for w in (46, 80, 110):
            buf = io.StringIO()
            Console(file=buf, width=w, no_color=True).print(_render_macro_panel(st, w))
            out = buf.getvalue()
            self.assertIn("News USDCAD:", out)
            max_line = max(len(line) for line in out.splitlines())
            self.assertLessEqual(max_line, w, f"Macro panel overflow at width={w}: {max_line} > {w}")

    def test_decision_funnel_logger_and_render_without_overflow(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = SystemConfig.forex_desk(110.0)
            cfg = SystemConfig(db_path=Path(td) / "funnel_test.db", profit_lock=cfg.profit_lock, risk=cfg.risk, trailing=cfg.trailing, loss_breathing=cfg.loss_breathing, strategy=cfg.strategy)
            st = LiveMarketState(symbol="EURJPY", chart_tf="15m")
            _append_funnel_event(cfg, st, "EURJPY", "RANK", "SELECTED", "Sweep+MSS", "#1/2 score=99.4")
            _append_funnel_event(cfg, st, "EURUSD", "GATE", "FILTERED", "SPREAD_HIGH", "0.00095")
            loaded = _load_recent_funnel_events(cfg, limit=10)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0]["symbol"], "EURUSD")
            self.assertEqual(loaded[1]["reason"], "Sweep+MSS")

            for w in (46, 80, 110):
                buf = io.StringIO()
                Console(file=buf, width=w, no_color=True).print(_render_ai_panel(st, w))
                out = buf.getvalue()
                self.assertIn("EURJPY", out)
                max_line = max(len(line) for line in out.splitlines())
                self.assertLessEqual(max_line, w, f"AI funnel panel overflow at width={w}: {max_line} > {w}")

    def test_edge_rank_score_and_3tp_roadmap_display_without_overflow(self) -> None:
        st_strong = {
            "timeframes": {
                "1d": {"bias": "BULLISH"},
                "4h": {"bias": "BULLISH"},
                "1h": {"bias": "BULLISH"},
                "15m": {"bias": "BULLISH"},
            },
            "sweep_mss": {"signal": "BULLISH_SWEEP_MSS"},
            "market_regime": {"regime": "TRENDING"},
        }
        st_weak = {
            "timeframes": {
                "1d": {"bias": "NEUTRAL"},
                "4h": {"bias": "NEUTRAL"},
                "1h": {"bias": "NEUTRAL"},
                "15m": {"bias": "NEUTRAL"},
            },
            "sweep_mss": {"signal": "NONE"},
            "market_regime": {"regime": "RANGING"},
        }
        e_hi = _compute_live_pair_edge("EURUSD", st_strong, 0.00010, 0.85)
        e_lo = _compute_live_pair_edge("EURUSD", st_weak, 0.00025, 0.0)
        self.assertGreaterEqual(e_hi, 85)
        self.assertLessEqual(e_lo, 25)

        st = LiveMarketState(symbol="EURUSD", chart_tf="15m")
        st.pairs["EURUSD"] = PairState(symbol="EURUSD", struct=st_strong, spread=0.00010, ws_connected=True, last_price=1.0850, brain_last_confidence=0.85)
        st.pairs["USDCAD"] = PairState(symbol="USDCAD", struct=st_weak, spread=0.00020, ws_connected=True, last_price=1.4250)
        st.open_pos = [
            {
                "symbol": "EURUSD",
                "direction": "LONG",
                "entry_fill": 1.0800,
                "stop_loss": 1.08025,
                "initial_stop_loss": 1.0775,
                "take_profit": 1.1000,
                "size_oz": 670.0,
                "partial_done": 1,
                "partial_pnl_usd": 1.25,
            }
        ]
        for w in (46, 80, 106):
            buf_m = io.StringIO()
            Console(file=buf_m, width=w, no_color=True).print(_render_pairs_matrix_panel(st, w))
            out_m = buf_m.getvalue()
            if w >= 84:
                self.assertIn(f"E{e_hi}", out_m)
            self.assertLessEqual(max(len(l) for l in out_m.splitlines()), w)

            buf_a = io.StringIO()
            Console(file=buf_a, width=w, no_color=True).print(_render_ai_panel(st, w))
            out_a = buf_a.getvalue()
            # TP1=1.08375 (+1.5R with check), TP2=1.0875 (+3R), TP3=1.1000
            self.assertIn("TP1", out_a)
            self.assertIn("1.08375✓", out_a)
            self.assertIn("TP2", out_a)
            self.assertIn("1.08750", out_a)
            self.assertIn("TP3", out_a)
            self.assertLessEqual(max(len(l) for l in out_a.splitlines()), w)

    def test_asia_break_triggers_once_per_level(self) -> None:
        last_sweep: dict[str, tuple[int, str]] = {}
        init_syms: set[str] = {"EURUSD"}
        asia_breaks: dict[tuple[str, str], float] = {}
        struct = {"liquidity_and_session": {"asia_high": 1.0850, "asia_low": 1.0800}, "sweep_mss": {"signal": "NONE"}}

        r1 = _detect_pair_trigger_reason(
            "EURUSD", 1.0852, 0.0, 1.0848, "", struct, 1796000000, [], last_sweep, init_syms, asia_breaks
        )
        self.assertEqual(r1, "Break AsiaHigh")
        asia_breaks[("EURUSD", "HIGH")] = round(1.0850, 6)

        # Even if brain_last_price drops below asia_high later, same session level must not re-trigger
        r2 = _detect_pair_trigger_reason(
            "EURUSD", 1.0853, 0.0, 1.0845, "", struct, 1796000900, [], last_sweep, init_syms, asia_breaks
        )
        self.assertEqual(r2, "")

        # New session with a new asia_high level can trigger again
        struct_new = {"liquidity_and_session": {"asia_high": 1.0870, "asia_low": 1.0810}, "sweep_mss": {"signal": "NONE"}}
        r3 = _detect_pair_trigger_reason(
            "EURUSD", 1.0872, 0.0, 1.0865, "", struct_new, 1796086400, [], last_sweep, init_syms, asia_breaks
        )
        self.assertEqual(r3, "Break AsiaHigh")

    def test_reject_fast_skips_agy_on_rss_only_news_but_runs_on_surprise(self) -> None:
        async def _run(surprises: list[dict[str, str]]) -> tuple[int, str]:
            cfg = SystemConfig.forex_desk()
            state = LiveMarketState(symbol="EURUSD", chart_tf="15m", use_agy=True)
            state.last_price = 1.0852
            state.last_full_sync_ts = 10**12  # skip network sync in unit test
            agy_calls = 0

            def fake_prep(sym: str, _cfg: SystemConfig, _tel: dict, dec: dict | None = None, _not: object = None, _skip: bool = False) -> dict:
                if dec is None:
                    return {
                        "route_mode": "REJECT_FAST",
                        "quant_signal": {
                            "action": "WAIT",
                            "entry_price": 1.0852,
                            "stop_loss": 1.0852,
                            "take_profit": 1.0852,
                            "confidence": 0.0,
                            "thesis_summary": "No 3Y portfolio signal",
                            "invalidation_condition": "None",
                            "rules_applied": [],
                        },
                        "context": {
                            "news_calendar": {
                                "calendar_status": "CLEAR",
                                "symbol_countries": ["USD", "EUR", "All"],
                                "recent_surprises": surprises,
                                "pair_matched_headlines": [{"title": "EUR/USD steady ahead of week"}],
                            }
                        },
                    }
                return {"proposal": {**dec, "entry_price": 1.0852}, "risk_verdict": {"approved": False, "rejection_reasons": ["WAIT"]}}

            async def fake_exec(*_a: object, **_kw: object) -> object:
                nonlocal agy_calls
                agy_calls += 1
                raise RuntimeError("agy called")

            with (
                patch("gold_ai_trader.termux_panel._prepare_and_commit_brain_sync", side_effect=fake_prep),
                patch("gold_ai_trader.termux_panel._load_multi_db_snapshot_sync", return_value={"symbol": "EURUSD", "pairs": {}}),
                patch("gold_ai_trader.termux_panel._apply_snapshot_to_state"),
                patch("gold_ai_trader.termux_panel.asyncio.create_subprocess_exec", side_effect=fake_exec),
                patch("gold_ai_trader.termux_panel._append_funnel_event"),
            ):
                await _run_antigravity_brain_cycle(state, cfg, "Break AsiaHigh", target_symbol="EURUSD")
            return agy_calls, state.pairs["EURUSD"].brain_status

        calls_rss_only, status_rss = asyncio.run(_run([]))
        self.assertEqual(calls_rss_only, 0)
        self.assertEqual(status_rss, "WAIT 0%")

        calls_surprise, _ = asyncio.run(_run([{"country": "USD", "title": "NFP"}]))
        self.assertEqual(calls_surprise, 1)

    def test_autonomous_mode_never_invokes_agy_subprocess(self) -> None:
        async def _run() -> tuple[int, str, str]:
            cfg = SystemConfig.forex_desk()
            state = LiveMarketState(symbol="EURUSD", chart_tf="15m")  # use_agy=False by default
            state.last_price = 1.0850
            state.last_full_sync_ts = 10**12
            agy_calls = 0
            seen_sources: list[str] = []

            def fake_prep(sym: str, _cfg: SystemConfig, _tel: dict, dec: dict | None = None, _not: object = None, _skip: bool = False) -> dict:
                if dec is None:
                    return {
                        "route_mode": "RUN_LLM_COUNCIL",
                        "quant_signal": {
                            "action": "SHORT",
                            "entry_price": 1.0850,
                            "stop_loss": 1.0875,
                            "take_profit": 1.0650,
                            "confidence": 0.78,
                            "thesis_summary": "Setup SWEEP_MSS 1H",
                            "invalidation_condition": "Clôture > 1.0875",
                            "rules_applied": ["SWEEP_MSS", "TF_1H"],
                        },
                        "context": {
                            "structure": {
                                "market_regime": {"regime": "TRENDING"},
                                "timeframes": {"1d": {"bias": "BEARISH"}, "4h": {"bias": "BEARISH"}, "1h": {"bias": "BEARISH"}},
                            },
                            "macro": {"changes_24h_pct": {"dxy": 0.25, "us10y": 1.5}},
                            "news_calendar": {
                                "calendar_status": "CLEAR",
                                "recent_surprises": [{"country": "USD", "title": "ISM"}],
                                "pair_matched_headlines": [],
                            },
                        },
                    }
                seen_sources.append(str(dec.get("reasoning_source")))
                return {"proposal": {**dec, "entry_price": 1.0850}, "risk_verdict": {"approved": True, "size_oz": 500.0}}

            async def fake_exec(*_a: object, **_kw: object) -> object:
                nonlocal agy_calls
                agy_calls += 1
                raise RuntimeError("agy should not be called")

            with (
                patch("gold_ai_trader.termux_panel._prepare_and_commit_brain_sync", side_effect=fake_prep),
                patch("gold_ai_trader.termux_panel._load_multi_db_snapshot_sync", return_value={"symbol": "EURUSD", "pairs": {}}),
                patch("gold_ai_trader.termux_panel._apply_snapshot_to_state"),
                patch("gold_ai_trader.termux_panel.asyncio.create_subprocess_exec", side_effect=fake_exec),
                patch("gold_ai_trader.termux_panel._append_funnel_event"),
            ):
                await _run_antigravity_brain_cycle(state, cfg, "Manuel (^A)", target_symbol="EURUSD")
            return agy_calls, seen_sources[0], state.pairs["EURUSD"].brain_status

        calls, src, status = asyncio.run(_run())
        self.assertEqual(calls, 0)
        self.assertEqual(src, "autonomous_quant_engine")
        self.assertIn("SHORT 78%", status)

        # Also verify autonomous blackout veto when calendar is in PRE_NEWS_BLACKOUT
        veto = _build_autonomous_decision(
            "EURUSD",
            {
                "quant_signal": {"action": "SHORT", "entry_price": 1.085, "stop_loss": 1.087, "take_profit": 1.065, "confidence": 0.8},
                "context": {"news_calendar": {"calendar_status": "PRE_NEWS_BLACKOUT"}, "structure": {}, "macro": {}},
                "live_telemetry": {"live_price": 1.085},
            },
            "Sweep+MSS",
        )
        self.assertEqual(veto["action"], "WAIT")
        self.assertIn("AUTONOMOUS_NEWS_VETO", veto["rules_applied"])


if __name__ == "__main__":
    unittest.main()
