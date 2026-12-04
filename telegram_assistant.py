"""Rich, explanatory Telegram assistant and alert enricher for gold_ai_trader."""

from __future__ import annotations

import html
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from .agent.paper_broker import PaperBroker
from .config import SystemConfig, compute_price_pnl_usd, get_instrument_spec
from .data.store import MarketStore
from .data.supabase_sync import backup_state_to_supabase, is_supabase_configured
from .termux_panel import SYMBOLS, _fmt_px

TELEGRAM_REPLY_KEYBOARD: dict[str, Any] = {
    "keyboard": [
        [{"text": "📊 Statut"}, {"text": "⚡ Positions"}],
        [{"text": "🧠 Analyse Marché"}, {"text": "📜 Historique"}],
        [{"text": "💾 Backup"}, {"text": "❓ Aide"}],
    ],
    "resize_keyboard": True,
    "is_persistent": True,
}

TELEGRAM_BOT_COMMANDS: list[dict[str, str]] = [
    {"command": "status", "description": "Bilan complet, capital, risque et activité du desk"},
    {"command": "positions", "description": "Suivi détaillé et explication des trades en cours"},
    {"command": "analyse", "description": "Vue MTF des 6 paires, macro DXY/US10Y et filtres"},
    {"command": "history", "description": "Historique et statistiques des trades clôturés"},
    {"command": "backup", "description": "Forcer une sauvegarde vers Supabase"},
    {"command": "help", "description": "Présentation du bot et commandes"},
]

_BUTTON_COMMAND_MAP: dict[str, str] = {
    "📊 statut": "/status",
    "statut": "/status",
    "status": "/status",
    "⚡ positions": "/positions",
    "positions": "/positions",
    "🧠 analyse marché": "/analyse",
    "analyse marché": "/analyse",
    "analyse": "/analyse",
    "📜 historique": "/history",
    "historique": "/history",
    "history": "/history",
    "💾 backup": "/backup",
    "backup": "/backup",
    "❓ aide": "/help",
    "aide": "/help",
    "help": "/help",
}

_OBSOLETE_BUTTONS = {
    "🧭 analyse & vision",
    "📈 régimes",
    "🔍 scanner",
    "📰 sentiment",
    "⏸️ pause",
    "▶️ reprendre",
    "🚨 close all",
}


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=False)


def normalize_telegram_command(text: str) -> str:
    """Map slash commands and tactile keyboard labels to canonical command names."""
    raw = (text or "").strip()
    if not raw:
        return ""
    lowered = raw.lower()
    if lowered in _BUTTON_COMMAND_MAP:
        return _BUTTON_COMMAND_MAP[lowered]
    if raw.startswith("/"):
        return raw.split()[0].split("@")[0].lower()
    return ""


def send_telegram_message(
    text: str,
    token: str | None = None,
    chat_id: str | None = None,
    with_keyboard: bool = True,
) -> bool:
    """Send an HTML Telegram message with automatic plain-text fallback."""
    tok = (token if token is not None else os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    cid = (chat_id if chat_id is not None else os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    if not tok or not cid:
        return False
    url = f"https://api.telegram.org/bot{tok}/sendMessage"
    payload: dict[str, Any] = {"chat_id": cid, "text": text, "parse_mode": "HTML"}
    if with_keyboard:
        payload["reply_markup"] = TELEGRAM_REPLY_KEYBOARD
    try:
        resp = requests.post(url, json=payload, timeout=10)
        if resp.status_code == 200:
            return True
        fallback = {"chat_id": cid, "text": text}
        if with_keyboard:
            fallback["reply_markup"] = TELEGRAM_REPLY_KEYBOARD
        return requests.post(url, json=fallback, timeout=10).status_code == 200
    except Exception:
        return False


def latest_bar_price(store: MarketStore, symbol: str) -> float:
    for tf in ("5m", "15m", "1h"):
        bars = store.load_bars(symbol, tf, limit=1)
        if bars:
            return float(bars[-1].close)
    return 0.0


def store_quote_usd_rate(store: MarketStore, symbol: str) -> float | None:
    clean = symbol.replace("/", "").replace("_", "").upper()
    if clean.endswith("GBP"):
        px = latest_bar_price(store, "GBPUSD")
        return px if px > 0 else None
    if clean.endswith("JPY"):
        px = latest_bar_price(store, "USDJPY")
        return (1.0 / px) if px > 0 else None
    return None


def _fmt_uptime(seconds: int) -> str:
    s = max(0, int(seconds))
    d, rem = divmod(s, 86400)
    h, rem = divmod(rem, 3600)
    m, sec = divmod(rem, 60)
    if d:
        return f"{d}j {h}h{m:02d}m"
    return f"{h}h{m:02d}m{sec:02d}s" if h else f"{m}m{sec:02d}s"


def _fmt_duration_since(ts_sec: int | None) -> str:
    if not ts_sec:
        return "--"
    diff = max(0, int(time.time()) - int(ts_sec))
    h, rem = divmod(diff, 3600)
    m, _ = divmod(rem, 60)
    if h >= 24:
        return f"{h // 24}j {h % 24}h"
    return f"{h}h{m:02d}m" if h else f"{m} min"


def _safe_json(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


def _load_period_state(cfg: SystemConfig) -> dict[str, Any]:
    p = cfg.db_path.parent / "period_state.json"
    if not p.is_file():
        return {}
    return _safe_json(p.read_text(encoding="utf-8", errors="replace"))


def _load_recent_funnel(cfg: SystemConfig, limit: int = 18) -> list[dict[str, Any]]:
    p = cfg.db_path.parent / "funnel.jsonl"
    if not p.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]:
        obj = _safe_json(ln)
        if obj:
            out.append(obj)
    return out


def _position_live_metrics(store: MarketStore, pos: dict[str, Any]) -> dict[str, Any]:
    sym = str(pos["symbol"])
    direction = str(pos["direction"]).upper()
    entry = float(pos["entry_fill"])
    sl = float(pos["stop_loss"])
    tp = float(pos["take_profit"])
    init_sl = float(pos.get("initial_stop_loss") or sl)
    size = float(pos["size_oz"])
    spec = get_instrument_spec(sym)
    px = latest_bar_price(store, sym)
    q_rate = store_quote_usd_rate(store, sym)

    unreal = (
        compute_price_pnl_usd(sym, direction, entry, px, size, quote_usd_rate=q_rate)
        if px > 0
        else 0.0
    )
    risk_dist = abs(entry - init_sl) if abs(entry - init_sl) > 0 else abs(entry - sl)
    if px > 0 and risk_dist > 0:
        move = (px - entry) if direction == "LONG" else (entry - px)
        r_now = move / risk_dist
    else:
        r_now = 0.0

    pip = spec.pip_size if spec.pip_size > 0 else 0.0001
    sl_pips = ((px - sl) if direction == "LONG" else (sl - px)) / pip if px > 0 else abs(entry - sl) / pip
    tp_pips = ((tp - px) if direction == "LONG" else (px - tp)) / pip if px > 0 else abs(tp - entry) / pip

    if px <= 0:
        mood = "En attente de cotation récente en base."
    elif r_now >= 1.5:
        mood = "Excellente progression en tendance, bien au-delà de +1.5R."
    elif r_now >= 0.35:
        mood = "Le trade respire dans le bon sens et s'éloigne de l'entrée."
    elif r_now > -0.35:
        mood = "Évolution calme autour du prix d'entrée, rien d'alarmant."
    elif r_now > -0.75:
        mood = "Léger repli contre la position, mais le stop reste protégé."
    else:
        mood = "Sous pression proche du stop-loss — le risque reste strictement borné."

    return {
        "px": px,
        "unreal_usd": unreal,
        "r_now": r_now,
        "sl_pips": sl_pips,
        "tp_pips": tp_pips,
        "mood": mood,
    }


def _load_desk_context(cfg: SystemConfig, runtime_meta: dict[str, Any]) -> dict[str, Any]:
    broker = PaperBroker(cfg.db_path, cfg)
    store = MarketStore(cfg.db_path)
    acct = broker.get_account_state(int(time.time()))
    pstate = _load_period_state(cfg)
    funnel = _load_recent_funnel(cfg)

    with broker.connect() as conn:
        open_pos = [
            dict(r)
            for r in conn.execute("SELECT * FROM paper_positions WHERE status='OPEN' ORDER BY entry_ts DESC").fetchall()
        ]
        pend_pos = [
            dict(r)
            for r in conn.execute("SELECT * FROM paper_positions WHERE status='PENDING' ORDER BY entry_ts DESC").fetchall()
        ]
        closed_pos = [
            dict(r)
            for r in conn.execute("SELECT * FROM paper_positions WHERE status='CLOSED' ORDER BY exit_ts DESC LIMIT 20").fetchall()
        ]
        latest_eps = [
            dict(r)
            for r in conn.execute("SELECT * FROM episodes ORDER BY ts_utc DESC LIMIT 30").fetchall()
        ]

        ep_by_id: dict[str, dict[str, Any]] = {}
        needed_ids = {str(p["episode_id"]) for p in (open_pos + pend_pos + closed_pos[:6]) if p.get("episode_id")}
        for eid in needed_ids:
            row = conn.execute("SELECT * FROM episodes WHERE episode_id = ?", (eid,)).fetchone()
            if row:
                ep_by_id[eid] = dict(row)

    latest_by_sym: dict[str, dict[str, Any]] = {}
    for ep in latest_eps:
        sym = str(ep.get("symbol") or "")
        if sym and sym not in latest_by_sym:
            latest_by_sym[sym] = ep

    latest_funnel_by_sym: dict[str, dict[str, Any]] = {}
    for fn in reversed(funnel):
        sym = str(fn.get("symbol") or "")
        if sym and sym not in latest_funnel_by_sym:
            latest_funnel_by_sym[sym] = fn

    total_unreal = 0.0
    open_enriched: list[dict[str, Any]] = []
    for p in open_pos:
        m = _position_live_metrics(store, p)
        total_unreal += m["unreal_usd"]
        ep = ep_by_id.get(str(p.get("episode_id") or ""), {})
        open_enriched.append({"pos": p, "metrics": m, "episode": ep})

    macro_summary: dict[str, Any] = {}
    session_name = "--"
    for ep in latest_eps:
        if not session_name or session_name == "--":
            session_name = str(ep.get("session") or "--")
        ctx = _safe_json(ep.get("context_json"))
        if isinstance(ctx.get("macro"), dict) and ctx["macro"]:
            macro_summary = ctx["macro"]
            break

    return {
        "acct": acct,
        "pstate": pstate,
        "open_enriched": open_enriched,
        "pend_pos": pend_pos,
        "closed_pos": closed_pos,
        "ep_by_id": ep_by_id,
        "latest_by_sym": latest_by_sym,
        "latest_funnel_by_sym": latest_funnel_by_sym,
        "total_unreal": total_unreal,
        "macro": macro_summary,
        "session": session_name,
        "store": store,
        "runtime_meta": runtime_meta,
    }


def _format_macro_line(macro: dict[str, Any]) -> str:
    if not macro:
        return "Données macro en attente de prochain cycle."
    chg = macro.get("changes_24h_pct") or {}
    parts = []
    if chg.get("dxy") is not None:
        parts.append(f"DXY {float(chg['dxy']):+.2f}%")
    if chg.get("us10y") is not None:
        parts.append(f"US10Y {float(chg['us10y']):+.2f}%")
    if macro.get("us10y_real_yield_pct") is not None:
        parts.append(f"Taux réels {float(macro['us10y_real_yield_pct']):.2f}%")
    if macro.get("vix_latest") is not None:
        parts.append(f"VIX {float(macro['vix_latest']):.1f}")
    regime = str(macro.get("regime") or "--")
    detail = " · ".join(parts) if parts else "stable"
    return f"Régime <code>{_esc(regime)}</code> ({_esc(detail)})"


def format_status_message(ctx: dict[str, Any]) -> str:
    acct = ctx["acct"]
    pstate = ctx["pstate"]
    meta = ctx["runtime_meta"]
    eq_closed = float(acct.get("current_equity_usd") or 100.0)
    unreal = float(ctx["total_unreal"])
    eq_live = eq_closed + unreal
    peak = max(float(acct.get("peak_equity_usd") or eq_live), eq_live)
    dd_pct = ((peak - eq_live) / peak * 100.0) if peak > 0 else 0.0
    day_pnl = float(acct.get("daily_pnl_usd") or 0.0) + unreal
    week_pnl = float(pstate.get("weekly_realized_pnl_usd") or 0.0) + unreal
    ratchet = float(pstate.get("ratchet_tier_usd") or acct.get("initial_equity_usd") or 100.0)
    trades_today = int(pstate.get("trades_today") or 0)
    consec_loss = int(pstate.get("consecutive_losses_today") or 0)
    uptime = _fmt_uptime(int(time.time() - float(meta.get("started_ts") or time.time())))
    phase = str(meta.get("phase") or "RUNNING")

    open_cnt = len(ctx["open_enriched"])
    pend_cnt = len(ctx["pend_pos"])
    if open_cnt > 0:
        syms = ", ".join(str(x["pos"]["symbol"]) for x in ctx["open_enriched"])
        lead = f"Le desk surveille <b>{open_cnt} position active</b> ({_esc(syms)}) et scanne les 6 paires Forex en continu."
    elif pend_cnt > 0:
        lead = f"Aucun trade rempli pour l'instant, mais <b>{pend_cnt} ordre(s) limite(s)</b> attendent leur déclenchement."
    else:
        lead = "Le moteur tourne calmement en veille active : aucun setup A+ n'est engagé pour le moment, le capital reste protégé à 100%."

    # Summarize why waiting pairs are waiting
    wait_notes: list[str] = []
    for sym in SYMBOLS:
        if any(str(x["pos"]["symbol"]) == sym for x in ctx["open_enriched"]):
            continue
        fn = ctx["latest_funnel_by_sym"].get(sym)
        if fn and fn.get("detail"):
            detail = str(fn["detail"]).split("·")[0].strip()
            wait_notes.append(f"{sym}: {detail}")
    wait_line = " · ".join(wait_notes[:3]) if wait_notes else "En attente de clôture 15m/1H."

    backup_str = str(meta.get("last_backup") or "")
    backup_disp = backup_str[:19].replace("T", " ") + "Z" if backup_str else ("actif (en attente)" if is_supabase_configured() else "désactivé")

    lines = [
        f"🤖 <b>Nexus Desk — État en direct ({_esc(phase)})</b>",
        lead,
        "",
        "💼 <b>Capital &amp; Risque</b>",
        f"• Équité live : <b>${eq_live:.2f}</b> <i>(clôturée ${eq_closed:.2f} | latent ${unreal:+.2f})</i>",
        f"• Peak : ${peak:.2f} · Drawdown : <b>{dd_pct:.2f}%</b> · Palier Ratchet : ${ratchet:.0f}",
        f"• PnL jour : <b>${day_pnl:+.2f}</b> · Semaine : <b>${week_pnl:+.2f}</b>",
        f"• Activité jour : {trades_today} trade(s) | pertes consécutives : {consec_loss}",
        "",
        "🌍 <b>Contexte Marché</b>",
        f"• Session : <code>{_esc(ctx['session'])}</code>",
        f"• Macro : {_format_macro_line(ctx['macro'])}",
        f"• Filtres récents : <i>{_esc(wait_line)}</i>",
        "",
        f"⏱ Uptime : <code>{uptime}</code> · ☁️ Supabase : <code>{_esc(backup_disp)}</code>",
    ]
    return "\n".join(lines)


def format_positions_message(ctx: dict[str, Any]) -> str:
    open_list = ctx["open_enriched"]
    pend_list = ctx["pend_pos"]
    if not open_list and not pend_list:
        reasons = []
        for sym in SYMBOLS:
            fn = ctx["latest_funnel_by_sym"].get(sym)
            if fn and fn.get("detail"):
                reasons.append(f"• <b>{sym}</b> : {_esc(fn['detail'])}")
        reason_block = "\n".join(reasons[:4]) if reasons else "• Le desk attend un alignement MTF / Killzone propre."
        return (
            "📭 <b>Aucune position ouverte ni ordre en attente</b>\n\n"
            "Le bot protège ton capital et ne force aucun trade. Voici ce que voient les derniers filtres :\n"
            f"{reason_block}\n\n"
            "💡 <i>Tape « Analyse Marché » pour voir le biais complet des 6 paires.</i>"
        )

    blocks: list[str] = [f"⚡ <b>Suivi détaillé des trades ({len(open_list)} ouvert(s), {len(pend_list)} en attente)</b>"]
    for item in open_list:
        p = item["pos"]
        m = item["metrics"]
        ep = item["episode"]
        sym = str(p["symbol"])
        prop = _safe_json(ep.get("proposal_json"))
        rv = _safe_json(ep.get("risk_verdict_json"))

        thesis = str(prop.get("thesis_summary") or "Setup validé par le moteur quantitatif.").strip()
        invalid = str(prop.get("invalidation_condition") or "Clôture au-delà du Stop-Loss.").strip()
        rules = ", ".join(str(r) for r in (prop.get("rules_applied") or []))
        conf = float(ep.get("confidence") or prop.get("confidence") or 0.0)
        risk_usd = float(rv.get("risk_usd") or 0.0)
        rr = float(rv.get("reward_to_risk") or 0.0)
        lev = float(rv.get("effective_leverage") or 0.0)
        age = _fmt_duration_since(p.get("entry_ts"))
        partial_txt = "Partiel déjà pris (BE sécurisé)" if int(p.get("partial_done") or 0) > 0 else "Gestion complète en cours"

        blocks.append("")
        blocks.append(
            f"📌 <b>{_esc(sym)} {_esc(p['direction'])}</b> · ouvert il y a <b>{age}</b> ({int(p.get('bars_held') or 0)} bougies)"
        )
        blocks.append(
            f"• Entrée : <code>{_fmt_px(sym, float(p['entry_fill']))}</code> → Actuel : <b><code>{_fmt_px(sym, m['px']) if m['px'] > 0 else '--'}</code></b>"
        )
        blocks.append(
            f"• Stop-Loss : <code>{_fmt_px(sym, float(p['stop_loss']))}</code> (à {abs(m['sl_pips']):.1f} pips) · "
            f"Take-Profit : <code>{_fmt_px(sym, float(p['take_profit']))}</code> (à {abs(m['tp_pips']):.1f} pips)"
        )
        blocks.append(
            f"• Résultat latent : <b>${m['unreal_usd']:+.2f} ({m['r_now']:+.2f}R)</b> · {partial_txt}"
        )
        if risk_usd > 0:
            blocks.append(
                f"• Risque engagé : ${risk_usd:.2f} · R:R cible : {rr:.1f}R · Levier : {lev:.1f}x · Confiance : {conf * 100:.0f}%"
            )
        blocks.append(f"• <b>Lecture :</b> <i>{_esc(m['mood'])}</i>")
        blocks.append(f"• <b>Pourquoi ce trade :</b> {_esc(thesis)}" + (f" <code>[{_esc(rules)}]</code>" if rules else ""))
        blocks.append(f"• <b>Invalidation :</b> {_esc(invalid)}")

    for p in pend_list:
        sym = str(p["symbol"])
        ep = ctx["ep_by_id"].get(str(p.get("episode_id") or ""), {})
        prop = _safe_json(ep.get("proposal_json"))
        thesis = str(prop.get("thesis_summary") or "Ordre limite en attente de retracement.").strip()
        blocks.append("")
        blocks.append(
            f"⏳ <b>[EN ATTENTE] {_esc(sym)} {_esc(p['direction'])}</b> @ <code>{_fmt_px(sym, float(p['entry_fill']))}</code>\n"
            f"• SL <code>{_fmt_px(sym, float(p['stop_loss']))}</code> | TP <code>{_fmt_px(sym, float(p['take_profit']))}</code>\n"
            f"• Raison : {_esc(thesis)}"
        )

    return "\n".join(blocks)


def format_market_analysis_message(ctx: dict[str, Any]) -> str:
    store: MarketStore = ctx["store"]
    lines = [
        "🧠 <b>Analyse Multi-Paires &amp; Macro du Desk</b>",
        f"• Session actuelle : <code>{_esc(ctx['session'])}</code>",
        f"• {_format_macro_line(ctx['macro'])}",
        "",
        "<b>Lecture paire par paire :</b>",
    ]
    for sym in SYMBOLS:
        px = latest_bar_price(store, sym)
        ep = ctx["latest_by_sym"].get(sym)
        fn = ctx["latest_funnel_by_sym"].get(sym)
        if ep:
            d1 = str(ep.get("d1_bias") or "--")
            h4 = str(ep.get("h4_bias") or "--")
            act = str(ep.get("action") or "WAIT")
            prop = _safe_json(ep.get("proposal_json"))
            reason = str((fn or {}).get("detail") or prop.get("thesis_summary") or "Surveillance").strip()
            lines.append(
                f"• <b>{sym}</b> (<code>{_fmt_px(sym, px) if px > 0 else '--'}</code>) : "
                f"1D <b>{_esc(d1)}</b> / 4H <b>{_esc(h4)}</b> → <code>{_esc(act)}</code>\n"
                f"  <i>{_esc(reason[:120])}</i>"
            )
        else:
            lines.append(
                f"• <b>{sym}</b> (<code>{_fmt_px(sym, px) if px > 0 else '--'}</code>) : pas encore d'épisode enregistré."
            )
    lines.append("")
    lines.append("💡 <i>Tu peux aussi me poser une question libre (ex. « pourquoi EURGBP ? » ou « comment va le dollar ? »).</i>")
    return "\n".join(lines)


def format_history_message(ctx: dict[str, Any]) -> str:
    rows = ctx["closed_pos"]
    if not rows:
        return (
            "📜 <b>Historique des trades</b>\n\n"
            "Aucun trade clôturé n'est encore enregistré dans la base actuelle. "
            "Dès qu'une position atteindra son TP, SL ou Time-Stop, son bilan détaillé apparaîtra ici."
        )

    total_pnl = sum(float(r.get("net_pnl_usd") or 0.0) for r in rows)
    wins = sum(1 for r in rows if float(r.get("net_pnl_usd") or 0.0) > 0)
    wr = (wins / len(rows) * 100.0) if rows else 0.0
    best_r = max(float(r.get("r_multiple") or 0.0) for r in rows)
    worst_r = min(float(r.get("r_multiple") or 0.0) for r in rows)

    lines = [
        f"📜 <b>Historique récent ({len(rows)} derniers trades)</b>",
        f"• Winrate : <b>{wr:.0f}%</b> ({wins}/{len(rows)}) · Net cumulé : <b>${total_pnl:+.2f}</b>",
        f"• Meilleur coup : <b>{best_r:+.2f}R</b> · Pire coup : <b>{worst_r:+.2f}R</b>",
        "",
    ]
    for r in rows[:6]:
        ts_str = datetime.fromtimestamp(int(r.get("exit_ts") or 0), tz=timezone.utc).strftime("%d/%m %H:%M")
        pnl = float(r.get("net_pnl_usd") or 0.0)
        rm = float(r.get("r_multiple") or 0.0)
        icon = "✅" if pnl > 0 else "❌" if pnl < 0 else "➖"
        ep = ctx["ep_by_id"].get(str(r.get("episode_id") or ""), {})
        prop = _safe_json(ep.get("proposal_json"))
        thesis = str(prop.get("thesis_summary") or "").strip()
        line = (
            f"{icon} <b>{r['symbol']} {r['direction']}</b> ({ts_str}Z) : "
            f"<b>{rm:+.2f}R (${pnl:+.2f})</b> · <code>{_esc(r.get('exit_reason') or '--')}</code>"
        )
        if thesis:
            line += f"\n   <i>{_esc(thesis[:110])}</i>"
        lines.append(line)
    return "\n".join(lines)


def _answer_free_text_with_gemini(question: str, ctx: dict[str, Any]) -> str | None:
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return None
    snapshot = {
        "equity_closed_usd": round(float(ctx["acct"].get("current_equity_usd") or 0.0), 2),
        "unrealized_usd": round(float(ctx["total_unreal"]), 2),
        "daily_pnl_usd": round(float(ctx["acct"].get("daily_pnl_usd") or 0.0) + float(ctx["total_unreal"]), 2),
        "session": ctx["session"],
        "macro": ctx["macro"],
        "open_positions": [
            {
                "symbol": x["pos"]["symbol"],
                "direction": x["pos"]["direction"],
                "entry": x["pos"]["entry_fill"],
                "current": x["metrics"]["px"],
                "sl": x["pos"]["stop_loss"],
                "tp": x["pos"]["take_profit"],
                "unreal_usd": round(x["metrics"]["unreal_usd"], 2),
                "r_now": round(x["metrics"]["r_now"], 2),
                "thesis": _safe_json(x["episode"].get("proposal_json")).get("thesis_summary"),
                "invalidation": _safe_json(x["episode"].get("proposal_json")).get("invalidation_condition"),
            }
            for x in ctx["open_enriched"]
        ],
        "pairs": {
            sym: {
                "d1": ctx["latest_by_sym"][sym].get("d1_bias"),
                "h4": ctx["latest_by_sym"][sym].get("h4_bias"),
                "action": ctx["latest_by_sym"][sym].get("action"),
                "filter": (ctx["latest_funnel_by_sym"].get(sym) or {}).get("detail"),
            }
            for sym in SYMBOLS
            if sym in ctx["latest_by_sym"]
        },
        "recent_closed": [
            {
                "symbol": r["symbol"],
                "direction": r["direction"],
                "pnl_usd": r.get("net_pnl_usd"),
                "r": r.get("r_multiple"),
                "reason": r.get("exit_reason"),
            }
            for r in ctx["closed_pos"][:5]
        ],
    }
    sys_prompt = (
        "Tu es Nexus, l'assistant trading personnel de Jean. Réponds en français naturel, clair, vivant et rigoureux "
        "(avec des puces concises si utile, sans balises HTML complexes). Base-toi STRICTEMENT sur le JSON réel fourni, "
        "n'invente aucun chiffre ni aucune nouvelle."
    )
    user_prompt = f"Question de Jean : {question}\n\nÉtat réel du bot :\n{json.dumps(snapshot, ensure_ascii=False)}"
    try:
        resp = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json={
                "systemInstruction": {"parts": [{"text": sys_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.35, "maxOutputTokens": 600},
            },
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        return _esc(txt) if txt else None
    except Exception:
        return None


def _answer_free_text_local(question: str, ctx: dict[str, Any]) -> str:
    q = (question or "").strip().lower()
    if q in _OBSOLETE_BUTTONS:
        return (
            "🔄 <b>Clavier mis à jour pour Gold AI Trader !</b>\n"
            "Les anciens boutons n'étaient plus reliés à ce moteur.\n\n"
            + format_status_message(ctx)
        )

    for sym in SYMBOLS:
        if sym.lower() in q:
            open_match = next((x for x in ctx["open_enriched"] if str(x["pos"]["symbol"]) == sym), None)
            if open_match:
                return format_positions_message({**ctx, "open_enriched": [open_match], "pend_pos": []})
            ep = ctx["latest_by_sym"].get(sym)
            fn = ctx["latest_funnel_by_sym"].get(sym)
            px = latest_bar_price(ctx["store"], sym)
            if ep:
                prop = _safe_json(ep.get("proposal_json"))
                reason = str((fn or {}).get("detail") or prop.get("thesis_summary") or "En observation").strip()
                return (
                    f"🔎 <b>Point sur {_esc(sym)}</b> (prix actuel <code>{_fmt_px(sym, px) if px > 0 else '--'}</code>)\n"
                    f"• Biais structurel : 1D <b>{_esc(ep.get('d1_bias'))}</b> · 4H <b>{_esc(ep.get('h4_bias'))}</b>\n"
                    f"• Dernière décision : <code>{_esc(ep.get('action'))}</code> ({_esc(ep.get('session'))})\n"
                    f"• Explication : <i>{_esc(reason)}</i>"
                )

    if any(w in q for w in ("pourquoi", "position", "trade", "ouvert", "sl", "tp", "cours", "evolu", "évolu")):
        return format_positions_message(ctx)
    if any(w in q for w in ("macro", "dollar", "dxy", "marché", "marche", "paire", "analyse", "tendance", "biais")):
        return format_market_analysis_message(ctx)
    if any(w in q for w in ("histori", "passé", "passe", "gagn", "perd", "résultat", "resultat", "bilan")):
        return format_history_message(ctx)
    if any(w in q for w in ("statut", "status", "capital", "solde", "equity", "risque", "compte", "combien", "ca va", "ça va", "salut", "bonjour")):
        return format_status_message(ctx)

    return (
        "💬 Je n'ai pas reconnu une question précise, alors voici le point complet en direct :\n\n"
        + format_status_message(ctx)
        + "\n\n💡 <i>Tu peux me demander par exemple : « pourquoi ce trade ? », « point sur EURUSD », « analyse marché » ou utiliser les boutons ci-dessous.</i>"
    )


def handle_telegram_message(
    text: str,
    cfg: SystemConfig,
    runtime_meta: dict[str, Any],
    backup_fn: Any = backup_state_to_supabase,
) -> str:
    """Process slash commands, tactile buttons, and free-text questions in rich French."""
    cmd = normalize_telegram_command(text)
    if cmd in ("/start", "/help"):
        return (
            "👋 <b>Nexus Trade Alert est connecté à ton desk sur Render.</b>\n\n"
            "Je surveille les 6 paires Forex en continu et je t'explique chaque décision en français :\n"
            "• <b>📊 Statut</b> (<code>/status</code>) — Capital live, drawdown, session et activité globale\n"
            "• <b>⚡ Positions</b> (<code>/positions</code>) — Détail d'un trade actif (prix, pips SL/TP, thèse et invalidation)\n"
            "• <b>🧠 Analyse Marché</b> (<code>/analyse</code>) — Biais 1D/4H des 6 paires, macro DXY/US10Y et raisons d'attente\n"
            "• <b>📜 Historique</b> (<code>/history</code>) — Winrate, PnL cumulé et derniers trades clôturés\n"
            "• <b>💾 Backup</b> (<code>/backup</code>) — Sauvegarde immédiate vers Supabase\n\n"
            "💬 <i>Tu peux aussi m'écrire normalement (ex. « pourquoi ce trade ? » ou « point sur EURUSD »).</i>"
        )

    if cmd == "/backup":
        res = backup_fn(cfg)
        if res.get("status") == "UPLOADED":
            return (
                "☁️ <b>Sauvegarde Supabase réussie</b>\n"
                f"• Bucket : <code>{_esc(res.get('bucket'))}</code> / <code>{_esc(res.get('object'))}</code>\n"
                f"• Taille compressée : <b>{int(res.get('bytes_gz') or 0) / 1024:.1f} Ko</b>\n"
                f"• Horodatage : <code>{_esc(res.get('ts_utc'))}</code>\n"
                "Ton capital, tes positions et la mémoire des épisodes sont bien sécurisés."
            )
        return f"⚠️ <b>Sauvegarde Supabase non effectuée :</b> <code>{_esc(res.get('status', 'ERREUR'))}</code>"

    ctx = _load_desk_context(cfg, runtime_meta)
    if cmd == "/status":
        return format_status_message(ctx)
    if cmd == "/positions":
        return format_positions_message(ctx)
    if cmd == "/analyse":
        return format_market_analysis_message(ctx)
    if cmd == "/history":
        return format_history_message(ctx)

    llm_reply = _answer_free_text_with_gemini(text, ctx)
    if llm_reply:
        return llm_reply
    return _answer_free_text_local(text, ctx)


def enrich_trade_alert(event: dict[str, Any], cfg: SystemConfig) -> str:
    """Enrich an alerts.jsonl event with real episode thesis, risk, and context for Telegram."""
    title = str(event.get("title") or "ALERTE")
    message = str(event.get("message") or "")
    sym = title.split()[0].upper() if title.split() else ""

    header = f"🔔 <b>{_esc(title)}</b>"
    details: list[str] = [f"• {_esc(message)}"] if message else []

    try:
        broker = PaperBroker(cfg.db_path, cfg)
        with broker.connect() as conn:
            pos = conn.execute(
                "SELECT * FROM paper_positions WHERE symbol = ? ORDER BY COALESCE(exit_ts, entry_ts) DESC LIMIT 1",
                (sym,),
            ).fetchone()
            ep = None
            if pos and pos["episode_id"]:
                ep = conn.execute("SELECT * FROM episodes WHERE episode_id = ?", (pos["episode_id"],)).fetchone()
            if ep:
                prop = _safe_json(ep["proposal_json"])
                rv = _safe_json(ep["risk_verdict_json"])
                thesis = str(prop.get("thesis_summary") or "").strip()
                invalid = str(prop.get("invalidation_condition") or "").strip()
                conf = float(ep["confidence"] or prop.get("confidence") or 0.0)
                risk_usd = float(rv.get("risk_usd") or 0.0)
                rr = float(rv.get("reward_to_risk") or 0.0)
                if pos and str(pos["status"]) == "CLOSED":
                    pnl = float(pos["net_pnl_usd"] or 0.0)
                    rm = float(pos["r_multiple"] or 0.0)
                    acct = broker.get_account_state(int(time.time()))
                    header = f"{'✅' if pnl >= 0 else '❌'} <b>Clôture {_esc(title)}</b>"
                    details.append(f"• Résultat net : <b>${pnl:+.2f} ({rm:+.2f}R)</b> · Nouveau solde : <b>${float(acct.get('current_equity_usd') or 0):.2f}</b>")
                else:
                    header = f"🚀 <b>Nouveau trade placé : {_esc(title)}</b>"
                    if risk_usd > 0:
                        details.append(f"• Risque : <b>${risk_usd:.2f}</b> · Objectif : <b>{rr:.1f}R</b> · Confiance : <b>{conf * 100:.0f}%</b>")
                if thesis:
                    details.append(f"• <b>Pourquoi :</b> {_esc(thesis)}")
                if invalid and (not pos or str(pos["status"]) != "CLOSED"):
                    details.append(f"• <b>Invalidation :</b> {_esc(invalid)}")
    except Exception:
        pass

    return "\n".join([header, *details])
