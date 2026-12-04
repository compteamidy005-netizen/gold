"""Koyeb / Docker 24/7 headless runner with HTTP /health probe and Supabase state sync."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from aiohttp import web

from .agent.catchup import DEFAULT_CATCHUP_SYMBOLS, run_offline_catchup_and_briefing
from .agent.paper_broker import PaperBroker
from .config import SystemConfig
from .data.supabase_sync import (
    backup_state_to_supabase,
    export_state_snapshot,
    is_supabase_configured,
    restore_state_from_supabase,
)
from .data.sync import sync_all
from .telegram_assistant import (
    TELEGRAM_BOT_COMMANDS,
    TELEGRAM_REPLY_KEYBOARD,
    enrich_trade_alert,
    handle_telegram_message as _handle_telegram_command,
    send_telegram_message,
)
from .termux_panel import SYMBOLS, watch_async


def _read_health_snapshot(cfg: SystemConfig, runtime_meta: dict[str, Any]) -> dict[str, Any]:
    acct: dict[str, Any] = {}
    open_count = 0
    pending_count = 0
    try:
        broker = PaperBroker(cfg.db_path, cfg)
        acct = broker.get_account_state(int(time.time()))
        with broker.connect() as conn:
            open_count = int(conn.execute("SELECT COUNT(*) FROM paper_positions WHERE status='OPEN'").fetchone()[0])
            pending_count = int(conn.execute("SELECT COUNT(*) FROM paper_positions WHERE status='PENDING'").fetchone()[0])
    except Exception as exc:
        runtime_meta["db_error"] = str(exc)
    return {
        "status": "ok",
        "service": "gold_ai_trader",
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "phase": runtime_meta.get("phase", "STARTING"),
        "equity_usd": round(float(acct.get("current_equity_usd") or cfg.initial_equity_usd), 2),
        "daily_pnl_usd": round(float(acct.get("daily_pnl_usd") or 0.0), 2),
        "open_positions": open_count,
        "pending_orders": pending_count,
        "supabase_enabled": is_supabase_configured(),
        "last_supabase_backup": runtime_meta.get("last_backup"),
        "uptime_sec": int(time.time() - float(runtime_meta.get("started_ts") or time.time())),
    }


async def _telegram_commands_loop(
    cfg: SystemConfig,
    stop_evt: asyncio.Event,
    runtime_meta: dict[str, Any],
) -> None:
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        return

    base = f"https://api.telegram.org/bot{token}"
    try:
        await asyncio.to_thread(
            requests.post,
            f"{base}/setMyCommands",
            json={"commands": TELEGRAM_BOT_COMMANDS},
            timeout=10,
        )
    except Exception:
        pass

    offset = 0
    started_ts = int(float(runtime_meta.get("started_ts") or time.time()))
    try:
        init_resp = await asyncio.to_thread(
            requests.get,
            f"{base}/getUpdates",
            params={"offset": -1, "limit": 1, "timeout": 0, "allowed_updates": '["message"]'},
            timeout=10,
        )
        if init_resp.status_code == 200:
            res_list = init_resp.json().get("result") or []
            if res_list:
                last_msg_date = int((res_list[-1].get("message") or {}).get("date") or 0)
                if last_msg_date < started_ts - 5:
                    offset = int(res_list[-1].get("update_id") or 0) + 1
    except Exception:
        pass

    while not stop_evt.is_set():
        try:
            resp = await asyncio.to_thread(
                requests.get,
                f"{base}/getUpdates",
                params={"offset": offset, "timeout": 20, "allowed_updates": '["message"]'},
                timeout=25,
            )
            data = resp.json() if resp.status_code == 200 else {}
            for upd in data.get("result") or []:
                uid = int(upd.get("update_id") or 0)
                if uid >= offset:
                    offset = uid + 1
                msg = upd.get("message") or {}
                msg_chat_id = str((msg.get("chat") or {}).get("id") or "")
                msg_date = int(msg.get("date") or 0)
                text = (msg.get("text") or "").strip()
                if msg_chat_id != chat_id or not text or msg_date < started_ts - 5:
                    continue
                reply = await asyncio.to_thread(_handle_telegram_command, text, cfg, runtime_meta)
                await asyncio.to_thread(send_telegram_message, reply, token, chat_id, True)
        except asyncio.CancelledError:
            raise
        except Exception:
            await asyncio.sleep(3.0)


async def _supabase_and_alerts_loop(
    cfg: SystemConfig,
    stop_evt: asyncio.Event,
    runtime_meta: dict[str, Any],
) -> None:
    last_hash = ""
    last_backup_ts = 0.0
    alerts_path = cfg.db_path.parent / "alerts.jsonl"
    seen_alerts = 0
    if alerts_path.is_file():
        seen_alerts = len(alerts_path.read_text(encoding="utf-8", errors="replace").splitlines())

    while not stop_evt.is_set():
        await asyncio.sleep(15.0)
        if stop_evt.is_set():
            break

        # Forward new trade alerts to Telegram if configured
        if alerts_path.is_file():
            try:
                lines = alerts_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if len(lines) > seen_alerts:
                    for ln in lines[seen_alerts:]:
                        if ln.strip():
                            ev = json.loads(ln)
                            enriched = await asyncio.to_thread(enrich_trade_alert, ev, cfg)
                            await asyncio.to_thread(send_telegram_message, enriched)
                    seen_alerts = len(lines)
            except Exception:
                pass

        if not is_supabase_configured():
            continue

        try:
            snap_gz = await asyncio.to_thread(export_state_snapshot, cfg)
            cur_hash = hashlib.sha256(snap_gz).hexdigest()
            now_t = time.time()
            if cur_hash != last_hash or (now_t - last_backup_ts) >= 900.0:
                res = await asyncio.to_thread(backup_state_to_supabase, cfg)
                last_hash = cur_hash
                last_backup_ts = now_t
                runtime_meta["last_backup"] = res.get("ts_utc")
                print(
                    f"[SUPABASE] Backup OK ({res.get('bytes_gz', 0)}B -> {res.get('bucket')}/{res.get('object')})",
                    flush=True,
                )
        except Exception as exc:
            print(f"[SUPABASE] Backup erreur: {exc}", flush=True)


async def run_cloud_async(symbol: str = "EURUSD", chart_tf: str = "15m") -> None:
    cfg = SystemConfig.forex_desk()
    runtime_meta: dict[str, Any] = {"started_ts": time.time(), "phase": "BOOTING"}
    stop_evt = asyncio.Event()

    async def handle_health(_request: web.Request) -> web.Response:
        snap = await asyncio.to_thread(_read_health_snapshot, cfg, runtime_meta)
        return web.json_response(snap)

    app = web.Application()
    app.router.add_get("/", handle_health)
    app.router.add_get("/health", handle_health)
    runner = web.AppRunner(app)
    await runner.setup()
    port = int(os.environ.get("PORT") or "8000")
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()
    print(f"[CLOUD] Serveur HTTP /health actif sur 0.0.0.0:{port}", flush=True)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_evt.set)
        except NotImplementedError:
            pass

    if is_supabase_configured():
        runtime_meta["phase"] = "RESTORING_SUPABASE"
        try:
            res = await asyncio.to_thread(restore_state_from_supabase, cfg)
            print(f"[SUPABASE] Restore: {res}", flush=True)
        except Exception as exc:
            print(f"[SUPABASE] Restore erreur (poursuite démarrage): {exc}", flush=True)

    runtime_meta["phase"] = "INITIAL_SYNC"
    try:
        sync_res = await asyncio.to_thread(sync_all, cfg, 14)
        print(f"[CLOUD] Sync initial terminé ({len(sync_res)} séries)", flush=True)
        cu = await asyncio.to_thread(
            run_offline_catchup_and_briefing,
            cfg,
            list(DEFAULT_CATCHUP_SYMBOLS),
            None,
            False,
            True,
        )
        print(f"[CLOUD] Catchup: {cu.get('status')} | missed={len(cu.get('missed_trades') or [])}", flush=True)
    except Exception as exc:
        print(f"[CLOUD] Sync/Catchup initial warning: {exc}", flush=True)

    runtime_meta["phase"] = "RUNNING"
    sync_task = asyncio.create_task(_supabase_and_alerts_loop(cfg, stop_evt, runtime_meta))
    tg_task = asyncio.create_task(_telegram_commands_loop(cfg, stop_evt, runtime_meta))
    watch_task = asyncio.create_task(
        watch_async(symbol=symbol, chart_tf=chart_tf, symbols=list(SYMBOLS), use_agy=False, headless=True)
    )

    try:
        done, _ = await asyncio.wait(
            [watch_task, asyncio.create_task(stop_evt.wait())],
            return_when=asyncio.FIRST_COMPLETED,
        )
        _ = done
    finally:
        stop_evt.set()
        watch_task.cancel()
        sync_task.cancel()
        tg_task.cancel()
        await asyncio.gather(watch_task, sync_task, tg_task, return_exceptions=True)
        if is_supabase_configured():
            try:
                res = await asyncio.to_thread(backup_state_to_supabase, cfg)
                print(f"[SUPABASE] Backup final arrêt: {res}", flush=True)
            except Exception as exc:
                print(f"[SUPABASE] Backup final erreur: {exc}", flush=True)
        await runner.cleanup()


def main() -> None:
    sym = (os.environ.get("TRADER_SYMBOL") or "EURUSD").strip().upper()
    tf = (os.environ.get("TRADER_TF") or "15m").strip()
    asyncio.run(run_cloud_async(symbol=sym, chart_tf=tf))


if __name__ == "__main__":
    main()
