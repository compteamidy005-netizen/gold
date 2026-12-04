"""Lightweight Supabase Storage state persistence for ephemeral cloud containers (Koyeb / Render / HF)."""

from __future__ import annotations

import gzip
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from ..agent.memory import CausalMemoryStore
from ..agent.paper_broker import PaperBroker
from ..config import SystemConfig
from .store import MarketStore

DEFAULT_BUCKET = "gold-trader-state"
DEFAULT_OBJECT = "state_snapshot.json.gz"
STATE_TABLES: tuple[str, ...] = ("paper_account", "paper_positions", "episodes", "semantic_rules")
JSON_FILES: tuple[str, ...] = ("period_state.json", "catchup_cursor.json", "last_catchup_briefing.json")
JSONL_FILES: tuple[str, ...] = ("alerts.jsonl", "funnel.jsonl")


def get_supabase_config() -> tuple[str, str, str, str]:
    """Read Supabase URL, service key, bucket, and object name from environment."""
    url = (os.environ.get("SUPABASE_URL") or "").strip().rstrip("/")
    key = (
        os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
        or os.environ.get("SUPABASE_KEY")
        or ""
    ).strip()
    bucket = (os.environ.get("SUPABASE_BUCKET") or DEFAULT_BUCKET).strip()
    obj = (os.environ.get("SUPABASE_STATE_OBJECT") or DEFAULT_OBJECT).strip()
    return url, key, bucket, obj


def is_supabase_configured() -> bool:
    """Return True when both Supabase URL and API key are configured."""
    url, key, _, _ = get_supabase_config()
    return bool(url and key)


def _headers(key: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    h = {"Authorization": f"Bearer {key}", "apikey": key}
    if extra:
        h.update(extra)
    return h


def ensure_bucket_exists(url: str, key: str, bucket: str, timeout: int = 15) -> bool:
    """Create private Supabase Storage bucket if it does not already exist."""
    resp = requests.get(f"{url}/storage/v1/bucket/{bucket}", headers=_headers(key), timeout=timeout)
    if resp.status_code == 200:
        return True
    create = requests.post(
        f"{url}/storage/v1/bucket",
        headers=_headers(key, {"Content-Type": "application/json"}),
        json={"id": bucket, "name": bucket, "public": False},
        timeout=timeout,
    )
    if create.status_code in (200, 201, 409):
        return True
    create.raise_for_status()
    return True


def _init_all_schemas(cfg: SystemConfig) -> None:
    MarketStore(cfg.db_path)
    CausalMemoryStore(cfg.db_path)
    PaperBroker(cfg.db_path, cfg)


def export_state_snapshot(cfg: SystemConfig) -> bytes:
    """Export irreplaceable trading state (DB state tables + JSON/JSONL sidecars) as gzipped JSON."""
    _init_all_schemas(cfg)
    storage_dir = cfg.db_path.parent
    tables: dict[str, list[dict[str, Any]]] = {}

    conn = sqlite3.connect(cfg.db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        for t in STATE_TABLES:
            rows = conn.execute(f"SELECT * FROM {t}").fetchall()
            tables[t] = [dict(r) for r in rows]
    finally:
        conn.close()

    files_text: dict[str, str] = {}
    for fn in JSON_FILES:
        p = storage_dir / fn
        if p.is_file():
            files_text[fn] = p.read_text(encoding="utf-8", errors="replace")
    for fn in JSONL_FILES:
        p = storage_dir / fn
        if p.is_file():
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()[-500:]
            files_text[fn] = "\n".join(lines) + ("\n" if lines else "")

    payload = {
        "schema_version": 1,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "tables": tables,
        "files": files_text,
    }
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return gzip.compress(raw, compresslevel=6)


def import_state_snapshot(cfg: SystemConfig, gz_bytes: bytes) -> dict[str, int]:
    """Restore exported gzipped JSON snapshot into SQLite DB and storage JSON files."""
    _init_all_schemas(cfg)
    payload = json.loads(gzip.decompress(gz_bytes).decode("utf-8"))
    tables: dict[str, list[dict[str, Any]]] = payload.get("tables") or {}
    files_text: dict[str, str] = payload.get("files") or {}
    restored: dict[str, int] = {}

    conn = sqlite3.connect(cfg.db_path, timeout=30.0)
    try:
        for t in STATE_TABLES:
            rows = tables.get(t) or []
            if not rows:
                restored[t] = 0
                continue
            valid_cols = [r[1] for r in conn.execute(f"PRAGMA table_info({t})").fetchall()]
            cols = [c for c in valid_cols if c in rows[0]]
            if not cols:
                restored[t] = 0
                continue
            placeholders = ",".join("?" for _ in cols)
            col_sql = ",".join(cols)
            sql = f"INSERT OR REPLACE INTO {t} ({col_sql}) VALUES ({placeholders})"
            vals = [tuple(row.get(c) for c in cols) for row in rows]
            conn.executemany(sql, vals)
            restored[t] = len(vals)
        conn.commit()
    finally:
        conn.close()

    storage_dir = cfg.db_path.parent
    storage_dir.mkdir(parents=True, exist_ok=True)
    for fn, content in files_text.items():
        if fn in (*JSON_FILES, *JSONL_FILES) and isinstance(content, str):
            (storage_dir / fn).write_text(content, encoding="utf-8")
            restored[f"file:{fn}"] = len(content)
    return restored


def backup_state_to_supabase(cfg: SystemConfig, timeout: int = 20) -> dict[str, Any]:
    """Compress and upsert the current trading state snapshot to private Supabase Storage."""
    url, key, bucket, obj = get_supabase_config()
    if not url or not key:
        return {"status": "DISABLED"}
    ensure_bucket_exists(url, key, bucket, timeout=timeout)
    gz_bytes = export_state_snapshot(cfg)
    upload_url = f"{url}/storage/v1/object/{bucket}/{obj}"
    resp = requests.post(
        upload_url,
        headers=_headers(key, {"Content-Type": "application/gzip", "x-upsert": "true"}),
        data=gz_bytes,
        timeout=timeout,
    )
    resp.raise_for_status()
    return {
        "status": "UPLOADED",
        "bucket": bucket,
        "object": obj,
        "bytes_gz": len(gz_bytes),
        "ts_utc": datetime.now(timezone.utc).isoformat(),
    }


def restore_state_from_supabase(cfg: SystemConfig, timeout: int = 20) -> dict[str, Any]:
    """Download and restore state snapshot from Supabase Storage if one exists."""
    url, key, bucket, obj = get_supabase_config()
    if not url or not key:
        return {"status": "DISABLED"}
    dl_url = f"{url}/storage/v1/object/{bucket}/{obj}"
    resp = requests.get(dl_url, headers=_headers(key), timeout=timeout)
    if resp.status_code in (400, 404):
        return {"status": "NO_REMOTE_SNAPSHOT", "bucket": bucket, "object": obj}
    resp.raise_for_status()
    counts = import_state_snapshot(cfg, resp.content)
    return {"status": "RESTORED", "bucket": bucket, "object": obj, "bytes_gz": len(resp.content), "restored": counts}
