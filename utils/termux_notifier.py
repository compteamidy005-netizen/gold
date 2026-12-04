"""100% local Termux alerting & wake-lock resilience (strictly zero status-bar notifications)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TermuxNotifier:
    """Logs alerts to JSONL, keeps in-memory banner events, rings terminal bell, and uses wake-lock/haptics."""

    def __init__(self, alert_log_path: str | Path = "logs/alerts.jsonl") -> None:
        self.alert_log = Path(alert_log_path)
        self.alert_log.parent.mkdir(parents=True, exist_ok=True)
        self.has_vibrate = shutil.which("termux-vibrate") is not None
        self.has_wakelock = shutil.which("termux-wake-lock") is not None
        self.recent_alerts: list[dict[str, Any]] = []

    def acquire_wake_lock(self) -> None:
        """Prevent Android from putting Termux into deep sleep during live WS monitoring."""
        if self.has_wakelock:
            try:
                subprocess.run(["termux-wake-lock"], check=False, timeout=3)
            except Exception:
                pass

    def send(self, title: str, message: str, level: str = "INFO", beep: bool = True) -> dict[str, Any]:
        event = {
            "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "level": level.upper(),
            "title": title,
            "message": message,
        }
        self.recent_alerts.append(event)
        self.recent_alerts = self.recent_alerts[-50:]
        with self.alert_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")

        if beep:
            sys.stdout.write("\a")
            sys.stdout.flush()

        if self.has_vibrate and level.upper() in ("CRITICAL", "KILL_SWITCH", "TRADE"):
            try:
                subprocess.run(["termux-vibrate", "-d", "150"], check=False, timeout=3)
            except Exception:
                pass
        return event
