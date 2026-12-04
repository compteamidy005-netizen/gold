"""Macroeconomic yields (FRED DFII10), economic calendar, and RSS news ingestors."""

from __future__ import annotations

import hashlib
import html
import logging
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import requests

from ..config import SystemConfig
from .store import MarketStore

logger = logging.getLogger(__name__)

FRED_DFII10_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFII10"
FF_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
RSS_SOURCES: dict[str, str] = {
    "fed_press": "https://www.federalreserve.gov/feeds/press_all.xml",
    "ecb_press": "https://www.ecb.europa.eu/rss/press.html",
    "fxstreet_news": "https://www.fxstreet.com/rss/news",
    "cnbc_economy": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20910258",
    "cnbc_world": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100727362",
}

_ITEM_RE = re.compile(r"<item\b[^>]*>(.*?)</item>", re.DOTALL | re.IGNORECASE)


def _extract_tag(block: str, tag: str) -> str:
    m = re.search(rf"<{tag}\b[^>]*>(.*?)</{tag}>", block, re.DOTALL | re.IGNORECASE)
    if not m:
        return ""
    val = m.group(1).strip()
    if val.startswith("<![CDATA[") and val.endswith("]]>"):
        val = val[9:-3]
    val = re.sub(r"<[^>]+>", " ", val)
    return html.unescape(re.sub(r"\s+", " ", val)).strip()


def sync_fred_real_yields(store: MarketStore, cfg: SystemConfig | None = None) -> int:
    """Fetch official US 10-Year TIPS Real Yield daily series (DFII10)."""
    cfg = cfg or SystemConfig()
    resp = requests.get(FRED_DFII10_URL, timeout=cfg.request_timeout_sec)
    resp.raise_for_status()
    points: list[tuple[str, float]] = []
    for idx, line in enumerate(resp.text.splitlines()):
        if idx == 0 or not line.strip():
            continue
        parts = line.split(",")
        if len(parts) < 2:
            continue
        date_str, val_str = parts[0].strip(), parts[1].strip()
        if not val_str or val_str == ".":
            continue
        try:
            points.append((date_str, float(val_str)))
        except ValueError:
            continue
    return store.upsert_macro_series("FRED_DFII10", points, source="fred_csv")


def sync_economic_calendar(store: MarketStore, cfg: SystemConfig | None = None) -> int:
    """Fetch scheduled macro economic events (USD CPI, NFP, FOMC, etc.)."""
    cfg = cfg or SystemConfig()
    resp = requests.get(
        FF_CALENDAR_URL,
        headers={"User-Agent": cfg.yahoo_user_agent},
        timeout=cfg.request_timeout_sec,
    )
    resp.raise_for_status()
    raw = resp.json()
    events: list[dict] = []
    for item in raw:
        dt_str = item.get("date")
        title = (item.get("title") or "").strip()
        country = (item.get("country") or "").strip()
        if not dt_str or not title:
            continue
        try:
            dt = datetime.fromisoformat(dt_str)
            ts_utc = int(dt.astimezone(timezone.utc).timestamp())
        except Exception:
            continue
        eid = hashlib.sha256(f"{ts_utc}:{country}:{title}".encode()).hexdigest()[:24]
        events.append(
            {
                "event_id": eid,
                "ts_utc": ts_utc,
                "country": country,
                "impact": (item.get("impact") or "Low").strip(),
                "title": title,
                "actual": str(item.get("actual") or "").strip(),
                "forecast": str(item.get("forecast") or "").strip(),
                "previous": str(item.get("previous") or "").strip(),
                "source": "faireconomy_ff",
            }
        )
    return store.upsert_calendar_events(events)


def _parse_rss_ts(raw_date: str | None) -> int:
    if not raw_date:
        return int(datetime.now(timezone.utc).timestamp())
    try:
        dt = parsedate_to_datetime(raw_date.strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.astimezone(timezone.utc).timestamp())
    except Exception:
        try:
            dt = datetime.fromisoformat(raw_date.strip().replace("Z", "+00:00"))
            return int(dt.astimezone(timezone.utc).timestamp())
        except Exception:
            return int(datetime.now(timezone.utc).timestamp())


def sync_macro_news(store: MarketStore, cfg: SystemConfig | None = None) -> dict[str, int]:
    """Fetch macro news headlines from Fed & FXStreet RSS feeds (no expat dependency)."""
    cfg = cfg or SystemConfig()
    counts: dict[str, int] = {}
    for source_name, url in RSS_SOURCES.items():
        try:
            resp = requests.get(
                url,
                headers={"User-Agent": cfg.yahoo_user_agent},
                timeout=cfg.request_timeout_sec,
            )
            resp.raise_for_status()
            text = resp.text.lstrip("\ufeff \r\n\t")
            items: list[dict] = []
            for block in _ITEM_RE.findall(text):
                title = _extract_tag(block, "title")
                link = _extract_tag(block, "link")
                desc = _extract_tag(block, "description")
                pub = _extract_tag(block, "pubDate")
                if not title:
                    continue
                ts_utc = _parse_rss_ts(pub)
                iid = hashlib.sha256(f"{source_name}:{title}:{link}".encode()).hexdigest()[:24]
                items.append(
                    {
                        "item_id": iid,
                        "ts_utc": ts_utc,
                        "source": source_name,
                        "title": title,
                        "summary": desc[:500],
                        "link": link,
                    }
                )
            counts[source_name] = store.upsert_news_items(items)
        except Exception as exc:
            logger.warning("RSS sync failed for %s: %s", source_name, exc)
            counts[source_name] = -1
    return counts


def sync_all_macro(store: MarketStore, cfg: SystemConfig | None = None) -> dict[str, int]:
    cfg = cfg or SystemConfig()
    out: dict[str, int] = {}
    try:
        out["FRED_DFII10"] = sync_fred_real_yields(store, cfg)
    except Exception as exc:
        logger.warning("FRED sync failed: %s", exc)
        out["FRED_DFII10"] = -1
    try:
        out["economic_calendar"] = sync_economic_calendar(store, cfg)
    except Exception as exc:
        logger.warning("Calendar sync failed: %s", exc)
        out["economic_calendar"] = -1
    out.update(sync_macro_news(store, cfg))
    return out
