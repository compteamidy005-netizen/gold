"""Historical CSV/ZIP ingestor (HistData EST M1 & MT5 CSV) + SQLite MarketStore backfill."""

from __future__ import annotations

import csv
import http.cookiejar
import io
import logging
import re
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

from ..engine.mtf import aggregate_bars
from .store import Bar, MarketStore

logger = logging.getLogger(__name__)

HISTDATA_BASE_URL = "https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes"


def _parse_datetime_utc(date_str: str, time_str: str | None, tz_offset_hours: int) -> int:
    """Parse common HistData/MT5 date+time formats and shift by `-tz_offset_hours` to UTC epoch."""
    ds = date_str.strip()
    ts = (time_str or "").strip()
    combined = f"{ds} {ts}".strip() if ts else ds
    for fmt in (
        "%Y%m%d %H%M%S",
        "%Y%m%d %H%M",
        "%Y.%m.%d %H:%M:%S",
        "%Y.%m.%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
    ):
        try:
            dt = datetime.strptime(combined, fmt).replace(tzinfo=timezone.utc)
            return int(dt.timestamp()) - int(tz_offset_hours * 3600)
        except ValueError:
            continue
    raise ValueError(f"Unsupported CSV timestamp: {combined!r}")


def parse_forex_csv_text(
    text: str,
    symbol: str,
    timeframe: str = "1m",
    tz_offset_hours: int = -5,
    source: str = "histdata_csv",
) -> list[Bar]:
    """
    Parse HistData ASCII M1 (`YYYYMMDD HHMMSS;O;H;L;C;V`) or MT5 CSV/TSV bars into `Bar` objects.
    Default `tz_offset_hours=-5` matches HistData fixed EST (UTC-5 all year -> +5h to UTC).
    """
    sym = symbol.upper().strip()
    bars: list[Bar] = []
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return bars

    sample = lines[0]
    delim = ";" if ";" in sample else ("\t" if "\t" in sample else ",")
    reader = csv.reader(lines, delimiter=delim)

    for row in reader:
        if not row or len(row) < 5:
            continue
        head = row[0].lstrip("\ufeff").strip()
        if any(tok in head.upper() for tok in ("DATE", "TIME", "TIMESTAMP", "<DATE>")):
            continue

        # Detect whether Date and Time are 1 combined column (HistData / unified MT5) or 2 columns (MT5 export)
        try:
            # Try 1-col timestamp first if row[1] looks numeric float
            float(row[1])
            ts_utc = _parse_datetime_utc(head, None, tz_offset_hours)
            o, h, l, c = float(row[1]), float(row[2]), float(row[3]), float(row[4])
            vol = float(row[5]) if len(row) > 5 and row[5] else 0.0
        except (ValueError, IndexError):
            if len(row) < 6:
                continue
            try:
                ts_utc = _parse_datetime_utc(head, row[1], tz_offset_hours)
                o, h, l, c = float(row[2]), float(row[3]), float(row[4]), float(row[5])
                vol = float(row[6]) if len(row) > 6 and row[6] else 0.0
            except (ValueError, IndexError):
                continue

        bars.append(
            Bar(
                symbol=sym,
                timeframe=timeframe,
                ts_utc=ts_utc,
                open=o,
                high=h,
                low=l,
                close=c,
                volume=vol,
                source=source,
            )
        )

    bars.sort(key=lambda b: b.ts_utc)
    return bars


def import_csv_or_zip_to_store(
    path: str | Path,
    store: MarketStore,
    symbol: str,
    source_tf: str = "1m",
    target_tfs: Sequence[str] = ("5m", "15m", "1h"),
    tz_offset_hours: int = -5,
    overwrite_existing: bool = False,
) -> dict[str, int]:
    """Load CSV or ZIP of historical bars, optionally aggregate `target_tfs`, and insert into SQLite."""
    p = Path(path)
    texts: list[str] = []
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as zf:
            for name in sorted(zf.namelist()):
                if name.lower().endswith(".csv"):
                    texts.append(zf.read(name).decode("utf-8", errors="ignore"))
    else:
        texts.append(p.read_text(encoding="utf-8", errors="ignore"))

    raw_bars: list[Bar] = []
    src_name = f"csv:{p.name[:24]}"
    for txt in texts:
        raw_bars.extend(parse_forex_csv_text(txt, symbol=symbol, timeframe=source_tf, tz_offset_hours=tz_offset_hours, source=src_name))

    if not raw_bars:
        return {tf: 0 for tf in target_tfs}

    # Deduplicate parsed raw bars chronologically
    dedup: dict[int, Bar] = {b.ts_utc: b for b in raw_bars}
    ordered = [dedup[k] for k in sorted(dedup)]

    counts: dict[str, int] = {}
    for tf in target_tfs:
        bars_tf = ordered if tf == source_tf else aggregate_bars(ordered, tf)
        if overwrite_existing:
            counts[tf] = store.upsert_bars(bars_tf)
        else:
            # Preserve existing fresh Swissquote/Yahoo bars on identical timestamps while filling historical gaps
            with store.connect() as conn:
                rows = [
                    (b.symbol, b.timeframe, b.ts_utc, b.open, b.high, b.low, b.close, b.volume, b.taker_buy_volume, b.trade_count, b.source)
                    for b in bars_tf
                ]
                before = conn.total_changes
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO bars (
                        symbol, timeframe, ts_utc, open, high, low, close, volume, taker_buy_volume, trade_count, source
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                counts[tf] = conn.total_changes - before
    return counts


def download_histdata_archive(
    symbol: str,
    year: int,
    month: int | None,
    dest_dir: Path,
    timeout_sec: int = 40,
) -> Path | None:
    """Download one yearly (month=None, for past years) or monthly ASCII M1 ZIP from HistData."""
    sym = symbol.upper().strip()
    dest_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{year}" if month is None else f"{year}{month:02d}"
    out_zip = dest_dir / f"DAT_ASCII_{sym}_M1_{tag}.zip"
    if out_zip.exists() and out_zip.stat().st_size > 1000:
        return out_zip

    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    page_url = f"{HISTDATA_BASE_URL}/{sym.lower()}/{year}" if month is None else f"{HISTDATA_BASE_URL}/{sym.lower()}/{year}/{month}"
    req = urllib.request.Request(page_url, headers={"User-Agent": "Mozilla/5.0"})
    html = opener.open(req, timeout=timeout_sec).read().decode("utf-8", errors="ignore")
    form = dict(re.findall(r'<input[^>]+name=["\']([^"\']+)["\'][^>]*value=["\']([^"\']*)["\']', html))
    if "tk" not in form:
        return None
    post_req = urllib.request.Request(
        "https://www.histdata.com/get.php",
        data=urllib.parse.urlencode(form).encode("utf-8"),
        headers={"User-Agent": "Mozilla/5.0", "Referer": page_url},
    )
    raw = opener.open(post_req, timeout=timeout_sec).read()
    if raw[:2] != b"PK":
        return None
    out_zip.write_bytes(raw)
    return out_zip


def download_histdata_month(symbol: str, year: int, month: int, dest_dir: Path, timeout_sec: int = 25) -> Path | None:
    """Download one monthly ASCII M1 ZIP from HistData using standard form session (no anti-bot bypass)."""
    return download_histdata_archive(symbol, year, month, dest_dir, timeout_sec=timeout_sec)


def sync_histdata_year(
    store: MarketStore,
    symbols: Iterable[str] = ("EURUSD", "USDJPY", "AUDUSD", "USDCAD"),
    year: int = 2026,
    months: Iterable[int] | None = tuple(range(1, 12)),
    dest_dir: str | Path = "/storage/emulated/0/IA TRADER/csv_2026",
    target_tfs: Sequence[str] = ("5m", "15m", "1h"),
) -> dict[str, dict[str, int]]:
    """
    Download HistData M1 ZIPs for `year` (yearly archive when `months=None` or monthly fallback)
    and backfill `5m/15m/1h` gaps in MarketStore.
    """
    out_dir = Path(dest_dir)
    summary: dict[str, dict[str, int]] = {}
    for sym in symbols:
        sym_u = sym.upper()
        sym_totals = {tf: 0 for tf in target_tfs}
        zips_ok = 0

        # If months=None or yearly archive works directly for past full years, prefer 1 archive request
        archives: list[Path] = []
        if months is None:
            zp = download_histdata_archive(sym_u, year, None, out_dir)
            if zp is not None:
                archives.append(zp)
        if not archives:
            month_list = tuple(months) if months is not None else tuple(range(1, 13))
            for m in month_list:
                try:
                    zpath = download_histdata_archive(sym_u, year, m, out_dir)
                    if zpath is not None:
                        archives.append(zpath)
                except Exception as exc:
                    logger.warning("HistData %s %d-%02d download skipped: %s", sym_u, year, m, exc)

        for zpath in archives:
            try:
                zips_ok += 1
                res = import_csv_or_zip_to_store(
                    zpath,
                    store,
                    symbol=sym_u,
                    source_tf="1m",
                    target_tfs=target_tfs,
                    tz_offset_hours=-5,
                    overwrite_existing=False,
                )
                for tf, cnt in res.items():
                    sym_totals[tf] = sym_totals.get(tf, 0) + cnt
            except Exception as exc:
                logger.warning("HistData import %s %s skipped: %s", sym_u, zpath.name, exc)
        summary[sym_u] = {"zips": zips_ok, **sym_totals}
    return summary
