"""Unified real-data synchronization and XAU/EUR + XAU/JPY triangulation builder."""

from __future__ import annotations

from ..config import SystemConfig
from .binance_ingestor import sync_binance_gold
from .macro_ingestor import sync_all_macro
from .store import Bar, MarketStore
from .xauusd_ingestor import fetch_xauusd_bbo
from .yahoo_ingestor import sync_yahoo_universe


def compute_synthetic_gold_crosses(
    store: MarketStore,
    gold_symbol: str = "GC_F",
    timeframes: tuple[str, ...] = ("1h", "1d"),
) -> dict[str, int]:
    """Compute XAU/EUR and XAU/JPY from real USD gold, falling back to PAXGUSDT when GC_F is stale (>60m)."""
    results: dict[str, int] = {}
    for tf in timeframes:
        gc_list = store.load_bars(gold_symbol, tf)
        paxg_list = store.load_bars("PAXGUSDT", tf) if gold_symbol == "GC_F" else []
        use_paxg = False
        if gold_symbol == "GC_F" and paxg_list:
            gc_last = gc_list[-1].ts_utc if gc_list else 0
            if paxg_list[-1].ts_utc - gc_last > 3600:
                use_paxg = True
        src_sym = "PAXGUSDT" if use_paxg else gold_symbol
        gold_bars = {b.ts_utc: b for b in (paxg_list if use_paxg else gc_list)}
        eur_bars = {b.ts_utc: b for b in store.load_bars("EURUSD", tf)}
        jpy_bars = {b.ts_utc: b for b in store.load_bars("USDJPY", tf)}
        # On weekends when EURUSD/USDJPY are closed, carry last known FX rate cleanly for PAXG crosses
        last_e = sorted(eur_bars.items())[-1][1] if eur_bars else None
        last_j = sorted(jpy_bars.items())[-1][1] if jpy_bars else None

        xau_eur: list[Bar] = []
        xau_jpy: list[Bar] = []
        for ts, g in sorted(gold_bars.items()):
            e = eur_bars.get(ts) or (last_e if use_paxg and last_e and ts > last_e.ts_utc else None)
            if e and e.close > 0 and e.open > 0:
                xau_eur.append(
                    Bar(
                        symbol="XAU_EUR",
                        timeframe=tf,
                        ts_utc=ts,
                        open=g.open / e.open,
                        high=g.high / min(e.low, e.open, e.close) if min(e.low, e.open, e.close) > 0 else g.high / e.close,
                        low=g.low / max(e.high, e.open, e.close),
                        close=g.close / e.close,
                        volume=g.volume,
                        source=f"synth:{src_sym}/EURUSD",
                    )
                )
            j = jpy_bars.get(ts) or (last_j if use_paxg and last_j and ts > last_j.ts_utc else None)
            if j and j.close > 0 and j.open > 0:
                xau_jpy.append(
                    Bar(
                        symbol="XAU_JPY",
                        timeframe=tf,
                        ts_utc=ts,
                        open=g.open * j.open,
                        high=g.high * j.high,
                        low=g.low * j.low,
                        close=g.close * j.close,
                        volume=g.volume,
                        source=f"synth:{src_sym}*USDJPY",
                    )
                )

        results[f"XAU_EUR:{tf}"] = store.upsert_bars(xau_eur)
        results[f"XAU_JPY:{tf}"] = store.upsert_bars(xau_jpy)
        results[f"cross_source:{tf}"] = 1 if use_paxg else 0
    return results


def sync_all(cfg: SystemConfig | None = None, binance_days_15m: int = 180) -> dict[str, int]:
    """Run complete real market, macro, calendar, news, and cross-currency sync."""
    cfg = cfg or SystemConfig()
    store = MarketStore(cfg.db_path)
    summary: dict[str, int] = {}
    summary.update(sync_yahoo_universe(store, cfg=cfg, timeframes=("5m", "15m", "1h", "1d")))
    summary.update(sync_binance_gold(store, cfg=cfg, days_back_15m=binance_days_15m))
    try:
        q = fetch_xauusd_bbo(cfg=cfg)
        summary["XAUUSD:bbo"] = 1 if q.mid > 0 else 0
    except Exception:
        summary["XAUUSD:bbo"] = 0
    summary.update(sync_all_macro(store, cfg=cfg))
    summary.update(compute_synthetic_gold_crosses(store, gold_symbol="GC_F", timeframes=("1h", "1d")))
    return summary
