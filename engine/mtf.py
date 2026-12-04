"""Strict causal multi-timeframe bar builder (zero look-ahead bias across 5m/15m/1H/4H/1D/1W)."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Sequence

from ..data.store import Bar

TF_DURATIONS: dict[str, int] = {
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
    "1w": 604800,
}


def align_bucket_start(ts_utc: int, timeframe: str) -> int:
    """Return UTC bucket start timestamp for timeframe (Monday 00:00 UTC for 1w)."""
    if timeframe == "1w":
        dt = datetime.fromtimestamp(ts_utc, tz=timezone.utc)
        monday = dt.replace(hour=0, minute=0, second=0, microsecond=0)
        # weekday(): Monday=0 .. Sunday=6
        return int(monday.timestamp()) - dt.weekday() * 86400
    dur = TF_DURATIONS[timeframe]
    return int(ts_utc) - (int(ts_utc) % dur)


def aggregate_bars(bars: Sequence[Bar], target_tf: str) -> list[Bar]:
    """Aggregate lower-timeframe bars into target_tf without future leakage."""
    if not bars:
        return []
    buckets: dict[int, list[Bar]] = {}
    for b in sorted(bars, key=lambda x: x.ts_utc):
        b_start = align_bucket_start(b.ts_utc, target_tf)
        buckets.setdefault(b_start, []).append(b)

    out: list[Bar] = []
    sym = bars[0].symbol
    src = f"agg:{bars[0].timeframe}->{target_tf}"
    for b_start in sorted(buckets):
        grp = buckets[b_start]
        out.append(
            Bar(
                symbol=sym,
                timeframe=target_tf,
                ts_utc=b_start,
                open=grp[0].open,
                high=max(x.high for x in grp),
                low=min(x.low for x in grp),
                close=grp[-1].close,
                volume=sum(x.volume for x in grp),
                taker_buy_volume=sum(x.taker_buy_volume for x in grp),
                trade_count=sum(x.trade_count for x in grp),
                source=src,
            )
        )
    return out


@dataclass(frozen=True)
class MultiTimeframeSnapshot:
    """Exact causal market snapshot as of `as_of_ts` (no future bar/tick data)."""

    symbol: str
    as_of_ts: int
    bars_5m: list[Bar]
    bars_15m: list[Bar]
    bars_1h: list[Bar]
    bars_4h: list[Bar]
    bars_1d: list[Bar]
    bars_1w: list[Bar]
    forming_1h: Bar | None
    forming_4h: Bar | None
    forming_1d: Bar | None


class CausalMTFBuilder:
    """Builds strictly causal 5m/15m/1H/4H/1D/1W views at any historical or live timestamp."""

    def __init__(
        self,
        symbol: str,
        bars_15m: Sequence[Bar],
        bars_5m: Sequence[Bar] = (),
        bars_1h_fallback: Sequence[Bar] = (),
        bars_1d_fallback: Sequence[Bar] = (),
    ) -> None:
        self.symbol = symbol
        self.bars_5m = sorted(bars_5m, key=lambda x: x.ts_utc)
        self.bars_15m = sorted(bars_15m, key=lambda x: x.ts_utc)
        # Prefer aggregating from 15m where available; use fallback only for older history before 15m start
        first_15m = self.bars_15m[0].ts_utc if self.bars_15m else 10**12
        agg_1h = aggregate_bars(self.bars_15m, "1h")
        old_1h = [b for b in bars_1h_fallback if b.ts_utc + 3600 <= first_15m]
        self.bars_1h = sorted(old_1h + agg_1h, key=lambda x: x.ts_utc)

        first_1h = self.bars_1h[0].ts_utc if self.bars_1h else 10**12
        agg_4h = aggregate_bars(self.bars_1h, "4h")
        self.bars_4h = sorted(agg_4h, key=lambda x: x.ts_utc)

        agg_1d = aggregate_bars(self.bars_1h, "1d")
        old_1d = [b for b in bars_1d_fallback if b.ts_utc + 86400 <= first_1h]
        self.bars_1d = sorted(old_1d + agg_1d, key=lambda x: x.ts_utc)
        self.bars_1w = aggregate_bars(self.bars_1d, "1w")

        # Precompute bar close timestamps for O(log N) causal slicing
        self._closes = {
            "5m": [b.ts_utc + 300 for b in self.bars_5m],
            "15m": [b.ts_utc + 900 for b in self.bars_15m],
            "1h": [b.ts_utc + 3600 for b in self.bars_1h],
            "4h": [b.ts_utc + 14400 for b in self.bars_4h],
            "1d": [b.ts_utc + 86400 for b in self.bars_1d],
            "1w": [b.ts_utc + 604800 for b in self.bars_1w],
        }

    def _closed_until(self, bars: Sequence[Bar], tf: str, as_of_ts: int, limit: int) -> list[Bar]:
        idx = bisect_right(self._closes[tf], as_of_ts)
        start = max(0, idx - limit)
        return list(bars[start:idx])

    def _synthesize_forming(self, closed_base: Sequence[Bar], target_tf: str, as_of_ts: int) -> Bar | None:
        if not closed_base:
            return None
        bucket_start = align_bucket_start(as_of_ts, target_tf)
        dur = TF_DURATIONS[target_tf]
        # If exact boundary just closed, nothing forming yet
        if bucket_start == as_of_ts:
            return None
        # Also if previous bucket isn't closed yet shouldn't happen since bucket_start < as_of_ts < bucket_start + dur
        in_bucket = [b for b in closed_base if bucket_start <= b.ts_utc < bucket_start + dur]
        if not in_bucket:
            return None
        return Bar(
            symbol=self.symbol,
            timeframe=f"{target_tf}_forming",
            ts_utc=bucket_start,
            open=in_bucket[0].open,
            high=max(x.high for x in in_bucket),
            low=min(x.low for x in in_bucket),
            close=in_bucket[-1].close,
            volume=sum(x.volume for x in in_bucket),
            taker_buy_volume=sum(x.taker_buy_volume for x in in_bucket),
            trade_count=sum(x.trade_count for x in in_bucket),
            source="causal_forming",
        )

    def snapshot(self, as_of_ts: int, lookback: int = 120) -> MultiTimeframeSnapshot:
        """Return strictly causal snapshot as of `as_of_ts`."""
        c5 = self._closed_until(self.bars_5m, "5m", as_of_ts, lookback)
        c15 = self._closed_until(self.bars_15m, "15m", as_of_ts, lookback)
        c1h = self._closed_until(self.bars_1h, "1h", as_of_ts, lookback)
        c4h = self._closed_until(self.bars_4h, "4h", as_of_ts, lookback)
        c1d = self._closed_until(self.bars_1d, "1d", as_of_ts, lookback)
        c1w = self._closed_until(self.bars_1w, "1w", as_of_ts, lookback)

        # Forming higher-TF bars are built ONLY from closed base bars <= as_of_ts
        base_for_forming = c15 if c15 else c5
        return MultiTimeframeSnapshot(
            symbol=self.symbol,
            as_of_ts=int(as_of_ts),
            bars_5m=c5,
            bars_15m=c15,
            bars_1h=c1h,
            bars_4h=c4h,
            bars_1d=c1d,
            bars_1w=c1w,
            forming_1h=self._synthesize_forming(base_for_forming, "1h", as_of_ts),
            forming_4h=self._synthesize_forming(base_for_forming, "4h", as_of_ts),
            forming_1d=self._synthesize_forming(base_for_forming, "1d", as_of_ts),
        )
