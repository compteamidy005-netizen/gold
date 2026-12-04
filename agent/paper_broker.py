"""Persistent paper trading broker + counterfactual WAIT tracker backed by SQLite."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from .risk import evaluate_live_position_protection
from ..config import (
    SystemConfig,
    compute_price_pnl_usd,
    compute_updated_stop_loss,
    compute_weighted_r_multiple,
    detect_hit_partial_tp_stages,
    get_instrument_spec,
    price_decimals,
    resolve_partial_tp_tiers,
)
from ..data.store import Bar, MarketStore
from ..engine.quant_tools import compute_atr
from ..engine.simulator import (
    compute_overnight_swap,
    estimate_slippage_usd,
    estimate_spread_half_usd,
    should_trigger_time_stop,
)


def _instrument_costs(symbol: str, cfg: SystemConfig):
    """Return an ExecutionCostModel scaled to the symbol's native quote units."""
    spec = get_instrument_spec(symbol)
    if spec.asset_class != "FOREX":
        return cfg.costs
    from dataclasses import replace
    return replace(
        cfg.costs,
        base_half_spread_usd=spec.base_half_spread,
        base_slippage_usd=spec.base_slippage,
        commission_per_oz_round_trip=spec.commission_per_unit_usd,
        long_overnight_swap_per_oz_day=spec.long_swap_per_unit_day,
        short_overnight_swap_per_oz_day=spec.short_swap_per_unit_day,
    )

BROKER_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS paper_account (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    initial_equity_usd REAL NOT NULL,
    current_equity_usd REAL NOT NULL,
    peak_equity_usd REAL NOT NULL,
    daily_pnl_usd REAL NOT NULL DEFAULT 0.0,
    last_day_utc TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS paper_positions (
    episode_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    entry_ts INTEGER NOT NULL,
    entry_fill REAL NOT NULL,
    stop_loss REAL NOT NULL,
    initial_stop_loss REAL NOT NULL DEFAULT 0.0,
    take_profit REAL NOT NULL,
    size_oz REAL NOT NULL,
    atr_at_entry REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'OPEN',   -- OPEN | CLOSED
    mae_usd REAL NOT NULL DEFAULT 0.0,
    mfe_usd REAL NOT NULL DEFAULT 0.0,
    swap_usd REAL NOT NULL DEFAULT 0.0,
    last_checked_ts INTEGER NOT NULL,
    exit_ts INTEGER DEFAULT NULL,
    exit_fill REAL DEFAULT NULL,
    exit_reason TEXT DEFAULT NULL,
    net_pnl_usd REAL DEFAULT NULL,
    r_multiple REAL DEFAULT NULL,
    mae_atr REAL DEFAULT NULL,
    mfe_atr REAL DEFAULT NULL
);
"""


class PaperBroker:
    """Tracks live forward paper-trading equity, open positions, Bid/Ask fills, and closures."""

    def __init__(self, db_path: Path | str, cfg: SystemConfig | None = None, initial_equity: float | None = None) -> None:
        self.db_path = Path(db_path)
        self.cfg = cfg or SystemConfig()
        init_eq = float(self.cfg.initial_equity_usd if initial_equity is None else initial_equity)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(BROKER_SCHEMA_SQL)
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(paper_positions)").fetchall()}
            if "initial_stop_loss" not in cols:
                conn.execute("ALTER TABLE paper_positions ADD COLUMN initial_stop_loss REAL NOT NULL DEFAULT 0.0")
            if "partial_done" not in cols:
                conn.execute("ALTER TABLE paper_positions ADD COLUMN partial_done INTEGER NOT NULL DEFAULT 0")
            if "partial_pnl_usd" not in cols:
                conn.execute("ALTER TABLE paper_positions ADD COLUMN partial_pnl_usd REAL NOT NULL DEFAULT 0.0")
            if "initial_size_oz" not in cols:
                conn.execute("ALTER TABLE paper_positions ADD COLUMN initial_size_oz REAL NOT NULL DEFAULT 0.0")
            if "bars_held" not in cols:
                conn.execute("ALTER TABLE paper_positions ADD COLUMN bars_held INTEGER NOT NULL DEFAULT 0")
            if "partial_r_sum" not in cols:
                conn.execute("ALTER TABLE paper_positions ADD COLUMN partial_r_sum REAL NOT NULL DEFAULT 0.0")
            row = conn.execute("SELECT id FROM paper_account WHERE id = 1").fetchone()
            if not row:
                today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                conn.execute(
                    "INSERT INTO paper_account (id, initial_equity_usd, current_equity_usd, peak_equity_usd, daily_pnl_usd, last_day_utc) VALUES (1, ?, ?, ?, 0.0, ?)",
                    (init_eq, init_eq, init_eq, today),
                )

    def set_capital(self, equity_usd: float) -> dict[str, Any]:
        """Reset paper account capital cleanly when no open positions exist."""
        eq = float(equity_usd)
        if eq <= 0:
            raise ValueError("Capital must be strictly positive")
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self.connect() as conn:
            open_cnt = conn.execute("SELECT COUNT(*) AS c FROM paper_positions WHERE status = 'OPEN'").fetchone()["c"]
            if open_cnt > 0:
                raise RuntimeError("Cannot reset capital while positions are OPEN")
            conn.execute(
                """
                UPDATE paper_account
                SET initial_equity_usd = ?, current_equity_usd = ?, peak_equity_usd = ?, daily_pnl_usd = 0.0, last_day_utc = ?
                WHERE id = 1
                """,
                (eq, eq, eq, today),
            )
            return dict(conn.execute("SELECT * FROM paper_account WHERE id = 1").fetchone())

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def get_account_state(self, as_of_ts: int) -> dict[str, Any]:
        day_str = datetime.fromtimestamp(as_of_ts, tz=timezone.utc).strftime("%Y-%m-%d")
        with self.connect() as conn:
            acct = dict(conn.execute("SELECT * FROM paper_account WHERE id = 1").fetchone())
            if acct["last_day_utc"] != day_str:
                conn.execute(
                    "UPDATE paper_account SET daily_pnl_usd = 0.0, last_day_utc = ? WHERE id = 1",
                    (day_str,),
                )
                acct["daily_pnl_usd"] = 0.0
                acct["last_day_utc"] = day_str
            open_cnt = conn.execute("SELECT COUNT(*) AS c FROM paper_positions WHERE status = 'OPEN'").fetchone()["c"]
        acct["open_positions"] = int(open_cnt)
        return acct

    def open_position(
        self,
        episode_id: str,
        symbol: str,
        direction: str,
        entry_ts: int,
        mid_price: float,
        stop_loss: float,
        take_profit: float,
        size_oz: float,
        atr_at_entry: float,
        spread_usd: float,
    ) -> dict[str, Any]:
        costs = _instrument_costs(symbol, self.cfg)
        dec = price_decimals(symbol)
        half_sp = spread_usd / 2.0
        slip = costs.base_slippage_usd
        entry_fill = (mid_price + half_sp + slip) if direction == "LONG" else (mid_price - half_sp - slip)
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO paper_positions (
                    episode_id, symbol, direction, entry_ts, entry_fill, stop_loss, initial_stop_loss, take_profit,
                    size_oz, initial_size_oz, atr_at_entry, status, last_checked_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?)
                ON CONFLICT(episode_id) DO NOTHING
                """,
                (
                    episode_id, symbol, direction, int(entry_ts), float(entry_fill),
                    float(stop_loss), float(stop_loss), float(take_profit), float(size_oz), float(size_oz), float(atr_at_entry), int(entry_ts),
                ),
            )
        return {"episode_id": episode_id, "entry_fill": round(entry_fill, dec), "size_oz": size_oz}

    def place_pending_order(
        self,
        episode_id: str,
        symbol: str,
        direction: str,
        created_ts: int,
        limit_price: float,
        stop_loss: float,
        take_profit: float,
        size_oz: float,
        atr_at_entry: float,
        ttl_sec: int = 28_800,
    ) -> dict[str, Any]:
        """Register a resting LIMIT order (status='PENDING') with automatic expiry & OCO protection."""
        expires_ts = int(created_ts) + int(ttl_sec)
        dec = price_decimals(symbol)
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO paper_positions (
                    episode_id, symbol, direction, entry_ts, entry_fill, stop_loss, initial_stop_loss, take_profit,
                    size_oz, atr_at_entry, status, last_checked_ts, exit_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)
                ON CONFLICT(episode_id) DO NOTHING
                """,
                (
                    episode_id, symbol, direction, int(created_ts), float(limit_price),
                    float(stop_loss), float(stop_loss), float(take_profit), float(size_oz), float(atr_at_entry),
                    int(created_ts), expires_ts,
                ),
            )
        return {"episode_id": episode_id, "status": "PENDING", "limit_price": round(limit_price, dec), "size_oz": size_oz, "expires_ts": expires_ts}

    def check_live_pending_fills(self, symbol: str, bid_price: float, ask_price: float, now_ts: int) -> list[dict[str, Any]]:
        """Trigger resting PENDING limit orders immediately when live WS Bid/Ask reaches limit price."""
        if bid_price <= 0 or ask_price <= 0:
            return []
        filled: list[dict[str, Any]] = []
        with self.connect() as conn:
            open_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM paper_positions WHERE status = 'OPEN'").fetchone()["c"])
            pend_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM paper_positions WHERE status = 'PENDING' AND symbol = ? ORDER BY entry_ts ASC",
                    (symbol,),
                ).fetchall()
            ]
            for pos in pend_rows:
                exp = pos.get("exit_ts")
                if exp is not None and int(now_ts) >= int(exp):
                    conn.execute("UPDATE paper_positions SET status = 'CANCELLED', exit_reason = 'EXPIRED' WHERE episode_id = ?", (pos["episode_id"],))
                    continue
                if open_cnt >= self.cfg.risk.max_open_positions:
                    continue
                lim = float(pos["entry_fill"])
                direction = str(pos["direction"])
                hit = (direction == "LONG" and ask_price <= lim) or (direction == "SHORT" and bid_price >= lim)
                if hit:
                    actual_fill = ask_price if direction == "LONG" else bid_price
                    conn.execute(
                        "UPDATE paper_positions SET status = 'OPEN', entry_ts = ?, entry_fill = ?, initial_size_oz = size_oz, last_checked_ts = ?, exit_ts = NULL WHERE episode_id = ?",
                        (int(now_ts), float(actual_fill), int(now_ts), pos["episode_id"]),
                    )
                    conn.execute(
                        "UPDATE paper_positions SET status = 'CANCELLED', exit_reason = 'OCO_OTHER_FILLED' WHERE status = 'PENDING' AND symbol = ? AND episode_id != ?",
                        (symbol, pos["episode_id"]),
                    )
                    open_cnt += 1
                    filled.append({"episode_id": pos["episode_id"], "direction": direction, "entry_fill": round(actual_fill, price_decimals(symbol)), "size_oz": float(pos["size_oz"])})
                    break
        return filled

    def check_closures_and_waits(
        self,
        store: MarketStore,
        symbol: str,
        max_ts_utc: int | None = None,
        bars_15m_override: Sequence[Bar] | None = None,
    ) -> dict[str, Any]:
        """Evaluate PENDING limit fills, OPEN positions, and matured WAIT_PENDING episodes against real closed 15m bars."""
        bars_15m = list(bars_15m_override) if bars_15m_override is not None else store.load_bars(symbol, "15m")
        if max_ts_utc is not None:
            bars_15m = [b for b in bars_15m if b.ts_utc <= int(max_ts_utc)]
        if not bars_15m:
            return {"closed_trades": [], "matured_waits": [], "filled_pending": []}

        spec = get_instrument_spec(symbol)
        costs = _instrument_costs(symbol, self.cfg)
        dec = spec.price_decimals
        latest_close_ts = bars_15m[-1].ts_utc + 900
        atr_now = compute_atr(bars_15m[-30:], 14) or (20.0 * spec.pip_size)

        closed_trades: list[dict[str, Any]] = []
        filled_pending: list[dict[str, Any]] = []
        with self.connect() as conn:
            open_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM paper_positions WHERE status = 'OPEN'").fetchone()["c"])
            pend_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM paper_positions WHERE status = 'PENDING' AND symbol = ? ORDER BY entry_ts ASC",
                    (symbol,),
                ).fetchall()
            ]
            for pos in pend_rows:
                lim = float(pos["entry_fill"])
                direction = str(pos["direction"])
                atr_ent = float(pos["atr_at_entry"]) or atr_now
                last_chk = int(pos["last_checked_ts"])
                exp_ts = pos.get("exit_ts")
                relevant = [b for b in bars_15m if b.ts_utc >= last_chk]
                for b in relevant:
                    last_chk = b.ts_utc + 900
                    if exp_ts is not None and b.ts_utc >= int(exp_ts):
                        conn.execute(
                            "UPDATE paper_positions SET status = 'CANCELLED', last_checked_ts = ?, exit_reason = 'EXPIRED' WHERE episode_id = ?",
                            (last_chk, pos["episode_id"]),
                        )
                        break
                    half_sp = estimate_spread_half_usd(b.ts_utc, b, atr_ent, costs)
                    if direction == "LONG" and (b.low + half_sp) <= lim:
                        if open_cnt >= self.cfg.risk.max_open_positions:
                            continue
                        fill_px = min(lim, b.open + half_sp)
                    elif direction == "SHORT" and (b.high - half_sp) >= lim:
                        if open_cnt >= self.cfg.risk.max_open_positions:
                            continue
                        fill_px = max(lim, b.open - half_sp)
                    else:
                        continue
                    conn.execute(
                        "UPDATE paper_positions SET status = 'OPEN', entry_ts = ?, entry_fill = ?, initial_size_oz = size_oz, last_checked_ts = ?, exit_ts = NULL WHERE episode_id = ?",
                        (b.ts_utc, float(fill_px), last_chk, pos["episode_id"]),
                    )
                    conn.execute(
                        "UPDATE paper_positions SET status = 'CANCELLED', exit_reason = 'OCO_OTHER_FILLED' WHERE status = 'PENDING' AND symbol = ? AND episode_id != ?",
                        (symbol, pos["episode_id"]),
                    )
                    open_cnt += 1
                    filled_pending.append({"episode_id": pos["episode_id"], "direction": direction, "entry_fill": round(fill_px, dec)})
                    break
                else:
                    if relevant:
                        conn.execute("UPDATE paper_positions SET last_checked_ts = ? WHERE episode_id = ?", (last_chk, pos["episode_id"]))

            open_rows = [dict(r) for r in conn.execute("SELECT * FROM paper_positions WHERE status = 'OPEN' AND symbol = ?", (symbol,)).fetchall()]

            for pos in open_rows:
                mae = float(pos["mae_usd"])
                mfe = float(pos["mfe_usd"])
                swap = float(pos["swap_usd"])
                last_chk = int(pos["last_checked_ts"])
                entry_fill = float(pos["entry_fill"])
                sl = float(pos["stop_loss"])
                init_sl = float(pos["initial_stop_loss"] or sl)
                init_risk = abs(entry_fill - init_sl)
                tp = float(pos["take_profit"])
                size_oz = float(pos["size_oz"])
                init_size_oz = float(pos.get("initial_size_oz") or size_oz)
                partial_done = int(pos.get("partial_done") or 0)
                partial_pnl_acc = float(pos.get("partial_pnl_usd") or 0.0)
                partial_r_acc = float(pos.get("partial_r_sum") or 0.0)
                bars_held = int(pos.get("bars_held") or 0)
                atr_ent = float(pos["atr_at_entry"]) or atr_now
                direction = str(pos["direction"])
                strat = self.cfg.strategy
                pt_tiers = resolve_partial_tp_tiers(strat)

                def _cross_rate_at(ts_q: int) -> float | None:
                    if spec.quote_in_usd or spec.base_is_usd:
                        return None
                    clean_s = symbol.replace("/", "").replace("_", "").upper()
                    if clean_s.endswith("GBP"):
                        gbp_b = store.load_bars("GBPUSD", "15m", end_ts=ts_q, limit=1) or store.load_bars("GBPUSD", "1h", end_ts=ts_q, limit=1)
                        if gbp_b and gbp_b[-1].close > 0:
                            return float(gbp_b[-1].close)
                    elif clean_s.endswith("JPY"):
                        jpy_bars = store.load_bars("USDJPY", "15m", end_ts=ts_q, limit=1) or store.load_bars("USDJPY", "1h", end_ts=ts_q, limit=1)
                        if jpy_bars and jpy_bars[-1].close > 0:
                            return 1.0 / float(jpy_bars[-1].close)
                    return None

                def _apply_partials(fav_exec: float) -> None:
                    nonlocal sl, size_oz, partial_done, partial_pnl_acc, partial_r_acc
                    fills, partial_done, size_oz, sl = detect_hit_partial_tp_stages(
                        direction, entry_fill, init_risk, fav_exec, init_size_oz, size_oz, sl, partial_done, pt_tiers
                    )
                    for ptp, psz, stg_r in fills:
                        q_p = _cross_rate_at(last_chk)
                        pgross = compute_price_pnl_usd(symbol, direction, entry_fill, ptp, psz, quote_usd_rate=q_p)
                        pnet = pgross - (costs.commission_per_oz_round_trip * psz)
                        partial_pnl_acc += pnet
                        partial_r_acc += (psz / init_size_oz) * stg_r if init_size_oz > 0 else 0.0
                        acct_p = conn.execute("SELECT current_equity_usd, peak_equity_usd, daily_pnl_usd, last_day_utc FROM paper_account WHERE id = 1").fetchone()
                        pday = datetime.fromtimestamp(last_chk, tz=timezone.utc).strftime("%Y-%m-%d")
                        pbase = float(acct_p["daily_pnl_usd"]) if acct_p["last_day_utc"] == pday else 0.0
                        pnew_eq = float(acct_p["current_equity_usd"]) + pnet
                        conn.execute(
                            "UPDATE paper_account SET current_equity_usd = ?, peak_equity_usd = ?, daily_pnl_usd = ?, last_day_utc = ? WHERE id = 1",
                            (pnew_eq, max(float(acct_p["peak_equity_usd"]), pnew_eq), pbase + pnet, pday),
                        )

                relevant = [b for b in bars_15m if b.ts_utc >= last_chk]
                closed_now = False
                for b in relevant:
                    bars_held += 1
                    half_sp = estimate_spread_half_usd(b.ts_utc, b, atr_ent, costs)
                    slip = estimate_slippage_usd(b, atr_ent, costs)
                    swap += compute_overnight_swap(direction, size_oz, b.ts_utc, costs)
                    last_chk = b.ts_utc + 900
                    be_buf = max(0.10 * atr_ent, 2.0 * half_sp)

                    if direction == "LONG":
                        bid_lo = b.low - half_sp
                        bid_hi = b.high - half_sp
                        mae = max(mae, max(0.0, entry_fill - bid_lo))
                        mfe = max(mfe, max(0.0, bid_hi - entry_fill))
                        if bid_lo <= sl:
                            exit_fill = min(b.open - half_sp, sl) - slip
                            reason = "STOP_LOSS"
                        elif bid_hi >= tp:
                            exit_fill = tp
                            reason = "TAKE_PROFIT"
                        else:
                            _apply_partials(bid_hi)
                            unr_r = ((b.close - half_sp) - entry_fill) / init_risk if init_risk > 0 else 0.0
                            if partial_done == 0 and strat.time_stop_bars > 0 and should_trigger_time_stop(bars_held, unr_r, strat.time_stop_bars, strat.time_stop_band_r):
                                exit_fill = b.close - half_sp
                                reason = "TIME_STOP"
                            else:
                                sl = compute_updated_stop_loss(
                                    "LONG",
                                    entry_fill,
                                    sl,
                                    init_risk,
                                    b.close - half_sp,
                                    be_buf,
                                    self.cfg.trailing,
                                )
                                continue
                    else:
                        ask_hi = b.high + half_sp
                        ask_lo = b.low + half_sp
                        mae = max(mae, max(0.0, ask_hi - entry_fill))
                        mfe = max(mfe, max(0.0, entry_fill - ask_lo))
                        if ask_hi >= sl:
                            exit_fill = max(b.open + half_sp, sl) + slip
                            reason = "STOP_LOSS"
                        elif ask_lo <= tp:
                            exit_fill = tp
                            reason = "TAKE_PROFIT"
                        else:
                            _apply_partials(ask_lo)
                            unr_r = (entry_fill - (b.close + half_sp)) / init_risk if init_risk > 0 else 0.0
                            if partial_done == 0 and strat.time_stop_bars > 0 and should_trigger_time_stop(bars_held, unr_r, strat.time_stop_bars, strat.time_stop_band_r):
                                exit_fill = b.close + half_sp
                                reason = "TIME_STOP"
                            else:
                                sl = compute_updated_stop_loss(
                                    "SHORT",
                                    entry_fill,
                                    sl,
                                    init_risk,
                                    b.close + half_sp,
                                    be_buf,
                                    self.cfg.trailing,
                                )
                                continue

                    raw_diff = (exit_fill - entry_fill) if direction == "LONG" else (entry_fill - exit_fill)
                    q_usd = _cross_rate_at(last_chk)
                    gross_usd = compute_price_pnl_usd(symbol, direction, entry_fill, exit_fill, size_oz, quote_usd_rate=q_usd)
                    comm = costs.commission_per_oz_round_trip * size_oz
                    rem_net = gross_usd - comm + swap
                    total_net = rem_net + partial_pnl_acc
                    r_mult = compute_weighted_r_multiple(
                        partial_r_acc, partial_done, pt_tiers, init_size_oz, size_oz, raw_diff, init_risk
                    )
                    mae_atr = mae / atr_ent
                    mfe_atr = mfe / atr_ent

                    conn.execute(
                        """
                        UPDATE paper_positions SET
                            status = 'CLOSED', stop_loss = ?, size_oz = ?, initial_size_oz = ?,
                            partial_done = ?, partial_pnl_usd = ?, partial_r_sum = ?, bars_held = ?,
                            mae_usd = ?, mfe_usd = ?, swap_usd = ?,
                            last_checked_ts = ?, exit_ts = ?, exit_fill = ?, exit_reason = ?,
                            net_pnl_usd = ?, r_multiple = ?, mae_atr = ?, mfe_atr = ?
                        WHERE episode_id = ?
                        """,
                        (
                            sl, size_oz, init_size_oz,
                            partial_done, partial_pnl_acc, partial_r_acc, bars_held,
                            mae, mfe, swap, last_chk, last_chk, exit_fill, reason,
                            total_net, r_mult, mae_atr, mfe_atr, pos["episode_id"],
                        ),
                    )
                    # Update equity with strict UTC day-boundary reset before accumulating remainder net PnL
                    acct = conn.execute("SELECT current_equity_usd, peak_equity_usd, daily_pnl_usd, last_day_utc FROM paper_account WHERE id = 1").fetchone()
                    exit_day_utc = datetime.fromtimestamp(last_chk, tz=timezone.utc).strftime("%Y-%m-%d")
                    base_daily = float(acct["daily_pnl_usd"]) if acct["last_day_utc"] == exit_day_utc else 0.0
                    new_eq = float(acct["current_equity_usd"]) + rem_net
                    new_peak = max(float(acct["peak_equity_usd"]), new_eq)
                    new_daily = base_daily + rem_net
                    conn.execute(
                        "UPDATE paper_account SET current_equity_usd = ?, peak_equity_usd = ?, daily_pnl_usd = ?, last_day_utc = ? WHERE id = 1",
                        (new_eq, new_peak, new_daily, exit_day_utc),
                    )
                    closed_trades.append(
                        {
                            "episode_id": pos["episode_id"],
                            "direction": direction,
                            "entry_fill": round(entry_fill, dec),
                            "exit_fill": round(exit_fill, dec),
                            "exit_reason": reason,
                            "net_pnl_usd": round(total_net, 4),
                            "r_multiple": round(r_mult, 3),
                            "mae_atr": round(mae_atr, 3),
                            "mfe_atr": round(mfe_atr, 3),
                        }
                    )
                    closed_now = True
                    break

                if not closed_now:
                    conn.execute(
                        """
                        UPDATE paper_positions SET
                            stop_loss = ?, size_oz = ?, initial_size_oz = ?,
                            partial_done = ?, partial_pnl_usd = ?, partial_r_sum = ?, bars_held = ?,
                            mae_usd = ?, mfe_usd = ?, swap_usd = ?, last_checked_ts = ?
                        WHERE episode_id = ?
                        """,
                        (
                            sl, size_oz, init_size_oz,
                            partial_done, partial_pnl_acc, partial_r_acc, bars_held,
                            mae, mfe, swap, last_chk, pos["episode_id"],
                        ),
                    )

            # Check matured WAIT_PENDING episodes (4 hours = 14400s elapsed)
            matured_waits: list[dict[str, Any]] = []
            has_ep = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='episodes'").fetchone()
            if has_ep:
                waits = conn.execute(
                    "SELECT episode_id, ts_utc, context_json FROM episodes WHERE outcome_status = 'WAIT_PENDING' AND symbol = ? AND ts_utc + 14400 <= ?",
                    (symbol, latest_close_ts),
                ).fetchall()
                for w in waits:
                    w_ts = int(w["ts_utc"])
                    win_bars = [b for b in bars_15m if w_ts <= b.ts_utc < w_ts + 14400]
                    if not win_bars:
                        continue
                    ref = win_bars[0].open
                    ctx_atr = None
                    try:
                        import json as _json
                        ctx_obj = _json.loads(w["context_json"])
                        ctx_atr = float(ctx_obj.get("structure", {}).get("sweep_mss", {}).get("atr_15m") or 0.0)
                    except Exception:
                        ctx_atr = None
                    atr_ref = ctx_atr if (ctx_atr and ctx_atr > 0) else atr_now
                    up_atr = max(0.0, max(b.high for b in win_bars) - ref) / atr_ref
                    dn_atr = max(0.0, ref - min(b.low for b in win_bars)) / atr_ref
                    matured_waits.append(
                        {
                            "episode_id": w["episode_id"],
                            "ts_utc": w_ts,
                            "atr_at_decision": round(atr_ref, 3),
                            "up_atr_4h": round(up_atr, 3),
                            "down_atr_4h": round(dn_atr, 3),
                        }
                    )

        return {"closed_trades": closed_trades, "matured_waits": matured_waits, "filled_pending": filled_pending}

    def apply_live_protection(
        self,
        store: MarketStore,
        symbol: str,
        current_price: float,
        current_spread: float,
        cal_status: str = "CLEAR",
        recent_surprises: list[dict[str, Any]] | None = None,
        as_of_ts: int | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate live spread & adverse high-impact news surprises on open positions and protect or exit atomically."""
        if current_price <= 0:
            return []
        spec = get_instrument_spec(symbol)
        dec = price_decimals(symbol)
        costs = _instrument_costs(symbol, self.cfg)
        now_ts = int(as_of_ts or datetime.now(timezone.utc).timestamp())
        events: list[dict[str, Any]] = []

        def _cross_rate() -> float | None:
            if spec.quote_in_usd or spec.base_is_usd:
                return None
            clean_s = symbol.replace("/", "").replace("_", "").upper()
            if clean_s.endswith("GBP"):
                gb = store.load_bars("GBPUSD", "15m", end_ts=now_ts, limit=1) or store.load_bars("GBPUSD", "1h", end_ts=now_ts, limit=1)
                return float(gb[-1].close) if gb and gb[-1].close > 0 else None
            if clean_s.endswith("JPY"):
                jb = store.load_bars("USDJPY", "15m", end_ts=now_ts, limit=1) or store.load_bars("USDJPY", "1h", end_ts=now_ts, limit=1)
                return (1.0 / float(jb[-1].close)) if jb and jb[-1].close > 0 else None
            return None

        with self.connect() as conn:
            open_rows = [dict(r) for r in conn.execute("SELECT * FROM paper_positions WHERE status = 'OPEN' AND symbol = ?", (symbol,)).fetchall()]
            for pos in open_rows:
                direction = str(pos["direction"])
                entry_fill = float(pos["entry_fill"])
                sl = float(pos["stop_loss"])
                init_sl = float(pos.get("initial_stop_loss") or sl)
                prot = evaluate_live_position_protection(
                    symbol=symbol,
                    direction=direction,
                    entry_fill=entry_fill,
                    current_price=current_price,
                    current_sl=sl,
                    initial_stop_loss=init_sl,
                    current_spread=current_spread,
                    cal_status=cal_status,
                    recent_surprises=recent_surprises,
                    as_of_ts=now_ts,
                )
                act = prot["action"]
                if act == "TIGHTEN_SL":
                    conn.execute("UPDATE paper_positions SET stop_loss = ? WHERE episode_id = ?", (float(prot["new_sl"]), pos["episode_id"]))
                    events.append({"episode_id": pos["episode_id"], "symbol": symbol, **prot})
                elif act == "CLOSE_NOW":
                    half_sp = max(0.0, float(current_spread)) * 0.5
                    exit_fill = round((current_price - half_sp) if direction == "LONG" else (current_price + half_sp), dec)
                    size_oz = float(pos["size_oz"])
                    init_size_oz = float(pos.get("initial_size_oz") or size_oz)
                    partial_done = int(pos.get("partial_done") or 0)
                    partial_pnl_acc = float(pos.get("partial_pnl_usd") or 0.0)
                    partial_r_acc = float(pos.get("partial_r_sum") or 0.0)
                    swap = float(pos.get("swap_usd") or 0.0)
                    mae = float(pos.get("mae_usd") or 0.0)
                    mfe = float(pos.get("mfe_usd") or 0.0)
                    atr_ent = float(pos.get("atr_at_entry") or (20.0 * spec.pip_size))
                    init_risk = abs(entry_fill - init_sl)
                    q_usd = _cross_rate()
                    gross_usd = compute_price_pnl_usd(symbol, direction, entry_fill, exit_fill, size_oz, quote_usd_rate=q_usd)
                    comm = costs.commission_per_oz_round_trip * size_oz
                    rem_net = gross_usd - comm + swap
                    total_net = rem_net + partial_pnl_acc
                    raw_diff = (exit_fill - entry_fill) if direction == "LONG" else (entry_fill - exit_fill)
                    r_mult = compute_weighted_r_multiple(
                        partial_r_acc,
                        partial_done,
                        resolve_partial_tp_tiers(self.cfg.strategy),
                        init_size_oz,
                        size_oz,
                        raw_diff,
                        init_risk,
                    )
                    conn.execute(
                        """
                        UPDATE paper_positions SET
                            status = 'CLOSED', exit_ts = ?, exit_fill = ?, exit_reason = ?,
                            net_pnl_usd = ?, r_multiple = ?, mae_atr = ?, mfe_atr = ?, last_checked_ts = ?
                        WHERE episode_id = ?
                        """,
                        (
                            now_ts,
                            exit_fill,
                            str(prot["reason"]),
                            total_net,
                            r_mult,
                            mae / atr_ent,
                            mfe / atr_ent,
                            now_ts,
                            pos["episode_id"],
                        ),
                    )
                    acct = conn.execute("SELECT current_equity_usd, peak_equity_usd, daily_pnl_usd, last_day_utc FROM paper_account WHERE id = 1").fetchone()
                    exit_day_utc = datetime.fromtimestamp(now_ts, tz=timezone.utc).strftime("%Y-%m-%d")
                    base_daily = float(acct["daily_pnl_usd"]) if acct["last_day_utc"] == exit_day_utc else 0.0
                    new_eq = float(acct["current_equity_usd"]) + rem_net
                    conn.execute(
                        "UPDATE paper_account SET current_equity_usd = ?, peak_equity_usd = ?, daily_pnl_usd = ?, last_day_utc = ? WHERE id = 1",
                        (new_eq, max(float(acct["peak_equity_usd"]), new_eq), base_daily + rem_net, exit_day_utc),
                    )
                    events.append(
                        {
                            "episode_id": pos["episode_id"],
                            "symbol": symbol,
                            "exit_fill": exit_fill,
                            "net_pnl_usd": round(total_net, 4),
                            "r_multiple": round(r_mult, 3),
                            **prot,
                        }
                    )
        return events
