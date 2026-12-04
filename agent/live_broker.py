"""Real exchange execution adapter (Binance Spot / Testnet signed HMAC-SHA256) with safety gates."""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import requests

from ..config import SystemConfig
from .memory import CausalMemoryStore


BINANCE_REST_URLS = {
    "BINANCE_LIVE": "https://api.binance.com",
    "BINANCE_TESTNET": "https://testnet.binance.vision",
}


class LiveExecutionError(RuntimeError):
    """Raised when live exchange prerequisites, filters, or safety gates fail."""


@dataclass(frozen=True)
class BinanceSymbolFilters:
    symbol: str
    min_qty: float
    step_size: float
    tick_size: float
    min_notional: float


def _floor_step(value: float, step: float) -> float:
    if step <= 0:
        return value
    decimals = max(0, int(round(-math.log10(step)))) if step < 1.0 else 0
    units = math.floor((value + 1e-12) / step)
    return round(units * step, decimals)


def fetch_binance_symbol_filters(
    symbol: str = "PAXGUSDT",
    mode: str = "BINANCE_LIVE",
    timeout_sec: int = 10,
) -> BinanceSymbolFilters:
    """Fetch genuine exchange LOT_SIZE, PRICE_FILTER, and MIN_NOTIONAL rules from Binance."""
    base_url = BINANCE_REST_URLS.get(mode, BINANCE_REST_URLS["BINANCE_LIVE"])
    resp = requests.get(f"{base_url}/api/v3/exchangeInfo", params={"symbol": symbol}, timeout=timeout_sec)
    resp.raise_for_status()
    data = resp.json()
    symbols = data.get("symbols") or []
    if not symbols:
        raise LiveExecutionError(f"Symbol {symbol} absent from Binance exchangeInfo")
    filters = {f["filterType"]: f for f in symbols[0].get("filters", [])}
    lot = filters.get("LOT_SIZE", {})
    pf = filters.get("PRICE_FILTER", {})
    notional_f = filters.get("NOTIONAL") or filters.get("MIN_NOTIONAL") or {}
    return BinanceSymbolFilters(
        symbol=symbol,
        min_qty=float(lot.get("minQty", 0.0001)),
        step_size=float(lot.get("stepSize", 0.0001)),
        tick_size=float(pf.get("tickSize", 0.01)),
        min_notional=float(notional_f.get("minNotional", 5.0)),
    )


def quantize_order(qty: float, price: float, filters: BinanceSymbolFilters) -> tuple[float, float]:
    """Floor quantity & price strictly to exchange stepSize/tickSize and validate minQty/minNotional."""
    q_qty = _floor_step(float(qty), filters.step_size)
    q_px = _floor_step(float(price), filters.tick_size)
    if q_qty < filters.min_qty:
        raise LiveExecutionError(f"Quantized qty {q_qty} < minQty {filters.min_qty}")
    if q_qty * q_px < filters.min_notional:
        raise LiveExecutionError(
            f"Notional ${q_qty * q_px:.2f} < exchange minNotional ${filters.min_notional:.2f}"
        )
    return q_qty, q_px


def build_oco_params(
    symbol: str,
    exit_side: str,
    quantity: str,
    tp_price: str,
    sl_trigger: str,
    sl_limit: str,
    list_client_order_id: str,
) -> dict[str, Any]:
    """Build directional Binance Spot OCO parameters (SELL closes LONG; BUY closes SHORT)."""
    side_u = exit_side.upper()
    params: dict[str, Any] = {
        "symbol": symbol,
        "side": side_u,
        "quantity": quantity,
        "listClientOrderId": list_client_order_id[:36],
    }
    if side_u == "SELL":
        params.update(
            {
                "aboveType": "LIMIT_MAKER",
                "abovePrice": tp_price,
                "belowType": "STOP_LOSS_LIMIT",
                "belowStopPrice": sl_trigger,
                "belowPrice": sl_limit,
                "belowTimeInForce": "GTC",
            }
        )
    elif side_u == "BUY":
        params.update(
            {
                "aboveType": "STOP_LOSS_LIMIT",
                "aboveStopPrice": sl_trigger,
                "abovePrice": sl_limit,
                "aboveTimeInForce": "GTC",
                "belowType": "LIMIT_MAKER",
                "belowPrice": tp_price,
            }
        )
    else:
        raise ValueError(f"Sens OCO invalide : {exit_side}")
    return params


class BinanceExecutionAdapter:
    """Signed Binance Spot / Testnet execution client guarded by ForwardReadiness."""

    def __init__(self, cfg: SystemConfig | None = None, mode: str | None = None, market_type: str = "SPOT") -> None:
        self.cfg = cfg or SystemConfig()
        self.mode = (mode or os.environ.get("EXECUTION_MODE") or "PAPER").upper()
        self.market_type = market_type.upper()
        self.api_key = os.environ.get("BINANCE_API_KEY", "").strip()
        self.api_secret = os.environ.get("BINANCE_API_SECRET", "").strip()
        self.base_url = BINANCE_REST_URLS.get(self.mode, BINANCE_REST_URLS["BINANCE_LIVE"])

    def assert_supported_direction(self, side: str) -> None:
        """Block directional SHORT entry attempts when pointing at Binance Spot (/api/v3)."""
        if side.upper() == "SHORT" and self.market_type == "SPOT":
            raise ValueError(
                "SHORT non supporté sur Binance Spot (/api/v3). "
                "Utiliser uniquement LONG sur Spot, ou connecter un broker Forex micro-lots."
            )

    def status_report(self, symbol: str = "PAXGUSDT") -> dict[str, Any]:
        """Return real connection mode, API key presence, forward gate, and live exchange filters."""
        readiness = CausalMemoryStore(self.cfg.db_path).get_forward_readiness()
        keys_present = bool(self.api_key and self.api_secret)
        filters_dict: dict[str, Any] | None = None
        exchange_err: str | None = None
        try:
            flt = fetch_binance_symbol_filters(
                symbol,
                mode=self.mode if self.mode in BINANCE_REST_URLS else "BINANCE_LIVE",
                timeout_sec=self.cfg.request_timeout_sec,
            )
            filters_dict = {
                "symbol": flt.symbol,
                "min_qty": flt.min_qty,
                "step_size": flt.step_size,
                "tick_size": flt.tick_size,
                "min_notional_usd": flt.min_notional,
            }
        except Exception as exc:
            exchange_err = str(exc)

        return {
            "execution_mode": self.mode,
            "api_keys_configured": keys_present,
            "forward_readiness": readiness,
            "exchange_filters": filters_dict,
            "exchange_error": exchange_err,
        }

    def _signed_request(self, method: str, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.mode not in BINANCE_REST_URLS:
            raise LiveExecutionError(f"Execution mode is {self.mode}, not a Binance live/testnet mode")
        if not self.api_key or not self.api_secret:
            raise LiveExecutionError("BINANCE_API_KEY / BINANCE_API_SECRET not set in environment")
        payload = dict(params or {})
        payload["timestamp"] = int(time.time() * 1000)
        payload["recvWindow"] = 5000
        qs = urlencode(payload)
        sig = hmac.new(self.api_secret.encode("utf-8"), qs.encode("utf-8"), hashlib.sha256).hexdigest()
        url = f"{self.base_url}{path}?{qs}&signature={sig}"
        resp = requests.request(
            method,
            url,
            headers={"X-MBX-APIKEY": self.api_key},
            timeout=self.cfg.request_timeout_sec,
        )
        if not resp.ok:
            raise LiveExecutionError(f"Binance API {resp.status_code}: {resp.text[:240]}")
        return resp.json()

    def _assert_live_gate(self) -> None:
        if self.mode == "BINANCE_LIVE" and os.environ.get("ALLOW_UNVETTED_LIVE") != "1":
            readiness = CausalMemoryStore(self.cfg.db_path).get_forward_readiness()
            if not readiness["ready_for_real_capital"]:
                raise LiveExecutionError(
                    f"Forward gate blocked LIVE order: {readiness['closed_forward_trades']}/{readiness['min_trades_required']} trades, "
                    f"PF={readiness['profit_factor']}, Exp={readiness['expectancy_r']}R"
                )

    def get_account_balances(self) -> dict[str, float]:
        data = self._signed_request("GET", "/api/v3/account")
        return {
            b["asset"]: float(b["free"]) + float(b["locked"])
            for b in data.get("balances", [])
            if (float(b["free"]) + float(b["locked"])) > 0
        }

    def get_open_orders(self, symbol: str = "PAXGUSDT") -> list[dict[str, Any]]:
        return list(self._signed_request("GET", "/api/v3/openOrders", {"symbol": symbol}))

    def place_limit_order(
        self,
        symbol: str,
        side: str,
        qty: float,
        price: float,
        client_order_id: str,
    ) -> dict[str, Any]:
        self.assert_supported_direction(side)
        self._assert_live_gate()
        filters = fetch_binance_symbol_filters(symbol, mode=self.mode, timeout_sec=self.cfg.request_timeout_sec)
        q_qty, q_px = quantize_order(qty, price, filters)
        return self._signed_request(
            "POST",
            "/api/v3/order",
            {
                "symbol": symbol,
                "side": side.upper(),
                "type": "LIMIT",
                "timeInForce": "GTC",
                "quantity": f"{q_qty}",
                "price": f"{q_px}",
                "newClientOrderId": client_order_id[:36],
            },
        )

    def cancel_order(self, symbol: str, order_id: int) -> dict[str, Any]:
        return self._signed_request("DELETE", "/api/v3/order", {"symbol": symbol, "orderId": int(order_id)})

    def place_oco_exit(
        self,
        symbol: str,
        side: str,
        qty: float,
        take_profit_price: float,
        stop_price: float,
        stop_limit_price: float,
        list_client_order_id: str,
    ) -> dict[str, Any]:
        """Place real Binance Spot OCO exit (Take-Profit Limit + Stop-Loss Limit) after entry fill."""
        self._assert_live_gate()
        filters = fetch_binance_symbol_filters(symbol, mode=self.mode, timeout_sec=self.cfg.request_timeout_sec)
        q_qty, q_tp = quantize_order(qty, take_profit_price, filters)
        _, q_sl = quantize_order(qty, stop_price, filters)
        _, q_sl_lim = quantize_order(qty, stop_limit_price, filters)
        return self._signed_request(
            "POST",
            "/api/v3/orderList/oco",
            build_oco_params(
                symbol=symbol,
                exit_side=side,
                quantity=f"{q_qty}",
                tp_price=f"{q_tp}",
                sl_trigger=f"{q_sl}",
                sl_limit=f"{q_sl_lim}",
                list_client_order_id=list_client_order_id,
            ),
        )
