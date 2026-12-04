"""Adaptive market regime classifier using Kaufman Efficiency Ratio and ATR ratio."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def detect_market_regime(closes: Sequence[float], atr_fast: float, atr_slow: float) -> dict[str, object]:
    """Classify market state into TRENDING, RANGING, COMPRESSION, or VOLATILITY_SHOCK."""
    if len(closes) < 21 or atr_slow <= 0:
        return {"regime": "UNKNOWN", "vol_ratio": 1.0, "efficiency": 0.0}

    arr = np.asarray(closes[-21:], dtype=float)
    vol_ratio = float(atr_fast) / float(atr_slow)
    net_move = abs(float(arr[-1] - arr[0]))
    total_path = float(np.sum(np.abs(np.diff(arr))))
    efficiency = (net_move / total_path) if total_path > 0 else 0.0

    if vol_ratio >= 1.75:
        regime = "VOLATILITY_SHOCK"
    elif vol_ratio <= 0.72:
        regime = "COMPRESSION"
    elif efficiency >= 0.42:
        regime = "TRENDING"
    else:
        regime = "RANGING"

    return {
        "regime": regime,
        "vol_ratio": round(vol_ratio, 3),
        "efficiency": round(efficiency, 3),
    }
