"""Market regime gate."""

from __future__ import annotations

import pandas as pd


def cash_buffer_from_regime(market_state: pd.DataFrame, base_cash: float = 0.02) -> float:
    """Increase cash when trend is negative or volatility is high."""
    if market_state.empty:
        return base_cash
    latest = market_state.sort_values("date").iloc[-1]
    buffer = base_cash
    if latest.get("index_ret_5", 0) < -0.03:
        buffer += 0.03
    if latest.get("index_vol_20", 0) > 0.03:
        buffer += 0.02
    return min(buffer, 0.15)
