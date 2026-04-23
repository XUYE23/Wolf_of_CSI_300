"""Market-state features."""

from __future__ import annotations

import pandas as pd


def compute_market_state(market: pd.DataFrame) -> pd.DataFrame:
    """Create broad market regime features."""
    work = market.sort_values("date").copy()
    work["date"] = pd.to_datetime(work["date"])
    if "index_close" not in work:
        work["index_close"] = 1.0
    work["index_ret_5"] = work["index_close"].pct_change(5).fillna(0)
    work["index_vol_20"] = work["index_close"].pct_change().rolling(20, min_periods=2).std().fillna(0)
    if "shibor" not in work:
        work["shibor"] = 0.0
    if "northbound_net" not in work:
        work["northbound_net"] = 0.0
    return work[["date", "index_ret_5", "index_vol_20", "shibor", "northbound_net"]].fillna(0)
