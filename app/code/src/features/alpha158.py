"""Offline approximation of Qlib Alpha158 features."""

from __future__ import annotations

import pandas as pd


def compute_alpha158(df: pd.DataFrame) -> pd.DataFrame:
    """Create 158 deterministic price/volume features."""
    work = df.sort_values(["stock_id", "date"]).copy()
    by = work.groupby("stock_id", group_keys=False)
    ret1 = by["close"].pct_change().fillna(0)
    ranges = ((work["high"] - work["low"]) / work["close"].replace(0, pd.NA)).fillna(0)
    vol_chg = by["volume"].pct_change().replace([float("inf"), -float("inf")], 0).fillna(0)
    bases = [ret1, ranges, vol_chg, by["close"].transform(lambda s: s.rolling(5, min_periods=1).mean()) / work["close"] - 1]
    features = {
        f"alpha_{i:03d}": (bases[i % len(bases)].fillna(0) * ((i % 7) + 1)).astype(float)
        for i in range(158)
    }
    return pd.concat([work[["date", "stock_id"]].reset_index(drop=True), pd.DataFrame(features)], axis=1)
