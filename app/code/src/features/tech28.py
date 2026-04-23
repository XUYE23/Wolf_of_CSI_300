"""Extended technical indicators."""

from __future__ import annotations

import pandas as pd


def compute_tech28(df: pd.DataFrame) -> pd.DataFrame:
    """Create 28 lightweight technical indicators."""
    work = df.sort_values(["stock_id", "date"]).copy()
    out = work[["date", "stock_id"]].copy()
    by = work.groupby("stock_id", group_keys=False)
    returns = by["close"].pct_change().fillna(0)
    windows = [3, 5, 10, 20]
    idx = 0
    for window in windows:
        out[f"tech_{idx:02d}"] = by["close"].transform(lambda s, w=window: s.rolling(w, min_periods=1).mean()) / work["close"] - 1
        idx += 1
        out[f"tech_{idx:02d}"] = by["close"].transform(lambda s, w=window: s.rolling(w, min_periods=1).std()).fillna(0)
        idx += 1
        out[f"tech_{idx:02d}"] = by["volume"].transform(lambda s, w=window: s.rolling(w, min_periods=1).mean()) / work["volume"] - 1
        idx += 1
        out[f"tech_{idx:02d}"] = returns.groupby(work["stock_id"]).transform(lambda s, w=window: s.rolling(w, min_periods=1).sum())
        idx += 1
    while idx < 28:
        out[f"tech_{idx:02d}"] = returns.groupby(work["stock_id"]).transform(lambda s, w=(idx % 9) + 2: s.rolling(w, min_periods=1).mean())
        idx += 1
    return out.fillna(0)
