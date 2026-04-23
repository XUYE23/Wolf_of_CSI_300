"""Minimal fundamental features with publish-date alignment."""

from __future__ import annotations

import pandas as pd


def align_fundamentals(dates: pd.DataFrame, fundamentals: pd.DataFrame) -> pd.DataFrame:
    """As-of join fundamentals by publish_date for each stock."""
    left = dates[["date", "stock_id"]].copy()
    left["date"] = pd.to_datetime(left["date"])
    right = fundamentals.copy()
    right["publish_date"] = pd.to_datetime(right["publish_date"])
    frames = []
    for stock_id, part in left.groupby("stock_id", sort=False):
        f = right[right["stock_id"] == stock_id].sort_values("publish_date")
        merged = pd.merge_asof(part.sort_values("date"), f, left_on="date", right_on="publish_date", direction="backward")
        merged["stock_id"] = stock_id
        frames.append(merged)
    out = pd.concat(frames, ignore_index=True) if frames else left
    for col in ["pe", "pb", "roe", "revenue_yoy"]:
        if col not in out:
            out[col] = 0.0
    return out[["date", "stock_id", "pe", "pb", "roe", "revenue_yoy"]].fillna(0)
