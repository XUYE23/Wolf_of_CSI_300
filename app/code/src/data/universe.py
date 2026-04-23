"""HS300 universe construction and filters."""

from __future__ import annotations

import pandas as pd


def filter_tradeable(df: pd.DataFrame) -> pd.DataFrame:
    """Keep tradeable, non-ST rows with valid prices and volume."""
    work = df.copy()
    if "tradestatus" in work:
        work = work[work["tradestatus"].fillna(0).astype(int) == 1]
    if "is_st" in work:
        work = work[work["is_st"].fillna(0).astype(int) == 0]
    for col in ["close", "volume"]:
        if col in work:
            work = work[work[col].fillna(0) > 0]
    return work.reset_index(drop=True)


def build_universe(ohlcv: pd.DataFrame, membership: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build a daily universe from OHLCV and optional membership windows."""
    work = filter_tradeable(ohlcv)
    if membership is None or membership.empty:
        return work[["date", "stock_id"]].drop_duplicates().reset_index(drop=True)
    member = membership.copy()
    member["start_date"] = pd.to_datetime(member["start_date"])
    member["end_date"] = pd.to_datetime(member["end_date"])
    work["date"] = pd.to_datetime(work["date"])
    merged = work[["date", "stock_id"]].merge(member, on="stock_id", how="inner")
    return merged[(merged["date"] >= merged["start_date"]) & (merged["date"] <= merged["end_date"])][
        ["date", "stock_id"]
    ].drop_duplicates().reset_index(drop=True)
