"""Trading calendar helpers."""

from __future__ import annotations

import pandas as pd


def make_trading_calendar(start: str, end: str, holidays: set[str] | None = None) -> pd.DatetimeIndex:
    """Build a business-day calendar excluding optional holiday dates."""
    days = pd.date_range(start, end, freq="B")
    if holidays:
        holiday_idx = pd.to_datetime(sorted(holidays))
        days = days.difference(holiday_idx)
    return days


def holiday_forward_fill(df: pd.DataFrame, calendar: pd.DatetimeIndex, group_col: str = "stock_id") -> pd.DataFrame:
    """Forward-fill observations onto a trading calendar by security."""
    if df.empty:
        return df.copy()
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    frames: list[pd.DataFrame] = []
    value_cols = [c for c in work.columns if c not in {group_col, "date"}]
    for key, part in work.sort_values("date").groupby(group_col, sort=False):
        indexed = part.set_index("date").reindex(calendar)
        indexed[group_col] = key
        indexed[value_cols] = indexed[value_cols].ffill()
        indexed.index.name = "date"
        frames.append(indexed.reset_index())
    return pd.concat(frames, ignore_index=True)


def next_trading_day(date: str, calendar: pd.DatetimeIndex) -> pd.Timestamp:
    """Return the first trading day after the given date."""
    date_ts = pd.Timestamp(date)
    future = calendar[calendar > date_ts]
    if len(future) == 0:
        raise ValueError("no next trading day in calendar")
    return future[0]
