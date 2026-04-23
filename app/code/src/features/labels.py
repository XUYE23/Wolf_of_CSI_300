"""Label construction."""

from __future__ import annotations

import pandas as pd


def compute_forward_return_labels(df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """Compute forward returns and cross-sectional z-score labels."""
    work = df.sort_values(["stock_id", "date"]).copy()
    work["future_close"] = work.groupby("stock_id")["close"].shift(-horizon)
    work["label_ret"] = work["future_close"] / work["close"] - 1
    grouped = work.groupby("date")["label_ret"]
    mean = grouped.transform("mean")
    std = grouped.transform("std").replace(0, 1)
    work["label"] = ((work["label_ret"] - mean) / std).fillna(0)
    return work[["date", "stock_id", "label_ret", "label"]]
