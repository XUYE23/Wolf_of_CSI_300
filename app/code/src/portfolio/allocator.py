"""Portfolio allocation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def allocate_softmax(scores: pd.DataFrame, top_k: int = 30, cash_buffer: float = 0.02, max_weight: float = 0.08) -> pd.DataFrame:
    """Select top-k stocks and assign constrained softmax weights."""
    if scores.empty:
        return pd.DataFrame(columns=["stock_id", "weight"])
    latest_date = scores["date"].max()
    top = scores[scores["date"] == latest_date].sort_values("score", ascending=False).head(top_k).copy()
    values = top["score"].to_numpy(dtype=float)
    exp = np.exp(values - values.max())
    weights = exp / exp.sum() * (1 - cash_buffer)
    top["weight"] = np.minimum(weights, max_weight)
    total = top["weight"].sum()
    if total > 0:
        top["weight"] *= (1 - cash_buffer) / total
    return top[["stock_id", "weight"]].reset_index(drop=True)
