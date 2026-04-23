"""Model ensembling helpers."""

from __future__ import annotations

import pandas as pd


def rank_average(frames: list[pd.DataFrame], score_col: str = "score") -> pd.DataFrame:
    """Average per-date ranks across model outputs."""
    ranked = []
    for i, frame in enumerate(frames):
        tmp = frame[["date", "stock_id", score_col]].copy()
        tmp[f"rank_{i}"] = tmp.groupby("date")[score_col].rank(ascending=False, pct=True)
        ranked.append(tmp.drop(columns=[score_col]))
    out = ranked[0]
    for frame in ranked[1:]:
        out = out.merge(frame, on=["date", "stock_id"], how="inner")
    rank_cols = [c for c in out.columns if c.startswith("rank_")]
    out["score"] = 1 - out[rank_cols].mean(axis=1)
    return out[["date", "stock_id", "score"]]
