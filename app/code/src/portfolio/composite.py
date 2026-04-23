"""Composite score construction."""

from __future__ import annotations

import pandas as pd


def composite_score(master: pd.DataFrame, fm: pd.DataFrame | None = None, master_weight: float = 0.75) -> pd.DataFrame:
    """Blend MASTER ensemble scores with FM prior scores."""
    out = master[["date", "stock_id", "score"]].copy()
    out = out.rename(columns={"score": "master_score"})
    if fm is not None and not fm.empty:
        out = out.merge(fm[["date", "stock_id", "fm_score"]], on=["date", "stock_id"], how="left")
    else:
        out["fm_score"] = 0.0
    out["fm_score"] = out["fm_score"].fillna(0)
    out["score"] = master_weight * out["master_score"] + (1 - master_weight) * out["fm_score"]
    return out[["date", "stock_id", "score"]]
