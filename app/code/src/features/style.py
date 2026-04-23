"""Style feature engineering."""

from __future__ import annotations

import pandas as pd


def compute_style_features(df: pd.DataFrame, industry: pd.DataFrame | None = None) -> pd.DataFrame:
    """Create industry, liquidity and beta-style features."""
    work = df.sort_values(["stock_id", "date"]).copy()
    out = work[["date", "stock_id"]].copy()
    out["log_mcap_proxy"] = (work["close"] * work["volume"]).clip(lower=1).transform("log")
    out["turnover_proxy"] = work.groupby("stock_id")["volume"].pct_change().fillna(0)
    market_ret = work.groupby("date")["close"].pct_change().groupby(work["date"]).mean().fillna(0)
    ret = work.groupby("stock_id")["close"].pct_change().fillna(0)
    out["beta_proxy"] = ret - work["date"].map(market_ret).fillna(0)
    if industry is not None and not industry.empty:
        out = out.merge(industry, on="stock_id", how="left")
        codes = pd.Categorical(out["industry"].fillna("unknown")).codes
        out["industry_code"] = codes
        out = out.drop(columns=["industry"])
    else:
        out["industry_code"] = 0
    return out.fillna(0)
