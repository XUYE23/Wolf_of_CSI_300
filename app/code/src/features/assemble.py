"""Assemble feature families into model matrices."""

from __future__ import annotations

import pandas as pd


def winsorize_zscore(df: pd.DataFrame, feature_cols: list[str], q: float = 0.01) -> pd.DataFrame:
    """Apply per-date winsorization and z-score normalization."""
    out = df.copy()
    out[feature_cols] = out[feature_cols].astype(float)
    for date, idx in out.groupby("date").groups.items():
        block = out.loc[idx, feature_cols]
        lo = block.quantile(q)
        hi = block.quantile(1 - q)
        clipped = block.clip(lo, hi, axis=1)
        std = clipped.std().replace(0, 1)
        out.loc[idx, feature_cols] = ((clipped - clipped.mean()) / std).fillna(0)
    return out


def assemble_features(
    base: pd.DataFrame,
    frames: list[pd.DataFrame],
    labels: pd.DataFrame | None = None,
    market_state: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Join feature families on date/stock_id and normalize feature columns."""
    out = base[["date", "stock_id"]].drop_duplicates().copy()
    for frame in frames:
        out = out.merge(frame, on=["date", "stock_id"], how="left")
    if labels is not None:
        out = out.merge(labels, on=["date", "stock_id"], how="left")
    if market_state is not None:
        out = out.merge(market_state, on="date", how="left")
    feature_cols = [c for c in out.columns if c not in {"date", "stock_id", "label", "label_ret"}]
    out[feature_cols] = out[feature_cols].fillna(0)
    return winsorize_zscore(out, feature_cols)


def split_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return warm and scratch feature column lists."""
    excluded = {"date", "stock_id", "label", "label_ret"}
    all_cols = [c for c in df.columns if c not in excluded]
    warm = [c for c in all_cols if not c.startswith("alpha_") or int(c.split("_")[1]) < 80]
    return warm, all_cols
