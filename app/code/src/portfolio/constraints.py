"""Output constraints and result writer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def normalize_result(df: pd.DataFrame, decimals: int = 6) -> pd.DataFrame:
    """Format stock ids, round weights and refill rounding residual."""
    out = df.copy()
    out["stock_id"] = out["stock_id"].astype(str).str.extract(r"(\d{1,6})", expand=False).str.zfill(6)
    out["weight"] = out["weight"].clip(lower=0).round(decimals)
    total = out["weight"].sum()
    if len(out) and total > 0:
        residual = round(1.0 - total, decimals)
        out.loc[out["weight"].idxmax(), "weight"] = round(out["weight"].max() + residual, decimals)
    return out.sort_values("stock_id").reset_index(drop=True)


def write_result_csv(df: pd.DataFrame, path: str | Path) -> None:
    """Write result.csv using the required stock_id,weight schema."""
    out = normalize_result(df)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
