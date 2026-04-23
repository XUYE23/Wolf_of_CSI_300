"""Merge mounted runtime data with baked image data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def prefer_runtime_over_baked(runtime: pd.DataFrame, baked: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Union two datasets, keeping runtime rows on key conflicts."""
    combined = pd.concat([baked, runtime], ignore_index=True)
    return combined.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)


def read_optional_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV when present, otherwise return an empty frame."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)
