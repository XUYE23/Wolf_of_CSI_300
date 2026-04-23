"""I/O helpers with deterministic parquet defaults."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_parquet(df: pd.DataFrame, path: str | Path, *, partition_cols: list[str] | None = None) -> None:
    """Write parquet using zstd compression and create parents."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if partition_cols:
        df.to_parquet(path, compression="zstd", compression_level=3, partition_cols=partition_cols)
    else:
        df.to_parquet(path, compression="zstd", compression_level=3, index=False)


def read_parquet(path: str | Path) -> pd.DataFrame:
    """Read a parquet file or dataset."""
    return pd.read_parquet(path)


def project_root() -> Path:
    """Return the app root from inside app/code/src."""
    return Path(__file__).resolve().parents[3]
