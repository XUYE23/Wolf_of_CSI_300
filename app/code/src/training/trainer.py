"""Lightweight deterministic trainer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.reproducibility import set_global_seed


def fit_linear_ranker(df: pd.DataFrame, feature_cols: list[str], seed: int, out_dir: str | Path) -> dict:
    """Fit a ridge-style linear ranker and persist metadata."""
    set_global_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x = df[feature_cols].to_numpy(dtype=float)
    y = df.get("label", pd.Series(np.zeros(len(df)))).to_numpy(dtype=float)
    if len(x) == 0:
        weights = np.zeros(len(feature_cols))
    else:
        xtx = x.T @ x + np.eye(len(feature_cols)) * 1e-3
        weights = np.linalg.pinv(xtx) @ x.T @ y
    np.save(out_dir / "weights.npy", weights)
    meta = {"seed": seed, "feature_cols": feature_cols, "model_path": str(out_dir / "weights.npy")}
    pd.Series(meta, dtype=object).to_json(out_dir / "meta.json", force_ascii=False)
    return meta


def predict_linear_ranker(df: pd.DataFrame, feature_cols: list[str], model_path: str | Path) -> np.ndarray:
    """Score rows with a persisted linear ranker."""
    weights = np.load(model_path)
    return df[feature_cols].to_numpy(dtype=float) @ weights
