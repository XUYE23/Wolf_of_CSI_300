"""Rolling time-series cross validation."""

from __future__ import annotations

import pandas as pd


def rolling_time_folds(dates: list[pd.Timestamp] | pd.Series, n_splits: int = 5) -> list[tuple[list[pd.Timestamp], list[pd.Timestamp]]]:
    """Create chronological train/validation folds."""
    unique = sorted(pd.to_datetime(pd.Series(dates)).drop_duplicates())
    if len(unique) < n_splits + 1:
        n_splits = max(1, len(unique) - 1)
    folds = []
    for i in range(n_splits):
        cut = max(1, int(len(unique) * (i + 1) / (n_splits + 1)))
        val_end = max(cut + 1, int(len(unique) * (i + 2) / (n_splits + 1)))
        folds.append((unique[:cut], unique[cut:val_end]))
    return folds


def mock_portfolio_score(preds: pd.DataFrame, top_k: int = 30) -> float:
    """Evaluate top-k mean label as a lightweight proxy."""
    scores = []
    for _, part in preds.groupby("date"):
        top = part.sort_values("score", ascending=False).head(top_k)
        scores.append(float(top.get("label", 0).mean()))
    return float(pd.Series(scores).mean()) if scores else 0.0
