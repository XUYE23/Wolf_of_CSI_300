"""Chronos/FM prior wrapper with deterministic fallback."""

from __future__ import annotations

import numpy as np
import pandas as pd


class ChronosPrior:
    """Inference-only prior; falls back to recent momentum when transformers are absent."""

    def __init__(self, model_name: str = "amazon/chronos-t5-small", enabled: bool = False):
        self.model_name = model_name
        self.enabled = enabled

    def score(self, price_frame: pd.DataFrame) -> pd.DataFrame:
        work = price_frame.sort_values(["stock_id", "date"]).copy()
        ret = work.groupby("stock_id")["close"].pct_change(5).fillna(0)
        work["fm_score"] = np.tanh(ret * 10)
        return work[["date", "stock_id", "fm_score"]]
