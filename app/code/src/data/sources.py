"""Data source adapters with offline-safe fallbacks."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def normalize_stock_id(code: str) -> str:
    """Normalize Chinese stock identifiers to six digits."""
    digits = "".join(ch for ch in str(code) if ch.isdigit())
    return digits[-6:].zfill(6)


def synthetic_ohlcv(stock_ids: list[str], start: str, end: str) -> pd.DataFrame:
    """Generate deterministic OHLCV data for tests and offline smoke runs."""
    dates = pd.date_range(start, end, freq="B")
    rows = []
    for raw_id in stock_ids:
        stock_id = normalize_stock_id(raw_id)
        seed = int(hashlib.md5(stock_id.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        price = 10 + rng.normal(0, 0.2, len(dates)).cumsum()
        volume = rng.integers(1_000_000, 5_000_000, len(dates))
        for i, date in enumerate(dates):
            close = max(price[i], 1.0)
            open_ = close * (1 + rng.normal(0, 0.01))
            high = max(open_, close) * 1.01
            low = min(open_, close) * 0.99
            rows.append(
                {
                    "date": date,
                    "stock_id": stock_id,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume[i],
                    "amount": volume[i] * close,
                    "tradestatus": 1,
                    "is_st": 0,
                }
            )
    return pd.DataFrame(rows)


def fetch_ohlcv(stock_ids: list[str], start: str, end: str, *, offline: bool = True) -> pd.DataFrame:
    """Fetch OHLCV data; offline mode uses deterministic fixtures."""
    if offline:
        return synthetic_ohlcv(stock_ids, start, end)
    raise NotImplementedError("live baostock/akshare fetching is intentionally isolated from train/test")


def fetch_auxiliary(stock_ids: list[str], dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Return deterministic auxiliary datasets used by feature builders."""
    industries = ["bank", "broker", "industrial", "consumer", "tech"]
    rows = []
    fundamentals = []
    for i, stock_id in enumerate(stock_ids):
        norm = normalize_stock_id(stock_id)
        rows.append({"stock_id": norm, "industry": industries[i % len(industries)]})
        for date in dates[:: max(1, len(dates) // 4)]:
            fundamentals.append(
                {
                    "stock_id": norm,
                    "publish_date": date,
                    "pe": 8 + i % 20,
                    "pb": 0.8 + (i % 10) / 10,
                    "roe": 0.05 + (i % 7) / 100,
                    "revenue_yoy": 0.02 + (i % 11) / 100,
                }
            )
    market = pd.DataFrame({"date": dates, "index_close": np.linspace(1000, 1050, len(dates)), "shibor": 2.0})
    northbound = pd.DataFrame({"date": dates, "northbound_net": np.sin(np.arange(len(dates)))})
    return {
        "industry": pd.DataFrame(rows),
        "fundamentals": pd.DataFrame(fundamentals),
        "market": market,
        "northbound": northbound,
    }


def load_stock_list(path: str | Path | None = None, n: int = 300) -> list[str]:
    """Load a stock list or produce a CSI300-shaped deterministic list."""
    if path and Path(path).exists():
        df = pd.read_csv(path)
        col = "stock_id" if "stock_id" in df.columns else df.columns[0]
        return [normalize_stock_id(x) for x in df[col].astype(str).tolist()]
    return [f"{i:06d}" for i in range(1, n + 1)]
