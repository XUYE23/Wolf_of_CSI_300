"""One-off offline-safe raw data fetcher."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.sources import fetch_ohlcv, load_stock_list
from src.utils.io import write_parquet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="model/baked/raw/ohlcv.parquet")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2024-06-30")
    args = parser.parse_args()
    stock_ids = load_stock_list(n=300)
    write_parquet(fetch_ohlcv(stock_ids, args.start, args.end, offline=True), args.out)


if __name__ == "__main__":
    main()
