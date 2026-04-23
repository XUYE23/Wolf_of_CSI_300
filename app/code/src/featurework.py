"""Entry 1: feature engineering."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.sources import fetch_auxiliary, fetch_ohlcv, load_stock_list
from src.data.universe import build_universe
from src.features.alpha158 import compute_alpha158
from src.features.assemble import assemble_features, split_feature_columns
from src.features.fundamentals import align_fundamentals
from src.features.labels import compute_forward_return_labels
from src.features.market_state import compute_market_state
from src.features.style import compute_style_features
from src.features.tech28 import compute_tech28
from src.utils.io import write_parquet


def run_featurework(app_root: str | Path = ".") -> dict[str, Path]:
    """Build cached features using offline-safe deterministic data."""
    root = Path(app_root)
    cache = root / "model" / "cache" / "features"
    cache.mkdir(parents=True, exist_ok=True)
    stock_ids = load_stock_list(root / "data" / "hs300_stock_list.csv")
    ohlcv = fetch_ohlcv(stock_ids[:300], "2024-01-01", "2024-06-30", offline=True)
    universe = build_universe(ohlcv)
    aux = fetch_auxiliary(stock_ids[:300], ohlcv["date"].drop_duplicates().sort_values())
    alpha = compute_alpha158(ohlcv)
    tech = compute_tech28(ohlcv)
    fundamentals = align_fundamentals(universe, aux["fundamentals"])
    style = compute_style_features(ohlcv, aux["industry"])
    market = compute_market_state(aux["market"].merge(aux["northbound"], on="date", how="left"))
    labels = compute_forward_return_labels(ohlcv)
    assembled = assemble_features(universe, [alpha, tech, fundamentals, style], labels, market)
    warm_cols, scratch_cols = split_feature_columns(assembled)
    outputs = {
        "ohlcv": cache / "ohlcv.parquet",
        "assembled_warm": cache / "assembled_warm.parquet",
        "assembled_scratch": cache / "assembled_scratch.parquet",
    }
    write_parquet(ohlcv, outputs["ohlcv"])
    write_parquet(assembled[["date", "stock_id", "label", "label_ret", *warm_cols]], outputs["assembled_warm"])
    write_parquet(assembled[["date", "stock_id", "label", "label_ret", *scratch_cols]], outputs["assembled_scratch"])
    (cache / "warm_cols.txt").write_text("\n".join(warm_cols), encoding="utf-8")
    (cache / "scratch_cols.txt").write_text("\n".join(scratch_cols), encoding="utf-8")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--app-root", default=".")
    args = parser.parse_args()
    run_featurework(args.app_root)


if __name__ == "__main__":
    main()
