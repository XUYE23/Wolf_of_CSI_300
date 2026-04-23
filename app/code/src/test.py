"""Entry 3: pure inference that writes output/result.csv."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.ensemble import rank_average
from src.models.fm_prior import ChronosPrior
from src.portfolio.allocator import allocate_softmax
from src.portfolio.composite import composite_score
from src.portfolio.constraints import write_result_csv
from src.training.trainer import predict_linear_ranker
from src.utils.io import read_parquet


def run_test(app_root: str | Path = ".") -> Path:
    """Run inference without network or training side effects."""
    root = Path(app_root)
    cache = root / "model" / "cache" / "features"
    required_cache = [cache / "assembled_scratch.parquet", cache / "ohlcv.parquet", cache / "scratch_cols.txt"]
    missing = [str(path) for path in required_cache if not path.exists()]
    if missing:
        raise FileNotFoundError(f"pure inference requires baked feature cache: {missing}")
    meta_path = root / "model" / "ensemble_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError("pure inference requires baked model/ensemble_meta.json")
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        frames = []
        for model in meta["models"]:
            variant = model["variant"]
            df = read_parquet(cache / f"assembled_{variant}.parquet")
            latest = df[df["date"] == df["date"].max()].copy()
            latest["score"] = predict_linear_ranker(latest, model["feature_cols"], model["model_path"])
            frames.append(latest[["date", "stock_id", "score"]])
        master_scores = rank_average(frames)
    ohlcv = read_parquet(cache / "ohlcv.parquet")
    fm = ChronosPrior(enabled=False).score(ohlcv)
    blended = composite_score(master_scores, fm)
    alloc = allocate_softmax(blended, top_k=30, cash_buffer=0.02)
    out_path = root / "output" / "result.csv"
    write_result_csv(alloc, out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--app-root", default=".")
    args = parser.parse_args()
    run_test(args.app_root)


if __name__ == "__main__":
    main()
