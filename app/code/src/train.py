"""Entry 2: train deterministic rankers and write ensemble metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.featurework import run_featurework
from src.training.trainer import fit_linear_ranker
from src.utils.io import read_parquet
from src.utils.reproducibility import set_global_seed


def run_train(app_root: str | Path = ".") -> Path:
    """Train warm and scratch variants for two seeds each."""
    set_global_seed(20260422)
    root = Path(app_root)
    cache = root / "model" / "cache" / "features"
    if not (cache / "assembled_warm.parquet").exists():
        run_featurework(root)
    variants = {
        "warm": [20260422, 20260423],
        "scratch": [20260522, 20260523],
    }
    metas = []
    for variant, seeds in variants.items():
        df = read_parquet(cache / f"assembled_{variant}.parquet")
        cols = (cache / f"{variant}_cols.txt").read_text(encoding="utf-8").splitlines()
        for seed in seeds:
            out_dir = root / "model" / f"master_{variant}" / str(seed)
            meta = fit_linear_ranker(df.dropna(subset=["label"]), cols, seed, out_dir)
            meta.update({"variant": variant})
            metas.append(meta)
    meta_path = root / "model" / "ensemble_meta.json"
    meta_path.write_text(json.dumps({"models": metas}, indent=2), encoding="utf-8")
    return meta_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--app-root", default=".")
    args = parser.parse_args()
    run_train(args.app_root)


if __name__ == "__main__":
    main()
