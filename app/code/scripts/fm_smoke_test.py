"""Gate A smoke test for the FM prior."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.sources import synthetic_ohlcv
from src.models.fm_prior import ChronosPrior


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="model/fm_prior/smoke_report.json")
    args = parser.parse_args()
    scores = ChronosPrior(enabled=False).score(synthetic_ohlcv(["000001", "000002"], "2024-01-01", "2024-02-01"))
    report = {"rows": int(len(scores)), "finite": bool(scores["fm_score"].notna().all())}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
