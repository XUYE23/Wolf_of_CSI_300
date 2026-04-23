# BDC2026 CSI300 Weekly Selection

This project implements a three-stage weekly stock-selection pipeline:

1. Feature engineering builds price, technical, fundamental, style, market-state and label caches.
2. Training fits four deterministic rankers: warm and scratch variants with two seeds each.
3. Inference rank-averages baked model scores, blends an FM prior, allocates top-30 weights and writes `output/result.csv`.

Runtime commands:

```bash
./init.sh
./train.sh
./test.sh
```

The inference entry `code/src/test.py` does not fetch data, train models, or write outside `output/`. Cached assets live under `model/` so mounted `data/`, `output/`, and `temp/` directories do not hide required model files.

Reproducibility check:

```bash
code/test/verify_reproduce.sh .
```
