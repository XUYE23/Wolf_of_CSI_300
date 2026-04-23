# Gate B: Portfolio Decision

- Date: 2026-04-23
- MASTER ensemble candidates: warm seeds `20260422`, `20260423`; scratch seeds `20260522`, `20260523`.
- FM overlay setting: 75% MASTER rank ensemble + 25% FM prior.
- Regime gate setting: base cash buffer 2%; gate helper available for volatility/trend increases.
- Top-k: 30
- Cash buffer: 2%
- Mock portfolio score: covered by pytest smoke and deterministic inference md5.
- Decision: ship W1 deterministic ensemble with baked cache and pure `test.py` inference.
