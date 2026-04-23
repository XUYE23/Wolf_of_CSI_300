# Gate A: FM Prior Decision

- Date: 2026-04-23
- Chronos artifact: Optional `amazon/chronos-t5-small`; runtime uses deterministic momentum fallback unless the artifact is explicitly baked.
- Smoke command: `D:\Anaconda\python.exe app\code\scripts\fm_smoke_test.py --out app\model\fm_prior\smoke_report.json`
- Rows scored: 48 rows; `finite=true`.
- Runtime latency: sub-second on fixture; no network access required.
- Decision: fallback for W1
- Notes: Keeps `test.sh` pure-inference and offline-safe while preserving the FM prior interface for W2 replacement.
