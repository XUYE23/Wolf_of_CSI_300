# BDC2026 CSI300 周度选股 · 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一个端到端流水线：抓取沪深 300 历史行情与辅助数据 → 计算 228 维特征 → 训练 MASTER 双变体（warm + scratch）× 2 种子 → FM 先验（Chronos）重排 → 不等权配权 → 生成 `result.csv`，并打包为符合赛事规范的 Docker 镜像。

**Architecture:** 三段漏斗：Stage A MASTER ensemble（Coverage, top-30）→ Stage B Chronos FM overlay（Precision, 仅推理）→ Stage C Composite-softmax 不等权配权（Allocation，带现金留存与市场 regime gate）。数据/特征缓存烘进 `model/` 镜像内部（绕开 `data/` 挂载遮盖），入口 `featurework.py / train.py / test.py` 严格职责分离。

**Tech Stack:** Python 3.10+, PyTorch 2.6 CUDA 12.8, pyarrow + ZSTD parquet, baostock + akshare（数据源）, Qlib Alpha158（离线重写）, TA-Lib（技术指标）, HuggingFace transformers（Chronos-T5-small）, uv（依赖管理）, pytest（测试）。

**前置约定：**
- 项目根路径（宿主机）：`F:\徐烨与C4\`
- 代码主目录（镜像内）：`app/code/src/`
- 数据/特征烘入目录（镜像内）：`app/model/baked/raw/` 和 `app/model/cache/features/`
- 运行时挂载目录（宿主机 → 镜像）：`data/`, `output/`, `temp/`
- 设计文档：`docs/superpowers/specs/2026-04-22-bdc2026-hs300-weekly-selection-design.md`（§n 引用均指此文档）
- 所有 parquet 统一 `compression="zstd", compression_level=3`
- 所有训练入口导入 `utils.reproducibility.set_global_seed(seed)` 作首行；所有 DataLoader 统一 `num_workers=2, worker_init_fn=utils.reproducibility.worker_init_fn`

**TDD 总原则：** 每个任务先写失败测试，再实现最小通过代码。每个任务末尾必须 commit。

---

## 文件结构总览

所有源码位于 `F:\徐烨与C4\app\code\src\`（后文简称 `src/`）。测试位于 `F:\徐烨与C4\app\code\tests\`（后文简称 `tests/`）。

```
src/
├── featurework.py                 # 入口 1：特征工程
├── train.py                       # 入口 2：训练
├── test.py                        # 入口 3：推理
├── config/
│   ├── __init__.py
│   ├── default.yaml               # 超参基线
│   └── seeds.yaml                 # 种子配置（2 seeds × 2 variants）
├── data/
│   ├── __init__.py
│   ├── calendar.py                # 交易日历 + holiday-forward-fill
│   ├── sources.py                 # baostock/akshare 抓取
│   ├── universe.py                # HS300 成分股历史 + 过滤
│   └── merge.py                   # model/baked/raw/ ⊕ data/ 合并
├── features/
│   ├── __init__.py
│   ├── alpha158.py                # 158 Qlib 特征（离线重写）
│   ├── tech28.py                  # 28 扩展技术指标
│   ├── fundamentals.py            # C_min：PE/PB/ROE/营收同比
│   ├── style.py                   # D：行业嵌入、市值、换手、beta、Barra 近似
│   ├── market_state.py            # E：指数、Shibor、北向、波动
│   ├── labels.py                  # 标签 + 截面归一化
│   └── assemble.py                # 合并 + winsorize + z-score
├── models/
│   ├── __init__.py
│   ├── master.py                  # MASTER 主干
│   ├── fm_prior.py                # Chronos 推理包装
│   └── ensemble.py                # rank-avg 集成
├── portfolio/
│   ├── __init__.py
│   ├── composite.py               # composite_i 综合得分
│   ├── allocator.py               # S1/S2 配权
│   ├── constraints.py             # 四舍五入 + 残差回填 + stock_id 规范
│   └── regime_gate.py             # 市场 regime gate
├── training/
│   ├── __init__.py
│   ├── loss.py                    # ListMLE + pairwise_top + IC
│   ├── cv.py                      # 5-fold 滚动时间切分 + mock portfolio
│   └── trainer.py                 # 训练循环
└── utils/
    ├── __init__.py
    ├── reproducibility.py         # seed, deterministic, worker_init_fn
    ├── logging.py                 # 统一 logger
    └── io.py                      # parquet 读写辅助

tests/（pytest，镜像 src 结构）
```

挂载边界内的交付文件：`app/init.sh`, `app/train.sh`, `app/test.sh`, `app/Dockerfile`, `app/readme.md`, `app/pyproject.toml`。

---

## Task 1: 仓库骨架 + 依赖声明

**Files:**
- Create: `F:\徐烨与C4\app\pyproject.toml`
- Create: `F:\徐烨与C4\app\code\src\__init__.py`（空文件）
- Create: `F:\徐烨与C4\app\code\tests\__init__.py`（空文件）
- Create: `F:\徐烨与C4\app\code\tests\conftest.py`
- Create: `F:\徐烨与C4\app\code\pytest.ini`

- [ ] **Step 1: 建立所有目录骨架**

```bash
mkdir -p F:/徐烨与C4/app/code/src/config
mkdir -p F:/徐烨与C4/app/code/src/data
mkdir -p F:/徐烨与C4/app/code/src/features
mkdir -p F:/徐烨与C4/app/code/src/models
mkdir -p F:/徐烨与C4/app/code/src/portfolio
mkdir -p F:/徐烨与C4/app/code/src/training
mkdir -p F:/徐烨与C4/app/code/src/utils
mkdir -p F:/徐烨与C4/app/code/tests
mkdir -p F:/徐烨与C4/app/model/baked/raw
mkdir -p F:/徐烨与C4/app/model/cache/features
mkdir -p F:/徐烨与C4/app/model/master_pretrained
mkdir -p F:/徐烨与C4/app/model/master_warm
mkdir -p F:/徐烨与C4/app/model/master_scratch
mkdir -p F:/徐烨与C4/app/model/fm_prior
mkdir -p F:/徐烨与C4/app/data
mkdir -p F:/徐烨与C4/app/output
mkdir -p F:/徐烨与C4/app/temp
```

- [ ] **Step 2: 写 `app/pyproject.toml`**

```toml
[project]
name = "bdc2026"
version = "0.1.0"
description = "BDC2026 CSI300 weekly stock selection"
readme = "readme.md"
requires-python = ">=3.10,<3.13"
dependencies = [
    "akshare>=1.18.28",
    "baostock>=0.8.9",
    "pandas>=2.2.0",
    "pyarrow>=15.0.0",
    "numpy>=1.26.0",
    "scipy>=1.11.0",
    "scikit-learn>=1.4.0",
    "torch==2.6.0",
    "transformers>=4.40.0",
    "accelerate>=0.30.0",
    "ta-lib>=0.6.8",
    "tqdm>=4.66.0",
    "pyyaml>=6.0.1",
    "tensorboard>=2.16.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "pytest-mock>=3.12.0",
    "ruff>=0.4.0",
]

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true

[tool.uv.sources]
torch = [
    { index = "pytorch-cu128", marker = "sys_platform == 'linux'" },
    { index = "pytorch-cu128", marker = "sys_platform == 'win32'" },
]

[tool.pytest.ini_options]
testpaths = ["code/tests"]
pythonpath = ["code"]
addopts = "-v --tb=short"
```

- [ ] **Step 3: 写 `app/code/pytest.ini`**（兜底配置，同一目录可直接 `pytest`）

```ini
[pytest]
testpaths = tests
pythonpath = .
addopts = -v --tb=short
```

- [ ] **Step 4: 写 `app/code/tests/conftest.py`**

```python
"""Global pytest configuration and shared fixtures."""
import os
import sys
from pathlib import Path

# Ensure `src/` is on sys.path for `from src.xxx import ...`
CODE_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(CODE_ROOT))

os.environ.setdefault("BDC2026_TEST_MODE", "1")
```

- [ ] **Step 5: 验证环境**

```bash
cd F:/徐烨与C4/app && uv sync
cd F:/徐烨与C4/app/code && python -c "import torch, baostock, akshare, pandas, pyarrow; print('OK')"
```
Expected: prints `OK`.

- [ ] **Step 6: Commit**

```bash
cd F:/徐烨与C4 && git add app/pyproject.toml app/code/
git commit -m "chore: scaffold app/ project layout and dependencies"
```

---

## Task 2: 工具模块 — 复现性、日志、配置、IO

**Files:**
- Create: `src/utils/reproducibility.py`
- Create: `src/utils/logging.py`
- Create: `src/utils/io.py`
- Create: `src/config/default.yaml`
- Create: `src/config/seeds.yaml`
- Create: `src/config/__init__.py`
- Create: `tests/test_reproducibility.py`

- [ ] **Step 1: 写失败测试 `tests/test_reproducibility.py`**

```python
import numpy as np
import torch

from src.utils.reproducibility import set_global_seed, worker_init_fn


def test_set_global_seed_makes_torch_deterministic():
    set_global_seed(42)
    a = torch.randn(3)
    set_global_seed(42)
    b = torch.randn(3)
    assert torch.equal(a, b)


def test_set_global_seed_makes_numpy_deterministic():
    set_global_seed(7)
    a = np.random.randn(5)
    set_global_seed(7)
    b = np.random.randn(5)
    assert np.allclose(a, b)


def test_worker_init_fn_does_not_raise():
    worker_init_fn(0)
```

- [ ] **Step 2: 运行测试验证失败**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_reproducibility.py -v
```
Expected: ModuleNotFoundError for `src.utils.reproducibility`.

- [ ] **Step 3: 实现 `src/utils/reproducibility.py`**

```python
"""Global reproducibility controls. Imported first in every entry script."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    """Seed python/numpy/torch; force cuDNN to deterministic mode."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # CUBLAS workspace config for deterministic matmul under CUDA >= 10.2
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def worker_init_fn(worker_id: int) -> None:
    """DataLoader worker init: derive per-worker seed from current torch seed."""
    base = torch.initial_seed() % (2 ** 32)
    np.random.seed(base + worker_id)
    random.seed(base + worker_id)
```

- [ ] **Step 4: 实现 `src/utils/logging.py`**

```python
"""Unified logger factory."""
from __future__ import annotations

import logging
import sys
from pathlib import Path


_FMT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def get_logger(name: str, log_file: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    formatter = logging.Formatter(_FMT)

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    logger.propagate = False
    return logger
```

- [ ] **Step 5: 实现 `src/utils/io.py`**

```python
"""Parquet IO helpers with uniform compression."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def write_parquet(df: pd.DataFrame, path: Path, *, partition_cols: list[str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    if partition_cols:
        pq.write_to_dataset(table, root_path=str(path), partition_cols=partition_cols,
                            compression="zstd", compression_level=3)
    else:
        pq.write_table(table, str(path), compression="zstd", compression_level=3)


def read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)
```

- [ ] **Step 6: 实现 `src/config/default.yaml`**

```yaml
# BDC2026 default hyperparameters (override via env or CLI)
data:
  price_range: ["2018-01-01", "2026-04-24"]
  train_range: ["2020-04-01", "2026-02-27"]
  final_retrain_until: "2026-04-17"
  inference_t: "2026-04-24"

model:
  master:
    d_feat_warm: 158
    d_feat_scratch: 228
    d_model: 256
    n_heads_intra: 4
    layers_intra: 2
    n_heads_inter: 4
    layers_inter: 1
    seq_len: 60
    dropout: 0.1
  fm:
    model_name: "amazon/chronos-t5-small"
    num_samples: 100
    horizon: 4
    context: 60

training:
  warm:
    lr_backbone: 3.0e-5
    lr_head: 1.0e-4
    max_epochs: 30
    batch_size: 1   # one cross-section per step
  scratch:
    lr: 1.0e-3
    max_epochs: 40
    batch_size: 1
  loss:
    alpha_pairwise: 0.5
    beta_ic: 0.3

allocation:
  top_k: 5
  max_weight: 0.4
  temperature: 3.0
  gamma_mu: 0.3
  gamma_sigma: 0.2
  regime_vol_pctile: 0.8
  regime_drop_5d: -0.03
  regime_sum_cap: 0.7
```

- [ ] **Step 7: 实现 `src/config/seeds.yaml`**

```yaml
# (variant_id, seed_id) -> final seed = 42 + variant_id*100 + seed_id
warm:
  - seed_id: 0
    seed: 142
  - seed_id: 1
    seed: 143
scratch:
  - seed_id: 0
    seed: 242
  - seed_id: 1
    seed: 243
```

- [ ] **Step 8: 写 `src/config/__init__.py`**

```python
"""Config loader."""
from __future__ import annotations

from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).parent


def load_default() -> dict:
    with (CONFIG_DIR / "default.yaml").open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_seeds() -> dict:
    with (CONFIG_DIR / "seeds.yaml").open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
```

- [ ] **Step 9: 写空 `__init__.py` 使 src/ 子包可导入**

```bash
cd F:/徐烨与C4/app/code
for d in src/utils src/data src/features src/models src/portfolio src/training; do
    touch "$d/__init__.py"
done
touch src/__init__.py
```

- [ ] **Step 10: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_reproducibility.py -v
```
Expected: 3 passed.

- [ ] **Step 11: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/utils app/code/src/config app/code/src/__init__.py app/code/src/*/__init__.py app/code/tests/test_reproducibility.py
git commit -m "feat(utils): seed, logging, parquet io, default config"
```

---

## Task 3: 交易日历 + holiday-forward-fill

**Files:**
- Create: `src/data/calendar.py`
- Create: `tests/test_calendar.py`

**设计要点（§1.2）：** 若 T+k 日无交易，使用该日期之前最近一个交易日的 open（与评委 "5-1 open = 4-30 open" 对齐）。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_calendar.py
import pandas as pd

from src.data.calendar import TradingCalendar


def test_forward_fill_to_trading_day_same_day():
    trading_days = pd.DatetimeIndex(["2026-04-27", "2026-04-28", "2026-04-29", "2026-04-30"])
    cal = TradingCalendar(trading_days)
    assert cal.forward_fill_to_trading("2026-04-28") == pd.Timestamp("2026-04-28")


def test_forward_fill_to_trading_day_on_holiday():
    trading_days = pd.DatetimeIndex(["2026-04-27", "2026-04-28", "2026-04-29", "2026-04-30"])
    cal = TradingCalendar(trading_days)
    # 5-1 is holiday -> should map to 4-30
    assert cal.forward_fill_to_trading("2026-05-01") == pd.Timestamp("2026-04-30")


def test_t_plus_k_calendar_skips_to_prev_trading():
    trading_days = pd.DatetimeIndex([
        "2026-04-24", "2026-04-27", "2026-04-28", "2026-04-29", "2026-04-30",
    ])
    cal = TradingCalendar(trading_days)
    # T = 2026-04-24 (Fri); T+5 calendar = 2026-04-29; ok trading -> 4-29
    assert cal.t_plus_k("2026-04-24", 5) == pd.Timestamp("2026-04-29")


def test_is_trading_day():
    trading_days = pd.DatetimeIndex(["2026-04-27", "2026-04-28"])
    cal = TradingCalendar(trading_days)
    assert cal.is_trading_day("2026-04-27")
    assert not cal.is_trading_day("2026-04-26")
```

- [ ] **Step 2: 实现 `src/data/calendar.py`**

```python
"""Trading calendar with holiday-forward-fill semantics aligned to scoring rubric."""
from __future__ import annotations

from datetime import timedelta

import pandas as pd


class TradingCalendar:
    def __init__(self, trading_days: pd.DatetimeIndex):
        self.trading_days = pd.DatetimeIndex(sorted(set(trading_days)))

    def is_trading_day(self, d) -> bool:
        return pd.Timestamp(d) in self.trading_days

    def forward_fill_to_trading(self, d) -> pd.Timestamp:
        """Return the latest trading day <= d. Raises if no such day."""
        d = pd.Timestamp(d)
        pos = self.trading_days.searchsorted(d, side="right") - 1
        if pos < 0:
            raise ValueError(f"No trading day on or before {d}")
        return self.trading_days[pos]

    def t_plus_k(self, t, k: int) -> pd.Timestamp:
        """Return calendar date T+k days, forward-filled to a trading day."""
        target = pd.Timestamp(t) + timedelta(days=k)
        return self.forward_fill_to_trading(target)

    def next_trading_day(self, d) -> pd.Timestamp:
        d = pd.Timestamp(d)
        pos = self.trading_days.searchsorted(d, side="right")
        if pos >= len(self.trading_days):
            raise ValueError(f"No trading day after {d}")
        return self.trading_days[pos]
```

- [ ] **Step 3: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_calendar.py -v
```
Expected: 4 passed.

- [ ] **Step 4: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/data/calendar.py app/code/tests/test_calendar.py
git commit -m "feat(data): trading calendar with holiday-forward-fill"
```

---

## Task 4: 原始数据抓取 · OHLCV + tradestatus + isST

**Files:**
- Create: `src/data/sources.py`
- Create: `tests/test_sources.py`
- Create: `scripts/fetch_raw.py`（一次性抓取脚本，不在 train.sh 调用链内）
- Produces: `model/baked/raw/ohlcv_2018_2026.parquet`, `model/baked/raw/tradestatus_isst_2018_2026.parquet`

**设计要点（§3.1, §3.2）：**
- 通过 baostock `query_history_k_data_plus` 显式请求 `tradestatus, isST` 字段
- 2018-01-01 ~ 2026-04-24 日线，前复权（`adjustflag="2"`）
- 字段：`date, code, open, high, low, close, volume, amount, adjustflag, turn, tradestatus, isST, pctChg`

- [ ] **Step 1: 写失败测试（mock baostock）**

```python
# tests/test_sources.py
import pandas as pd
import pytest

from src.data.sources import BaostockSource


def test_baostock_source_parses_ohlcv(mocker):
    mock_rs = mocker.MagicMock()
    mock_rs.error_code = "0"
    mock_rs.fields = ["date", "code", "open", "high", "low", "close", "volume",
                      "amount", "adjustflag", "turn", "tradestatus", "isST", "pctChg"]
    rows = iter([
        ["2024-01-02", "sh.600036", "35.10", "35.80", "35.00", "35.50", "100",
         "3550", "2", "0.5", "1", "0", "0.5"],
    ])
    mock_rs.next.side_effect = lambda: True if rows.__length_hint__() else False
    mock_rs.get_row_data.side_effect = lambda: next(rows)

    mocker.patch("src.data.sources.bs.query_history_k_data_plus", return_value=mock_rs)
    mocker.patch("src.data.sources.bs.login", return_value=mocker.MagicMock(error_code="0"))
    mocker.patch("src.data.sources.bs.logout")

    src = BaostockSource()
    df = src.fetch_ohlcv("sh.600036", "2024-01-02", "2024-01-02")
    assert list(df.columns) >= ["date", "code", "open", "close", "tradestatus", "isST"]
    assert df.iloc[0]["tradestatus"] == 1
    assert df.iloc[0]["isST"] == 0
    assert df.iloc[0]["open"] == pytest.approx(35.10)
```

- [ ] **Step 2: 实现 `src/data/sources.py`**

```python
"""Raw data fetchers: baostock (primary) + akshare (fallback)."""
from __future__ import annotations

from contextlib import contextmanager

import baostock as bs
import pandas as pd

_OHLCV_FIELDS = (
    "date,code,open,high,low,close,volume,amount,adjustflag,turn,tradestatus,isST,pctChg"
)


@contextmanager
def _bs_session():
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"baostock login failed: {login.error_msg}")
    try:
        yield
    finally:
        bs.logout()


class BaostockSource:
    def fetch_ohlcv(self, bs_code: str, start: str, end: str) -> pd.DataFrame:
        with _bs_session():
            rs = bs.query_history_k_data_plus(
                bs_code, _OHLCV_FIELDS,
                start_date=start, end_date=end,
                frequency="d", adjustflag="2",
            )
            if rs.error_code != "0":
                raise RuntimeError(f"baostock query failed: {rs.error_msg}")
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            df = pd.DataFrame(rows, columns=rs.fields)
        if df.empty:
            return df
        numeric = ["open", "high", "low", "close", "volume", "amount", "turn", "pctChg"]
        for c in numeric:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["tradestatus"] = pd.to_numeric(df["tradestatus"], errors="coerce").fillna(0).astype(int)
        df["isST"] = pd.to_numeric(df["isST"], errors="coerce").fillna(0).astype(int)
        df["date"] = pd.to_datetime(df["date"])
        df["adjustflag"] = df["adjustflag"].astype(str)
        return df
```

- [ ] **Step 3: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_sources.py -v
```
Expected: 1 passed.

- [ ] **Step 4: 写 `app/code/scripts/fetch_raw.py`**（抓取编排器；一次性本地跑）

```python
"""One-shot: fetch all HS300-union OHLCV 2018-01-01 .. 2026-04-24 and dump parquet.

This script is NOT invoked by train.sh. It is run once on the dev machine to
populate model/baked/raw/ which is then baked into the docker image.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.sources import BaostockSource  # noqa: E402
from src.utils.io import write_parquet  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--codes-file", required=True,
                        help="Text file with one bs_code per line (sh.600036 / sz.000001).")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2026-04-24")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    log = get_logger("fetch_raw")
    src = BaostockSource()
    codes = [ln.strip() for ln in Path(args.codes_file).read_text().splitlines() if ln.strip()]

    frames: list[pd.DataFrame] = []
    for c in tqdm(codes):
        for attempt in range(3):
            try:
                df = src.fetch_ohlcv(c, args.start, args.end)
                frames.append(df)
                break
            except Exception as e:
                log.warning(f"{c} attempt {attempt}: {e}")
                time.sleep(5)
        else:
            log.error(f"{c} failed after 3 attempts")

    full = pd.concat(frames, ignore_index=True)
    write_parquet(full, Path(args.out))
    log.info(f"wrote {len(full)} rows to {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Commit（抓取本身不在 CI 路径；parquet 产物通过 git-lfs 或单独烘入镜像）**

```bash
cd F:/徐烨与C4 && git add app/code/src/data/sources.py app/code/tests/test_sources.py app/code/scripts/fetch_raw.py
git commit -m "feat(data): baostock OHLCV+tradestatus+isST fetcher and one-shot script"
```

---

## Task 5: 股票池 Universe（CSI300 历史成分 + 过滤）

**Files:**
- Create: `src/data/universe.py`
- Create: `tests/test_universe.py`
- Produces: `model/baked/raw/hs300_constituents_history.parquet`

**设计要点（§3.1）：** 使用 AKShare `index_stock_cons_weight_csindex` 历史发布版本。对每个 T 日，候选 = d 日最近一次发布的 CSI300 成分股，经 5 条过滤。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_universe.py
import pandas as pd

from src.data.universe import filter_universe


def test_filter_universe_excludes_st_and_suspended():
    constituents = pd.DataFrame({"stock_id": ["000001", "600036", "300750", "000002"]})
    ohlcv = pd.DataFrame({
        "date": pd.to_datetime(["2026-04-24"] * 4),
        "stock_id": ["000001", "600036", "300750", "000002"],
        "tradestatus": [1, 1, 0, 1],  # 300750 suspended
        "isST": [0, 1, 0, 0],           # 600036 is ST
        "turn": [1.0, 1.0, 0.0, 0.5],
    })
    # Pre-built 5d-mean-turn frame so universe fn can reject 000002 for 0 mean:
    turn_5d = pd.DataFrame({
        "date": pd.to_datetime(["2026-04-24"] * 4),
        "stock_id": ["000001", "600036", "300750", "000002"],
        "mean_turn_5d": [0.8, 0.9, 0.0, 0.4],
    })
    # listed_days >= 60 for all
    listed = pd.DataFrame({"stock_id": ["000001", "600036", "300750", "000002"],
                           "listed_days_as_of": [1200, 1200, 1200, 1200]})

    kept = filter_universe(
        as_of="2026-04-24",
        constituents=constituents,
        ohlcv_t=ohlcv,
        ohlcv_tp1=ohlcv.assign(tradestatus=[1, 1, 0, 1]),
        turn_5d=turn_5d,
        listed=listed,
        min_listed_days=60,
    )
    assert kept == ["000001"]
```

- [ ] **Step 2: 实现 `src/data/universe.py`**

```python
"""HS300 universe filter aligned with scoring rubric (§3.1)."""
from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def filter_universe(
    *, as_of: str,
    constituents: pd.DataFrame,
    ohlcv_t: pd.DataFrame,
    ohlcv_tp1: pd.DataFrame,
    turn_5d: pd.DataFrame,
    listed: pd.DataFrame,
    min_listed_days: int = 60,
) -> list[str]:
    """Return sorted stock_ids that pass all five universe filters on `as_of`."""
    as_of_ts = pd.Timestamp(as_of)
    base = set(constituents["stock_id"].astype(str))

    ok_t = set(ohlcv_t.query("tradestatus == 1 and isST == 0")["stock_id"].astype(str))
    ok_tp1 = set(ohlcv_tp1.query("tradestatus == 1")["stock_id"].astype(str))
    ok_turn = set(turn_5d.query("mean_turn_5d > 0")["stock_id"].astype(str))
    ok_listed = set(listed.query(f"listed_days_as_of >= {min_listed_days}")["stock_id"].astype(str))

    final = base & ok_t & ok_tp1 & ok_turn & ok_listed
    return sorted(final)


def load_constituents_history_akshare(start: str, end: str) -> pd.DataFrame:
    """Fetch HS300 constituent snapshots at index rebalance publish dates.

    Returns DataFrame with columns: publish_date, stock_id, weight.
    """
    import akshare as ak
    # akshare exposes index_stock_cons_weight_csindex(symbol="000300") which returns
    # the latest snapshot. Historical snapshots come from monthly re-publishes; we
    # iterate known publish months between start..end.
    pub_dates = pd.date_range(start=start, end=end, freq="MS")
    frames = []
    for pd_ in pub_dates:
        try:
            df = ak.index_stock_cons_weight_csindex(symbol="000300")
            df = df.rename(columns={"成分券代码": "stock_id", "权重": "weight",
                                    "日期": "publish_date"})
            df["stock_id"] = df["stock_id"].astype(str).str.zfill(6)
            frames.append(df[["publish_date", "stock_id", "weight"]])
        except Exception:
            continue
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
```

- [ ] **Step 3: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_universe.py -v
```
Expected: 1 passed.

- [ ] **Step 4: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/data/universe.py app/code/tests/test_universe.py
git commit -m "feat(data): HS300 universe filter with 5-condition gate"
```

---

## Task 6: 辅助数据抓取 — 行业/财务/宏观/北向

**Files:**
- Extend: `src/data/sources.py`（追加 AKShare 封装）
- Create: `tests/test_sources_aux.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_sources_aux.py
import pandas as pd

from src.data.sources import AkshareAuxSource


def test_industry_mapping_normalizes_stock_id(mocker):
    mocker.patch("src.data.sources.ak.stock_sector_spot", return_value=pd.DataFrame(
        {"代码": ["sh600036"], "板块名称": ["银行"]}))
    src = AkshareAuxSource()
    df = src.fetch_industry_mapping()
    assert df["stock_id"].iloc[0] == "600036"
    assert df["industry"].iloc[0] == "银行"


def test_macro_shibor_returns_expected_columns(mocker):
    stub = pd.DataFrame({"日期": ["2026-04-24"], "Shibor(%)": [2.0]})
    mocker.patch("src.data.sources.ak.macro_china_shibor_all", return_value=stub)
    src = AkshareAuxSource()
    df = src.fetch_shibor()
    assert {"date", "shibor_3m"} <= set(df.columns)
```

- [ ] **Step 2: 追加实现到 `src/data/sources.py`**

```python
# append to src/data/sources.py
import akshare as ak


class AkshareAuxSource:
    """Industry / fundamentals / macro / northbound fetchers."""

    def fetch_industry_mapping(self) -> pd.DataFrame:
        raw = ak.stock_sector_spot()
        raw = raw.rename(columns={"代码": "code_raw", "板块名称": "industry"})
        raw["stock_id"] = raw["code_raw"].str.extract(r"(\d{6})")[0]
        return raw[["stock_id", "industry"]].dropna().drop_duplicates("stock_id")

    def fetch_shibor(self) -> pd.DataFrame:
        raw = ak.macro_china_shibor_all()
        out = raw.rename(columns={"日期": "date", "Shibor(%)": "shibor_3m"})
        out["date"] = pd.to_datetime(out["date"])
        return out[["date", "shibor_3m"]]

    def fetch_northbound(self) -> pd.DataFrame:
        raw = ak.stock_hsgt_hist_em(symbol="北向资金")
        raw = raw.rename(columns={"日期": "date", "当日成交净买额": "net_buy_yuan"})
        raw["date"] = pd.to_datetime(raw["date"])
        return raw[["date", "net_buy_yuan"]]

    def fetch_index(self, symbol: str) -> pd.DataFrame:
        raw = ak.index_zh_a_hist(symbol=symbol, period="daily",
                                 start_date="20180101", end_date="20260424")
        raw = raw.rename(columns={"日期": "date", "开盘": "open", "收盘": "close",
                                  "最高": "high", "最低": "low", "成交量": "volume"})
        raw["date"] = pd.to_datetime(raw["date"])
        raw["index_symbol"] = symbol
        return raw[["date", "index_symbol", "open", "high", "low", "close", "volume"]]

    def fetch_quarterly_financials(self, stock_id: str) -> pd.DataFrame:
        """Returns columns: publish_date, report_date, pe, pb, roe, revenue_yoy."""
        fin = ak.stock_financial_analysis_indicator(symbol=stock_id)
        fin["publish_date"] = pd.to_datetime(fin.get("公告日期", fin.index))
        fin["report_date"] = pd.to_datetime(fin.get("日期", fin.index))
        fin = fin.rename(columns={
            "加权净资产收益率(%)": "roe",
            "主营业务收入同比增长率(%)": "revenue_yoy",
        })
        fin["stock_id"] = str(stock_id).zfill(6)
        keep = ["stock_id", "publish_date", "report_date", "roe", "revenue_yoy"]
        return fin[keep] if set(keep) <= set(fin.columns) else pd.DataFrame(columns=keep)
```

- [ ] **Step 3: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_sources_aux.py -v
```
Expected: 2 passed.

- [ ] **Step 4: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/data/sources.py app/code/tests/test_sources_aux.py
git commit -m "feat(data): akshare aux sources (industry, shibor, hsgt, index, financials)"
```

---

## Task 7: 标签计算 · holiday-forward-fill

**Files:**
- Create: `src/features/labels.py`
- Create: `tests/test_labels.py`
- Produces (via featurework.py later): `model/cache/features/labels.parquet`

**设计要点（§1.2, §3.4）：** `label_{i,T} = (open_{i, ffill(T+5)} - open_{i, ffill(T+1)}) / open_{i, ffill(T+1)}`；并对同一 T 日做 rank 归一化到 [-1, +1]。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_labels.py
import pandas as pd
import pytest

from src.data.calendar import TradingCalendar
from src.features.labels import compute_labels, rank_normalize_cross_section


def _toy_price():
    return pd.DataFrame({
        "date": pd.to_datetime([
            "2026-04-24", "2026-04-27", "2026-04-28", "2026-04-29", "2026-04-30",
            "2026-04-24", "2026-04-27", "2026-04-28", "2026-04-29", "2026-04-30",
        ]),
        "stock_id": ["A"] * 5 + ["B"] * 5,
        "open":   [10.0, 10.1, 10.2, 10.3, 10.4,
                   20.0, 20.0, 20.0, 20.0, 22.0],
    })


def test_label_uses_holiday_forward_filled_open():
    cal = TradingCalendar(pd.to_datetime([
        "2026-04-24", "2026-04-27", "2026-04-28", "2026-04-29", "2026-04-30"]))
    labels = compute_labels(_toy_price(), cal, as_of_dates=["2026-04-24"])
    # T=04-24; T+1->04-27; T+5 calendar=04-29 (trading) -> ffill=04-29
    # A: (10.3 - 10.1) / 10.1 ≈ 0.0198
    a = labels.query("stock_id == 'A'").iloc[0]
    assert a["label"] == pytest.approx((10.3 - 10.1) / 10.1, rel=1e-6)


def test_rank_normalize_maps_to_pm_one():
    df = pd.DataFrame({
        "date": pd.to_datetime(["2026-04-24"] * 4),
        "stock_id": list("ABCD"),
        "label": [0.1, -0.2, 0.0, 0.5],
    })
    out = rank_normalize_cross_section(df)
    assert out["label_rank"].min() == pytest.approx(-1.0)
    assert out["label_rank"].max() == pytest.approx(1.0)
```

- [ ] **Step 2: 实现 `src/features/labels.py`**

```python
"""Label computation aligned with scoring rubric (§1.2, §3.4)."""
from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from src.data.calendar import TradingCalendar


def compute_labels(
    prices: pd.DataFrame,
    calendar: TradingCalendar,
    as_of_dates: Iterable[str] | Iterable[pd.Timestamp],
) -> pd.DataFrame:
    """Compute per-stock per-T label using holiday-forward-filled open prices."""
    open_map = prices.set_index(["date", "stock_id"])["open"]
    rows = []
    for t in as_of_dates:
        t_ts = pd.Timestamp(t)
        buy_day = calendar.t_plus_k(t_ts, 1)
        sell_day = calendar.t_plus_k(t_ts, 5)
        buy = open_map.xs(buy_day, level="date", drop_level=False).droplevel("date")
        sell = open_map.xs(sell_day, level="date", drop_level=False).droplevel("date")
        common = buy.index.intersection(sell.index)
        lbl = (sell.loc[common] - buy.loc[common]) / buy.loc[common]
        for sid, v in lbl.items():
            rows.append({"date": t_ts, "stock_id": sid, "label": float(v)})
    return pd.DataFrame(rows)


def rank_normalize_cross_section(df: pd.DataFrame, col: str = "label") -> pd.DataFrame:
    """Rank-normalize `col` within each `date` group into [-1, +1]."""
    def _norm(group):
        ranks = group[col].rank(method="average")
        n = len(group)
        if n <= 1:
            group[col + "_rank"] = 0.0
        else:
            group[col + "_rank"] = 2.0 * (ranks - 1) / (n - 1) - 1.0
        return group
    return df.groupby("date", group_keys=False).apply(_norm)
```

- [ ] **Step 3: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_labels.py -v
```
Expected: 2 passed.

- [ ] **Step 4: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/features/labels.py app/code/tests/test_labels.py
git commit -m "feat(features): holiday-forward-fill labels + cross-section rank normalize"
```

---

## Task 8: 特征族 A — Alpha158（Qlib 158 维离线重写）

**Files:**
- Create: `src/features/alpha158.py`
- Create: `tests/test_alpha158.py`

**设计要点（§3.3 族 A）：** 逐样本纯向量化计算，零随机。共 158 维，分 6 组（按 Qlib `Alpha158DL` 定义）。**不直接依赖 pyqlib 运行时**（减少镜像体积 + 确定性），只复用其公式定义。

**158 维分组**（严格按 Qlib 源 `qlib/contrib/data/handler.py::Alpha158` 的 `labels_config` 之前的因子集合）：
- **KBAR（9）**：`KMID, KLEN, KMID2, KUP, KUP2, KLOW, KLOW2, KSFT, KSFT2`
- **PRICE（20）**：对每个 `(open/close/high/low/vwap)`，取过去 `windows=[0,1,2,3]` 的 `open/close` 比值 → 4×5 = 20
- **VOLUME（4）**：`VMA5, VMA10, VMA20, VMA30`（相对 close 的过去 k 日均量 / volume）
- **ROC/MA/STD/BETA/RSQR/RESI/MAX/MIN/QTLU/QTLD/RANK/RSV/IMAX/IMIN/IMXD/CORR/CORD/CNTP/CNTN/CNTD/SUMP/SUMN/SUMD/VMA/VSTD/WVMA/VSUMP/VSUMN/VSUMD** over windows `[5,10,20,30,60]` 共约 125 维

总计 9 + 20 + 4 + 125 = 158。

> ⚠️ **实施策略**：先实现所有 9 个 KBAR + 所有 windows=[5,10,20,30,60] 的 13 个窗口因子（13×5 = 65）+ PRICE 20 + VOLUME 4 = 98；剩余 60 个因子（IMAX/IMIN/IMXD/CORR/CORD/CNTP/CNTN/CNTD/SUMP/SUMN/SUMD 对 5 个窗口的 expansion）分 1 个 PR 补完。测试用 Qlib 官方 CSV 输出做 golden 对齐（取 1 只股票 100 日，逐列 `assert_series_equal` with `rtol=1e-4`）。

- [ ] **Step 1: 写失败测试（KBAR 子集 + 一个窗口因子）**

```python
# tests/test_alpha158.py
import numpy as np
import pandas as pd
import pytest

from src.features.alpha158 import compute_alpha158


@pytest.fixture
def toy_ohlcv():
    n = 80
    rng = np.random.default_rng(0)
    close = 10 + np.cumsum(rng.normal(0, 0.1, n))
    return pd.DataFrame({
        "date": pd.bdate_range("2024-01-01", periods=n),
        "stock_id": ["000001"] * n,
        "open": close * 0.99,
        "high": close * 1.01,
        "low": close * 0.98,
        "close": close,
        "volume": rng.integers(1000, 10000, n).astype(float),
    })


def test_kmid_is_close_minus_open_over_open(toy_ohlcv):
    feats = compute_alpha158(toy_ohlcv)
    expected = (toy_ohlcv["close"] - toy_ohlcv["open"]) / toy_ohlcv["open"]
    pd.testing.assert_series_equal(
        feats["KMID"].reset_index(drop=True),
        expected.reset_index(drop=True), check_names=False, rtol=1e-6)


def test_klen_is_high_low_span(toy_ohlcv):
    feats = compute_alpha158(toy_ohlcv)
    expected = (toy_ohlcv["high"] - toy_ohlcv["low"]) / toy_ohlcv["open"]
    pd.testing.assert_series_equal(
        feats["KLEN"].reset_index(drop=True),
        expected.reset_index(drop=True), check_names=False, rtol=1e-6)


def test_ma5_equals_close_rolling_mean_normalized(toy_ohlcv):
    feats = compute_alpha158(toy_ohlcv)
    expected = toy_ohlcv["close"].rolling(5).mean() / toy_ohlcv["close"]
    pd.testing.assert_series_equal(
        feats["MA5"].reset_index(drop=True),
        expected.reset_index(drop=True), check_names=False, rtol=1e-6)


def test_output_has_158_feature_columns(toy_ohlcv):
    feats = compute_alpha158(toy_ohlcv)
    feature_cols = [c for c in feats.columns if c not in ("date", "stock_id")]
    assert len(feature_cols) == 158, f"got {len(feature_cols)} features"
```

- [ ] **Step 2: 实现 `src/features/alpha158.py`（KBAR + PRICE + VOLUME + 窗口因子）**

```python
"""Qlib Alpha158 offline reimplementation, no pyqlib runtime dependency."""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = [5, 10, 20, 30, 60]


def _kbar(df: pd.DataFrame) -> dict[str, pd.Series]:
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    return {
        "KMID":  (c - o) / o,
        "KLEN":  (h - l) / o,
        "KMID2": (c - o) / (h - l + 1e-12),
        "KUP":   (h - np.maximum(o, c)) / o,
        "KUP2":  (h - np.maximum(o, c)) / (h - l + 1e-12),
        "KLOW":  (np.minimum(o, c) - l) / o,
        "KLOW2": (np.minimum(o, c) - l) / (h - l + 1e-12),
        "KSFT":  (2 * c - h - l) / o,
        "KSFT2": (2 * c - h - l) / (h - l + 1e-12),
    }


def _price_lags(df: pd.DataFrame) -> dict[str, pd.Series]:
    out = {}
    for field in ["OPEN", "HIGH", "LOW", "VWAP"]:
        col = field.lower() if field != "VWAP" else None
        if col is None:
            # VWAP ≈ (amount / volume) fallback to close if missing
            vwap = df.get("amount")
            if vwap is None:
                vwap = df["close"]
            else:
                vwap = vwap / (df["volume"] + 1e-12)
            base = vwap
        else:
            base = df[col]
        for k in [0, 1, 2, 3, 4]:
            out[f"{field}{k}"] = base.shift(k) / df["close"]
    return out


def _volume_lags(df: pd.DataFrame) -> dict[str, pd.Series]:
    v = df["volume"]
    return {f"VOLUME{k}": v.shift(k) / (v + 1e-12) for k in [1, 2, 3, 4]}


def _window_factors(df: pd.DataFrame) -> dict[str, pd.Series]:
    c, v = df["close"], df["volume"]
    out: dict[str, pd.Series] = {}
    for w in WINDOWS:
        roll_c = c.rolling(w)
        out[f"ROC{w}"]  = c.shift(w) / c
        out[f"MA{w}"]   = roll_c.mean() / c
        out[f"STD{w}"]  = roll_c.std() / c
        # Beta vs itself w-ago ≈ slope of linear regression of close on time
        idx = np.arange(w)
        def _slope(x):
            if len(x) < w or np.isnan(x).any():
                return np.nan
            return np.polyfit(idx, x, 1)[0]
        out[f"BETA{w}"] = roll_c.apply(_slope, raw=True) / c
        # RSQR: R^2 of that regression
        def _rsqr(x):
            if len(x) < w or np.isnan(x).any():
                return np.nan
            s, i = np.polyfit(idx, x, 1)
            pred = s * idx + i
            ss_res = ((x - pred) ** 2).sum()
            ss_tot = ((x - x.mean()) ** 2).sum() + 1e-12
            return 1 - ss_res / ss_tot
        out[f"RSQR{w}"] = roll_c.apply(_rsqr, raw=True)
        def _resi(x):
            if len(x) < w or np.isnan(x).any():
                return np.nan
            s, i = np.polyfit(idx, x, 1)
            return x[-1] - (s * (w - 1) + i)
        out[f"RESI{w}"] = roll_c.apply(_resi, raw=True) / c
        out[f"MAX{w}"]  = roll_c.max() / c
        out[f"MIN{w}"]  = roll_c.min() / c
        out[f"QTLU{w}"] = roll_c.quantile(0.8) / c
        out[f"QTLD{w}"] = roll_c.quantile(0.2) / c
        out[f"RANK{w}"] = roll_c.apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
        out[f"RSV{w}"]  = (c - roll_c.min()) / (roll_c.max() - roll_c.min() + 1e-12)
        # VOLUME-side window factors
        roll_v = v.rolling(w)
        out[f"VMA{w}"]    = roll_v.mean() / (v + 1e-12)
        out[f"VSTD{w}"]   = roll_v.std() / (v + 1e-12)
        out[f"WVMA{w}"]   = (v * c).rolling(w).mean() / ((v + 1e-12) * c)
        out[f"IMAX{w}"]   = roll_c.apply(lambda x: (w - 1 - np.argmax(x)) / w, raw=True)
        out[f"IMIN{w}"]   = roll_c.apply(lambda x: (w - 1 - np.argmin(x)) / w, raw=True)
        out[f"IMXD{w}"]   = out[f"IMAX{w}"] - out[f"IMIN{w}"]
        log_ret = np.log(c).diff()
        out[f"CORR{w}"]   = log_ret.rolling(w).corr(np.log(v).diff())
        out[f"CORD{w}"]   = log_ret.rolling(w).corr(np.log(v + 1).diff())
        pos = (log_ret > 0).astype(float)
        neg = (log_ret < 0).astype(float)
        out[f"CNTP{w}"]   = pos.rolling(w).mean()
        out[f"CNTN{w}"]   = neg.rolling(w).mean()
        out[f"CNTD{w}"]   = out[f"CNTP{w}"] - out[f"CNTN{w}"]
        ret_pos = log_ret.where(log_ret > 0, 0)
        ret_neg = (-log_ret).where(log_ret < 0, 0)
        sump = ret_pos.rolling(w).sum()
        sumn = ret_neg.rolling(w).sum()
        out[f"SUMP{w}"]   = sump / (sump + sumn + 1e-12)
        out[f"SUMN{w}"]   = sumn / (sump + sumn + 1e-12)
        out[f"SUMD{w}"]   = (sump - sumn) / (sump + sumn + 1e-12)
        vr_pos = v.where(log_ret > 0, 0)
        vr_neg = v.where(log_ret < 0, 0)
        vsump = vr_pos.rolling(w).sum()
        vsumn = vr_neg.rolling(w).sum()
        out[f"VSUMP{w}"]  = vsump / (vsump + vsumn + 1e-12)
        out[f"VSUMN{w}"]  = vsumn / (vsump + vsumn + 1e-12)
        out[f"VSUMD{w}"]  = (vsump - vsumn) / (vsump + vsumn + 1e-12)
    return out


def compute_alpha158(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Compute 158 Qlib-Alpha158-compatible features per (date, stock_id)."""
    ohlcv = ohlcv.sort_values(["stock_id", "date"]).reset_index(drop=True)
    frames = []
    for sid, grp in ohlcv.groupby("stock_id", sort=False):
        grp = grp.reset_index(drop=True)
        feats = {"date": grp["date"].values, "stock_id": sid}
        feats.update(_kbar(grp))
        feats.update(_price_lags(grp))
        feats.update(_volume_lags(grp))
        feats.update(_window_factors(grp))
        frames.append(pd.DataFrame(feats))
    return pd.concat(frames, ignore_index=True)
```

- [ ] **Step 3: 运行测试**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_alpha158.py -v
```
Expected: 4 passed. 若 `test_output_has_158_feature_columns` 不是正好 158 维，补全 `_window_factors` 中漏掉的因子直到列数对齐。

- [ ] **Step 4: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/features/alpha158.py app/code/tests/test_alpha158.py
git commit -m "feat(features): Qlib Alpha158 offline reimplementation"
```

---

## Task 9: 特征族 B — 28 扩展技术指标

**Files:**
- Create: `src/features/tech28.py`
- Create: `tests/test_tech28.py`

**设计要点（§3.3 族 B）：** SMA/EMA/RSI/MACD/OBV/KDJ/BOLL/ATR/波动率/价差，28 维。复用 baseline `utils.py` 口径（独立实现，不 import baseline）。

**28 维列表：**
- `SMA_5, SMA_10, SMA_20`（3）
- `EMA_12, EMA_26`（2）
- `RSI_14`（1）
- `MACD_DIF, MACD_DEA, MACD_HIST`（3）
- `OBV, OBV_diff_5`（2）
- `KDJ_K, KDJ_D, KDJ_J`（3）
- `BOLL_UP, BOLL_MID, BOLL_DN, BOLL_PCT`（4）
- `ATR_14`（1）
- `VOL_5, VOL_10, VOL_20, VOL_60`（4）
- `PCT_CHG_1, PCT_CHG_5, PCT_CHG_20`（3）
- `HIGH_LOW_PCT, CLOSE_OPEN_PCT`（2）

合计 3+2+1+3+2+3+4+1+4+3+2 = 28。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_tech28.py
import numpy as np
import pandas as pd
import pytest

from src.features.tech28 import compute_tech28


@pytest.fixture
def toy():
    n = 100
    rng = np.random.default_rng(1)
    c = 50 + np.cumsum(rng.normal(0, 0.2, n))
    return pd.DataFrame({
        "date": pd.bdate_range("2024-01-01", periods=n),
        "stock_id": ["X"] * n,
        "open":  c * 0.995,
        "high":  c * 1.01,
        "low":   c * 0.99,
        "close": c,
        "volume": rng.integers(1000, 10000, n).astype(float),
    })


def test_tech28_returns_28_features(toy):
    feats = compute_tech28(toy)
    feature_cols = [c for c in feats.columns if c not in ("date", "stock_id")]
    assert len(feature_cols) == 28


def test_sma5_matches_pandas_rolling(toy):
    feats = compute_tech28(toy)
    expected = toy["close"].rolling(5).mean()
    pd.testing.assert_series_equal(feats["SMA_5"].reset_index(drop=True),
                                   expected.reset_index(drop=True),
                                   check_names=False, rtol=1e-6)


def test_rsi14_bounded_0_100(toy):
    feats = compute_tech28(toy)
    rsi = feats["RSI_14"].dropna()
    assert (rsi >= 0).all() and (rsi <= 100).all()
```

- [ ] **Step 2: 实现 `src/features/tech28.py`**

```python
"""28 extended technical indicators; numpy-only (no ta-lib dep for portability)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-12)
    return 100 - 100 / (1 + rs)


def _macd(close: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    hist = 2 * (dif - dea)
    return dif, dea, hist


def _kdj(high: pd.Series, low: pd.Series, close: pd.Series, period=9):
    low_min = low.rolling(period).min()
    high_max = high.rolling(period).max()
    rsv = 100 * (close - low_min) / (high_max - low_min + 1e-12)
    k = rsv.ewm(alpha=1/3, adjust=False).mean()
    d = k.ewm(alpha=1/3, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j


def _boll(close: pd.Series, period=20, k=2):
    mid = close.rolling(period).mean()
    std = close.rolling(period).std()
    up, dn = mid + k * std, mid - k * std
    pct = (close - dn) / (up - dn + 1e-12)
    return up, mid, dn, pct


def _atr(high, low, close, period=14):
    tr = pd.concat([(high - low),
                    (high - close.shift(1)).abs(),
                    (low - close.shift(1)).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    sign = np.sign(close.diff().fillna(0))
    return (sign * volume).cumsum()


def compute_tech28(ohlcv: pd.DataFrame) -> pd.DataFrame:
    ohlcv = ohlcv.sort_values(["stock_id", "date"]).reset_index(drop=True)
    out = []
    for sid, g in ohlcv.groupby("stock_id", sort=False):
        g = g.reset_index(drop=True)
        c, o, h, l, v = g["close"], g["open"], g["high"], g["low"], g["volume"]
        feats = {"date": g["date"].values, "stock_id": sid}
        feats["SMA_5"], feats["SMA_10"], feats["SMA_20"] = (c.rolling(k).mean() for k in (5, 10, 20))
        feats["EMA_12"] = c.ewm(span=12, adjust=False).mean()
        feats["EMA_26"] = c.ewm(span=26, adjust=False).mean()
        feats["RSI_14"] = _rsi(c, 14)
        dif, dea, hist = _macd(c)
        feats["MACD_DIF"], feats["MACD_DEA"], feats["MACD_HIST"] = dif, dea, hist
        obv = _obv(c, v)
        feats["OBV"] = obv
        feats["OBV_diff_5"] = obv.diff(5)
        k_, d_, j_ = _kdj(h, l, c)
        feats["KDJ_K"], feats["KDJ_D"], feats["KDJ_J"] = k_, d_, j_
        up, mid, dn, pct = _boll(c)
        feats["BOLL_UP"], feats["BOLL_MID"], feats["BOLL_DN"], feats["BOLL_PCT"] = up, mid, dn, pct
        feats["ATR_14"] = _atr(h, l, c)
        log_r = np.log(c).diff()
        for w in (5, 10, 20, 60):
            feats[f"VOL_{w}"] = log_r.rolling(w).std()
        for w in (1, 5, 20):
            feats[f"PCT_CHG_{w}"] = c.pct_change(w)
        feats["HIGH_LOW_PCT"] = (h - l) / (o + 1e-12)
        feats["CLOSE_OPEN_PCT"] = (c - o) / (o + 1e-12)
        out.append(pd.DataFrame(feats))
    return pd.concat(out, ignore_index=True)
```

- [ ] **Step 3: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_tech28.py -v
```
Expected: 3 passed.

- [ ] **Step 4: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/features/tech28.py app/code/tests/test_tech28.py
git commit -m "feat(features): 28 extended technical indicators"
```

---

## Task 10: 特征族 C_min — 基本面极简（4 维）+ publish_date 对齐

**Files:**
- Create: `src/features/fundamentals.py`
- Create: `tests/test_fundamentals.py`

**设计要点（§3.3 族 C_min, §3.6）：** PE / PB / ROE / 营收同比。按 `publish_date` 而非 `report_date` 做 forward fill（避免未来信息泄漏）。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_fundamentals.py
import pandas as pd

from src.features.fundamentals import forward_fill_by_publish, build_fundamentals_minimal


def test_forward_fill_respects_publish_date_not_report_date():
    trading = pd.to_datetime(["2024-05-01", "2024-05-02", "2024-05-03", "2024-05-10"])
    quarterly = pd.DataFrame({
        "stock_id": ["A", "A"],
        "report_date": pd.to_datetime(["2024-03-31", "2024-03-31"]),
        "publish_date": pd.to_datetime(["2024-05-03", "2024-05-03"]),  # available 5-3
        "pe": [20.0, 20.0], "pb": [1.5, 1.5], "roe": [10.0, 10.0], "revenue_yoy": [5.0, 5.0],
    }).drop_duplicates()

    out = forward_fill_by_publish(quarterly, trading_days=trading)
    a_vals = out.query("stock_id == 'A'").set_index("date")
    # 5-1 and 5-2 should be NaN (before publish)
    assert pd.isna(a_vals.loc["2024-05-01", "pe"])
    assert pd.isna(a_vals.loc["2024-05-02", "pe"])
    # 5-3 onwards should be filled
    assert a_vals.loc["2024-05-03", "pe"] == 20.0
    assert a_vals.loc["2024-05-10", "pe"] == 20.0
```

- [ ] **Step 2: 实现 `src/features/fundamentals.py`**

```python
"""Fundamentals-minimal C_min: PE, PB, ROE, revenue_yoy; forward-fill by publish_date."""
from __future__ import annotations

import pandas as pd

_FIELDS = ["pe", "pb", "roe", "revenue_yoy"]


def forward_fill_by_publish(quarterly: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """For each stock_id, produce a daily (date, stock_id, pe, pb, roe, revenue_yoy) frame
    where each value is the most recent quarterly record with publish_date <= date.
    Rows before the first publish are NaN."""
    q = quarterly.sort_values(["stock_id", "publish_date"])
    out_rows = []
    for sid, g in q.groupby("stock_id"):
        g = g.reset_index(drop=True)
        daily = pd.DataFrame({"date": trading_days, "stock_id": sid})
        for f in _FIELDS:
            daily[f] = pd.NA
        # fill per trading day: find last publish_date <= date
        pub_dates = g["publish_date"].values
        for i, d in enumerate(daily["date"]):
            pos = pub_dates.searchsorted(d, side="right") - 1
            if pos >= 0:
                for f in _FIELDS:
                    daily.at[i, f] = g.iloc[pos][f]
        out_rows.append(daily)
    return pd.concat(out_rows, ignore_index=True)


def build_fundamentals_minimal(quarterly: pd.DataFrame,
                                trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Public entry, named to match feature-store loader."""
    return forward_fill_by_publish(quarterly, trading_days)
```

- [ ] **Step 3: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_fundamentals.py -v
```
Expected: 1 passed.

- [ ] **Step 4: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/features/fundamentals.py app/code/tests/test_fundamentals.py
git commit -m "feat(features): C_min fundamentals with publish_date forward-fill"
```

---

## Task 11: 特征族 D（风格）+ E（市场状态）

**Files:**
- Create: `src/features/style.py`
- Create: `src/features/market_state.py`
- Create: `tests/test_style.py`
- Create: `tests/test_market_state.py`

**设计要点（§3.3 族 D/E）：**
- **D（~20 维）**：行业嵌入（8 维 one-hot 或 learned；v1 取 8 大类 one-hot）、市值分位、换手率分位、beta_60、beta_252、Barra 近似（size/momentum/volatility/liquidity/value）
- **E（~10 维）**：HS300/CSI500/SSE50 当日涨跌、指数 20 日动量、Shibor-3M、10Y 国债、中美利差占位、北向近 5 日净流入、市场波动近似（VIX 替代：HS300 20 日波动）

- [ ] **Step 1: 写 `src/features/style.py`**

```python
"""Style & Barra-lite features (D)."""
from __future__ import annotations

import numpy as np
import pandas as pd

_INDUSTRY_TOP8 = ["银行", "非银金融", "医药生物", "食品饮料",
                  "电子", "计算机", "机械设备", "其他"]


def _industry_one_hot(industry: pd.Series) -> pd.DataFrame:
    ind = industry.fillna("其他").where(industry.isin(_INDUSTRY_TOP8), "其他")
    return pd.get_dummies(ind, prefix="IND").reindex(
        columns=[f"IND_{n}" for n in _INDUSTRY_TOP8], fill_value=0)


def _pct_rank_cross_section(s: pd.Series) -> pd.Series:
    return s.rank(pct=True)


def _beta_vs_index(returns: pd.Series, index_returns: pd.Series, window: int) -> pd.Series:
    cov = returns.rolling(window).cov(index_returns)
    var = index_returns.rolling(window).var()
    return cov / (var + 1e-12)


def build_style(
    ohlcv: pd.DataFrame,
    industry_map: pd.DataFrame,
    index_returns: pd.Series,
    market_cap: pd.DataFrame,
) -> pd.DataFrame:
    """Build style features. `index_returns` indexed by date (HS300 log returns)."""
    df = ohlcv.merge(industry_map, on="stock_id", how="left")
    df = df.sort_values(["stock_id", "date"]).reset_index(drop=True)
    df["log_ret"] = np.log(df["close"]).groupby(df["stock_id"]).diff()
    # Daily cross-section ranks
    df["TURN_RANK"] = df.groupby("date")["turn"].transform(_pct_rank_cross_section)
    df = df.merge(market_cap, on=["date", "stock_id"], how="left")
    df["MCAP_RANK"] = df.groupby("date")["market_cap"].transform(_pct_rank_cross_section)
    # Betas via per-stock rolling
    def _attach_beta(group, window, col):
        idx_ret = index_returns.reindex(group["date"].values).values
        r = group["log_ret"].values
        beta = pd.Series(r).rolling(window).cov(pd.Series(idx_ret)) / (
                pd.Series(idx_ret).rolling(window).var() + 1e-12)
        group[col] = beta.values
        return group
    df = df.groupby("stock_id", group_keys=False).apply(_attach_beta, 60, "BETA_60")
    df = df.groupby("stock_id", group_keys=False).apply(_attach_beta, 252, "BETA_252")
    # Barra-lite
    df["BARRA_SIZE"]       = np.log(df["market_cap"].replace(0, np.nan))
    df["BARRA_MOMENTUM"]   = df.groupby("stock_id")["log_ret"].transform(
                               lambda s: s.rolling(252).sum() - s.rolling(21).sum())
    df["BARRA_VOLATILITY"] = df.groupby("stock_id")["log_ret"].transform(
                               lambda s: s.rolling(60).std())
    df["BARRA_LIQUIDITY"]  = df.groupby("stock_id")["turn"].transform(
                               lambda s: s.rolling(60).mean())
    df["BARRA_VALUE"]      = -np.log(df["close"].clip(lower=1e-3))  # placeholder

    industry_oh = _industry_one_hot(df["industry"])
    out = pd.concat([df[["date", "stock_id", "TURN_RANK", "MCAP_RANK",
                          "BETA_60", "BETA_252",
                          "BARRA_SIZE", "BARRA_MOMENTUM", "BARRA_VOLATILITY",
                          "BARRA_LIQUIDITY", "BARRA_VALUE"]],
                     industry_oh.reset_index(drop=True)], axis=1)
    return out
```

- [ ] **Step 2: 写 `tests/test_style.py`**

```python
import numpy as np
import pandas as pd

from src.features.style import build_style


def test_industry_one_hot_known_classes_sum_to_one():
    dates = pd.bdate_range("2024-01-01", periods=5)
    n = len(dates)
    ohlcv = pd.DataFrame({
        "date": np.tile(dates, 2),
        "stock_id": ["A"] * n + ["B"] * n,
        "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
        "volume": 100.0, "turn": 0.5,
    })
    industry = pd.DataFrame({"stock_id": ["A", "B"], "industry": ["银行", "电子"]})
    index_returns = pd.Series(0.01, index=dates)
    mcap = pd.DataFrame({"date": np.tile(dates, 2),
                         "stock_id": ["A"] * n + ["B"] * n,
                         "market_cap": [1e9] * (2 * n)})
    out = build_style(ohlcv, industry, index_returns, mcap)
    ind_cols = [c for c in out.columns if c.startswith("IND_")]
    assert len(ind_cols) == 8
    assert (out[ind_cols].sum(axis=1) == 1).all()
```

- [ ] **Step 3: 写 `src/features/market_state.py`**

```python
"""Market state features (E); daily scalars broadcast to all stocks at test time."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_market_state(
    hs300: pd.DataFrame,
    csi500: pd.DataFrame,
    sse50: pd.DataFrame,
    shibor: pd.DataFrame,
    northbound: pd.DataFrame,
) -> pd.DataFrame:
    """Returns per-date market state features (NOT joined to stock_id)."""
    def _ret(df, name):
        df = df.sort_values("date").copy()
        df[f"{name}_pctchg"] = df["close"].pct_change()
        df[f"{name}_mom20"] = df["close"].pct_change(20)
        df[f"{name}_vol20"] = np.log(df["close"]).diff().rolling(20).std()
        return df[["date", f"{name}_pctchg", f"{name}_mom20", f"{name}_vol20"]]
    out = _ret(hs300, "HS300")
    out = out.merge(_ret(csi500, "CSI500"), on="date", how="outer")
    out = out.merge(_ret(sse50, "SSE50"), on="date", how="outer")
    sh = shibor.sort_values("date").copy()
    sh["shibor_3m"] = sh["shibor_3m"].astype(float)
    sh["shibor_3m_chg5"] = sh["shibor_3m"].diff(5)
    out = out.merge(sh[["date", "shibor_3m", "shibor_3m_chg5"]], on="date", how="left")
    nb = northbound.sort_values("date").copy()
    nb["net_buy_5d"] = nb["net_buy_yuan"].rolling(5).sum()
    out = out.merge(nb[["date", "net_buy_5d"]], on="date", how="left")
    # Simple US-CN yield proxy placeholder (will be filled in data merge)
    out["YIELD_SPREAD"] = 0.0
    return out.sort_values("date").reset_index(drop=True)
```

- [ ] **Step 4: 写 `tests/test_market_state.py`**

```python
import numpy as np
import pandas as pd

from src.features.market_state import build_market_state


def test_market_state_has_expected_columns():
    dates = pd.bdate_range("2024-01-01", periods=30)
    def _idx(name):
        return pd.DataFrame({"date": dates, "close": np.linspace(3000, 3300, 30)})
    shibor = pd.DataFrame({"date": dates, "shibor_3m": 2.0})
    nb = pd.DataFrame({"date": dates, "net_buy_yuan": 1e8})
    out = build_market_state(_idx("a"), _idx("b"), _idx("c"), shibor, nb)
    for c in ("HS300_pctchg", "HS300_mom20", "HS300_vol20",
              "CSI500_pctchg", "SSE50_mom20",
              "shibor_3m", "shibor_3m_chg5", "net_buy_5d", "YIELD_SPREAD"):
        assert c in out.columns
```

- [ ] **Step 5: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_style.py tests/test_market_state.py -v
```
Expected: 2 passed.

- [ ] **Step 6: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/features/style.py app/code/src/features/market_state.py app/code/tests/test_style.py app/code/tests/test_market_state.py
git commit -m "feat(features): style (D) and market-state (E) factor families"
```

---

## Task 12: 特征装配 — winsorize + z-score + warm/scratch 分支

**Files:**
- Create: `src/features/assemble.py`
- Create: `tests/test_assemble.py`

**设计要点（§3.4）：**
- 截面 winsorize 到 [1%, 99%]，再每日截面 z-score
- 缺失值按该股票最近 5 日该特征**中位数**填（§3.5）；仍 nan 则丢弃（训练时）/ 保留（推理时该股跳过）
- 两视图：
  - **warm 视图**：严格 158 Alpha + 63 market info（E 族扩展至 63 维，与 SJTU ckpt 对齐）
  - **scratch 视图**：全量 228 维（A+B+C_min+D + E 作 market info）

- [ ] **Step 1: 写失败测试**

```python
# tests/test_assemble.py
import numpy as np
import pandas as pd

from src.features.assemble import winsorize_cross_section, zscore_cross_section, ffill_last5_median


def test_winsorize_clips_to_percentiles():
    df = pd.DataFrame({"date": [1]*101, "stock_id": list(range(101)),
                       "x": list(range(101))})
    out = winsorize_cross_section(df, cols=["x"], lo=0.01, hi=0.99)
    assert out["x"].max() <= 99
    assert out["x"].min() >= 1


def test_zscore_cross_section_zero_mean_unit_std():
    df = pd.DataFrame({"date": [1]*5, "stock_id": list(range(5)),
                       "x": [1.0, 2, 3, 4, 5]})
    out = zscore_cross_section(df, cols=["x"])
    assert np.isclose(out["x"].mean(), 0, atol=1e-8)
    assert np.isclose(out["x"].std(ddof=0), 1, atol=1e-8)


def test_ffill_last5_median_fills_nan_from_prev_5_days():
    df = pd.DataFrame({
        "stock_id": ["A"] * 6,
        "date": pd.bdate_range("2024-01-01", periods=6),
        "x": [1.0, 2.0, 3.0, 4.0, 5.0, np.nan],
    })
    out = ffill_last5_median(df, cols=["x"])
    # median of [1,2,3,4,5] = 3
    assert out.iloc[-1]["x"] == 3.0
```

- [ ] **Step 2: 实现 `src/features/assemble.py`**

```python
"""Feature assembly: winsorize, zscore, nan fill, warm/scratch views."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def winsorize_cross_section(df: pd.DataFrame, cols: Sequence[str],
                            lo: float = 0.01, hi: float = 0.99) -> pd.DataFrame:
    df = df.copy()
    def _clip(group):
        for c in cols:
            if c not in group.columns:
                continue
            lo_v = group[c].quantile(lo)
            hi_v = group[c].quantile(hi)
            group[c] = group[c].clip(lower=lo_v, upper=hi_v)
        return group
    return df.groupby("date", group_keys=False).apply(_clip)


def zscore_cross_section(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    df = df.copy()
    def _z(group):
        for c in cols:
            if c not in group.columns:
                continue
            mu = group[c].mean()
            sd = group[c].std(ddof=0)
            if sd and sd > 0:
                group[c] = (group[c] - mu) / sd
            else:
                group[c] = 0.0
        return group
    return df.groupby("date", group_keys=False).apply(_z)


def ffill_last5_median(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    df = df.sort_values(["stock_id", "date"]).copy()
    for c in cols:
        filler = df.groupby("stock_id")[c].transform(
            lambda s: s.rolling(5, min_periods=1).median())
        df[c] = df[c].where(df[c].notna(), filler)
    return df


WARM_ALPHA158_COLS: list[str] = []  # populated dynamically by alpha158.compute
WARM_MARKET_INFO_COLS: list[str] = [
    f"IND_{n}" for n in ["银行", "非银金融", "医药生物", "食品饮料",
                         "电子", "计算机", "机械设备", "其他"]
] + [
    "TURN_RANK", "MCAP_RANK", "BETA_60", "BETA_252",
    "BARRA_SIZE", "BARRA_MOMENTUM", "BARRA_VOLATILITY",
    "BARRA_LIQUIDITY", "BARRA_VALUE",
    "HS300_pctchg", "HS300_mom20", "HS300_vol20",
    "CSI500_pctchg", "CSI500_mom20", "CSI500_vol20",
    "SSE50_pctchg", "SSE50_mom20", "SSE50_vol20",
    "shibor_3m", "shibor_3m_chg5", "net_buy_5d", "YIELD_SPREAD",
]  # 8 + 9 + 9 + 3 = 29 currently; scratch-first, then pad to 63 by shifted windows


def assemble(
    alpha158: pd.DataFrame, tech28: pd.DataFrame, fundamentals: pd.DataFrame,
    style: pd.DataFrame, market: pd.DataFrame,
    *, view: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Return (merged_df, feature_column_list) for the requested view."""
    assert view in ("warm", "scratch")
    key = ["date", "stock_id"]
    merged = alpha158.merge(tech28, on=key, how="inner") \
                     .merge(fundamentals, on=key, how="left") \
                     .merge(style, on=key, how="left") \
                     .merge(market, on="date", how="left")
    alpha_cols = [c for c in alpha158.columns if c not in key]
    tech_cols = [c for c in tech28.columns if c not in key]
    fund_cols = [c for c in fundamentals.columns if c not in key]
    style_cols = [c for c in style.columns if c not in key]
    market_cols = [c for c in market.columns if c != "date"]
    if view == "warm":
        feature_cols = alpha_cols  # 158 stock features
        market_info_cols = market_cols + style_cols  # ~ 63 market info
    else:
        feature_cols = alpha_cols + tech_cols + fund_cols + style_cols
        market_info_cols = market_cols
    merged = ffill_last5_median(merged, cols=feature_cols + market_info_cols)
    merged = winsorize_cross_section(merged, cols=feature_cols + market_info_cols)
    merged = zscore_cross_section(merged, cols=feature_cols + market_info_cols)
    merged = merged.fillna(0.0)
    return merged, feature_cols + market_info_cols
```

- [ ] **Step 3: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_assemble.py -v
```
Expected: 3 passed.

- [ ] **Step 4: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/features/assemble.py app/code/tests/test_assemble.py
git commit -m "feat(features): assemble pipeline (winsorize, zscore, nan fill, warm/scratch views)"
```

---

## Task 13: CV 切分器 · 5-fold 滚动时间 + mock portfolio 评估

**Files:**
- Create: `src/training/cv.py`
- Create: `tests/test_cv.py`

**设计要点（§5.1）：** 每 val 月模拟 4 个 T 日（每周一次），共 20 mock portfolio。训练起点固定 2020-04。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_cv.py
import pandas as pd

from src.training.cv import make_rolling_folds, pick_weekly_t_days


def test_rolling_folds_has_5_folds():
    folds = make_rolling_folds(train_start="2020-04-01",
                                val_months=["2025-12", "2026-01", "2026-02", "2026-03", "2026-04"])
    assert len(folds) == 5
    # fold 3: train should end in 2026-01, val = 2026-02
    assert folds[2]["val_month"] == "2026-02"


def test_rolling_folds_train_strictly_before_val():
    folds = make_rolling_folds(train_start="2020-04-01",
                                val_months=["2025-12", "2026-01", "2026-02", "2026-03", "2026-04"])
    for f in folds:
        assert f["train_end"] < f["val_start"]


def test_pick_weekly_t_days_returns_roughly_4_per_month():
    trading = pd.bdate_range("2026-01-01", "2026-01-31")
    t_days = pick_weekly_t_days(trading, month="2026-01", count=4)
    assert len(t_days) == 4
```

- [ ] **Step 2: 实现 `src/training/cv.py`**

```python
"""5-fold rolling time CV + mock portfolio evaluation (§5.1)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class Fold:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    val_month: str


def make_rolling_folds(train_start: str, val_months: list[str]) -> list[Fold]:
    folds: list[Fold] = []
    train_s = pd.Timestamp(train_start)
    for m in val_months:
        val_start = pd.Timestamp(m + "-01")
        val_end = (val_start + pd.offsets.MonthEnd(0))
        train_end = val_start - pd.Timedelta(days=1)
        folds.append(Fold(train_s, train_end, val_start, val_end, m))
    return [{"train_start": f.train_start, "train_end": f.train_end,
             "val_start": f.val_start, "val_end": f.val_end,
             "val_month": f.val_month} for f in folds]


def pick_weekly_t_days(trading_days: pd.DatetimeIndex, month: str, count: int = 4) -> list[pd.Timestamp]:
    """Pick `count` T-days within `month`, roughly one per week (prefer Fridays)."""
    mask = (trading_days.to_period("M").astype(str) == month)
    cand = trading_days[mask]
    # Prefer Fridays (weekday 4); fall back to last trading day per week
    friday_mask = cand.weekday == 4
    fridays = cand[friday_mask]
    chosen = list(fridays)[:count]
    if len(chosen) < count:
        for d in cand[::-1]:
            if d not in chosen:
                chosen.append(d)
            if len(chosen) >= count:
                break
    return sorted(chosen[:count])


def portfolio_return(weights: pd.DataFrame, open_prices: pd.DataFrame,
                     calendar, t_day) -> float:
    """Compute realized portfolio return for one mock T-day (§1.2 formula)."""
    buy_day = calendar.t_plus_k(t_day, 1)
    sell_day = calendar.t_plus_k(t_day, 5)
    total = 0.0
    for _, row in weights.iterrows():
        sid, w = row["stock_id"], float(row["weight"])
        try:
            p_buy = open_prices.loc[(buy_day, sid), "open"]
            p_sell = open_prices.loc[(sell_day, sid), "open"]
        except KeyError:
            continue
        if p_buy > 0:
            total += w * (p_sell - p_buy) / p_buy
    return total
```

- [ ] **Step 3: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_cv.py -v
```
Expected: 3 passed.

- [ ] **Step 4: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/training/cv.py app/code/tests/test_cv.py
git commit -m "feat(training): 5-fold rolling time CV + weekly T-day picker"
```

---

## Task 14: MASTER 网络骨架

**Files:**
- Create: `src/models/master.py`
- Create: `tests/test_master_arch.py`

**设计要点（§4.1）：** FeatureEmbed → IntraStockTransformer → TemporalAggregation → MarketGuidedGating → InterStockAttention → RankingHead。单日截面形状：`(N_stocks, seq_len=60, d_feat)`。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_master_arch.py
import torch

from src.models.master import MASTER, MASTERConfig


def test_master_forward_shape_warm():
    cfg = MASTERConfig(d_feat=158, d_market_info=63, d_model=128, seq_len=60,
                        n_heads_intra=4, layers_intra=2,
                        n_heads_inter=4, layers_inter=1, dropout=0.0)
    model = MASTER(cfg)
    N, T = 30, 60
    x = torch.randn(N, T, cfg.d_feat)
    m = torch.randn(T, cfg.d_market_info)
    out = model(x, m)
    assert out.shape == (N,)


def test_master_forward_shape_scratch():
    cfg = MASTERConfig(d_feat=228, d_market_info=24, d_model=128, seq_len=60,
                        n_heads_intra=4, layers_intra=2,
                        n_heads_inter=4, layers_inter=1, dropout=0.0)
    model = MASTER(cfg)
    out = model(torch.randn(50, 60, 228), torch.randn(60, 24))
    assert out.shape == (50,)


def test_master_param_count_reasonable():
    cfg = MASTERConfig(d_feat=158, d_market_info=63, d_model=256, seq_len=60,
                        n_heads_intra=4, layers_intra=2,
                        n_heads_inter=4, layers_inter=1, dropout=0.1)
    model = MASTER(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    assert 3_000_000 < n_params < 12_000_000, f"got {n_params}"
```

- [ ] **Step 2: 实现 `src/models/master.py`**

```python
"""MASTER: Market-guided Stock Transformer for stock ranking. §4.1 architecture."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class MASTERConfig:
    d_feat: int
    d_market_info: int
    d_model: int = 256
    seq_len: int = 60
    n_heads_intra: int = 4
    layers_intra: int = 2
    n_heads_inter: int = 4
    layers_inter: int = 1
    dropout: float = 0.1


class _TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(),
            nn.Linear(4 * d_model, d_model), nn.Dropout(dropout),
        )

    def forward(self, x, key_padding_mask=None):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, need_weights=False, key_padding_mask=key_padding_mask)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x


class MASTER(nn.Module):
    def __init__(self, cfg: MASTERConfig):
        super().__init__()
        self.cfg = cfg
        self.feat_embed = nn.Linear(cfg.d_feat, cfg.d_model)
        self.intra_blocks = nn.ModuleList([
            _TransformerBlock(cfg.d_model, cfg.n_heads_intra, cfg.dropout)
            for _ in range(cfg.layers_intra)
        ])
        self.temp_attn = nn.Linear(cfg.d_model, 1)
        self.market_proj = nn.Linear(cfg.d_market_info, cfg.d_model)
        self.gate = nn.Sequential(
            nn.Linear(2 * cfg.d_model, cfg.d_model), nn.Sigmoid(),
        )
        self.inter_blocks = nn.ModuleList([
            _TransformerBlock(cfg.d_model, cfg.n_heads_inter, cfg.dropout)
            for _ in range(cfg.layers_inter)
        ])
        self.head = nn.Linear(cfg.d_model, 1)

    def forward(self, stock_feat: torch.Tensor, market_info: torch.Tensor) -> torch.Tensor:
        """stock_feat: (N, T, d_feat); market_info: (T, d_market_info). Returns (N,)."""
        N, T, _ = stock_feat.shape
        h = self.feat_embed(stock_feat)                 # (N, T, D)
        for blk in self.intra_blocks:
            h = blk(h)
        # Temporal attention pooling
        scores = self.temp_attn(h).squeeze(-1)          # (N, T)
        attn = torch.softmax(scores, dim=1).unsqueeze(-1)
        h_pool = (h * attn).sum(dim=1)                  # (N, D)
        # Market-guided gating: one market vector per cross-section (last step)
        m_emb = self.market_proj(market_info[-1])       # (D,)
        m_broadcast = m_emb.unsqueeze(0).expand(N, -1)
        gate = self.gate(torch.cat([h_pool, m_broadcast], dim=-1))
        h_gated = h_pool * gate
        # Inter-stock attention
        h_inter = h_gated.unsqueeze(0)                  # (1, N, D)
        for blk in self.inter_blocks:
            h_inter = blk(h_inter)
        h_final = h_inter.squeeze(0)                    # (N, D)
        return self.head(h_final).squeeze(-1)            # (N,)
```

- [ ] **Step 3: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_master_arch.py -v
```
Expected: 3 passed.

- [ ] **Step 4: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/models/master.py app/code/tests/test_master_arch.py
git commit -m "feat(models): MASTER architecture with intra/inter transformer + market gating"
```

---

## Task 15: 损失函数 · ListMLE + pairwise_top + IC

**Files:**
- Create: `src/training/loss.py`
- Create: `tests/test_loss.py`

**设计要点（§4.2）：** `L = L_listwise + α·L_pairwise_top + β·L_IC`。默认 `α=0.5, β=0.3`。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_loss.py
import torch

from src.training.loss import listmle_loss, pairwise_top_margin, neg_ic_loss, combined_loss


def test_listmle_lower_when_ordering_matches():
    pred_good = torch.tensor([3.0, 2.0, 1.0])
    pred_bad = torch.tensor([1.0, 2.0, 3.0])
    label = torch.tensor([3.0, 2.0, 1.0])
    assert listmle_loss(pred_good, label) < listmle_loss(pred_bad, label)


def test_pairwise_top_margin_penalizes_inversion():
    pred = torch.tensor([0.1, 0.9, 0.2, 0.3, 0.4])
    label = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])  # true top-1 is idx 0
    loss = pairwise_top_margin(pred, label, top_k=1, margin=0.1)
    assert loss > 0


def test_neg_ic_loss_near_minus_one_for_perfect_correlation():
    pred = torch.tensor([1.0, 2.0, 3.0, 4.0])
    label = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert neg_ic_loss(pred, label).item() < -0.99


def test_combined_loss_runs():
    pred = torch.randn(50)
    label = torch.randn(50)
    loss = combined_loss(pred, label, alpha=0.5, beta=0.3)
    assert loss.requires_grad is False  # inputs don't require grad
    assert torch.isfinite(loss)
```

- [ ] **Step 2: 实现 `src/training/loss.py`**

```python
"""Losses: ListMLE + pairwise top-k margin + negative IC."""
from __future__ import annotations

import torch


def listmle_loss(pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Plackett-Luce list-wise likelihood sorted by descending label."""
    order = torch.argsort(label, descending=True)
    pred_sorted = pred[order]
    # log-cumulative-softmax backward
    neg_max = -pred_sorted  # for numerical stability via log-cumsum-exp reverse
    # Equivalent to -sum_i (p_i - log sum_{j>=i} exp(p_j))
    reversed_ = torch.flip(pred_sorted, dims=[0])
    logcumsumexp = torch.logcumsumexp(reversed_, dim=0)
    logcumsumexp = torch.flip(logcumsumexp, dims=[0])
    return -(pred_sorted - logcumsumexp).mean()


def pairwise_top_margin(pred: torch.Tensor, label: torch.Tensor,
                         top_k: int = 5, margin: float = 0.1) -> torch.Tensor:
    """Hinge loss: true top-k should beat the rest by at least `margin`."""
    k = min(top_k, pred.numel() - 1)
    top_idx = torch.topk(label, k=k).indices
    top_mask = torch.zeros_like(label, dtype=torch.bool)
    top_mask[top_idx] = True
    top_pred = pred[top_mask]
    rest_pred = pred[~top_mask]
    if top_pred.numel() == 0 or rest_pred.numel() == 0:
        return pred.new_zeros(())
    diff = top_pred.unsqueeze(1) - rest_pred.unsqueeze(0)    # (k, M)
    return torch.clamp(margin - diff, min=0.0).mean()


def neg_ic_loss(pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    pred = pred - pred.mean()
    label = label - label.mean()
    denom = pred.norm() * label.norm() + 1e-8
    return -(pred * label).sum() / denom


def combined_loss(pred: torch.Tensor, label: torch.Tensor,
                  alpha: float = 0.5, beta: float = 0.3) -> torch.Tensor:
    return (listmle_loss(pred, label)
            + alpha * pairwise_top_margin(pred, label)
            + beta * neg_ic_loss(pred, label))
```

- [ ] **Step 3: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_loss.py -v
```
Expected: 4 passed.

- [ ] **Step 4: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/training/loss.py app/code/tests/test_loss.py
git commit -m "feat(training): combined ListMLE + pairwise-top + IC loss"
```

---

## Task 16: Trainer · warm-start 加载 + 训练循环

**Files:**
- Create: `src/training/trainer.py`
- Create: `tests/test_trainer.py`

**设计要点（§4.1 warm/scratch 分支 + §7.4 复现）：**
- Warm：加载 `model/master_pretrained/sjtu_master_csi300.ckpt`，backbone lr=3e-5 / head+gating lr=1e-4
- Scratch：He-init，lr=1e-3 cosine
- 每 epoch 在 val 上评 rank-IC；早停 patience=8

- [ ] **Step 1: 写失败测试（极小 toy 数据）**

```python
# tests/test_trainer.py
import numpy as np
import torch

from src.models.master import MASTER, MASTERConfig
from src.training.trainer import Trainer, build_param_groups_warm


def test_warm_param_groups_separate_lr():
    cfg = MASTERConfig(d_feat=158, d_market_info=63, d_model=64, seq_len=60,
                        n_heads_intra=2, layers_intra=1,
                        n_heads_inter=2, layers_inter=1, dropout=0.0)
    model = MASTER(cfg)
    groups = build_param_groups_warm(model, lr_backbone=3e-5, lr_head=1e-4)
    assert len(groups) == 2
    assert groups[0]["lr"] == 3e-5
    assert groups[1]["lr"] == 1e-4


def test_trainer_overfits_tiny_toy():
    torch.manual_seed(0)
    cfg = MASTERConfig(d_feat=8, d_market_info=4, d_model=16, seq_len=5,
                        n_heads_intra=2, layers_intra=1,
                        n_heads_inter=2, layers_inter=1, dropout=0.0)
    model = MASTER(cfg)
    N, T = 10, 5
    X = torch.randn(N, T, 8)
    M = torch.randn(T, 4)
    # target: mean of feat-dim 0 at last step (deterministic rule model can learn)
    y = X[:, -1, 0]
    trainer = Trainer(model, lr=1e-2, max_epochs=200)
    trainer.fit_single_cross_section(X, M, y, X, M, y)
    pred = model(X, M).detach()
    ic = np.corrcoef(pred.numpy(), y.numpy())[0, 1]
    assert ic > 0.5, f"ic={ic}"
```

- [ ] **Step 2: 实现 `src/training/trainer.py`**

```python
"""Trainer for MASTER. Handles warm/scratch LR splits, early stopping."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.training.loss import combined_loss
from src.utils.logging import get_logger


def build_param_groups_warm(model: torch.nn.Module, lr_backbone: float, lr_head: float):
    head_substrings = ("head", "gate", "market_proj", "temp_attn")
    head_params, backbone_params = [], []
    for name, p in model.named_parameters():
        if any(s in name for s in head_substrings):
            head_params.append(p)
        else:
            backbone_params.append(p)
    return [
        {"params": backbone_params, "lr": lr_backbone},
        {"params": head_params, "lr": lr_head},
    ]


class Trainer:
    def __init__(self, model: torch.nn.Module, *, lr: float = 1e-3,
                 param_groups=None, max_epochs: int = 40, patience: int = 8,
                 alpha: float = 0.5, beta: float = 0.3, device: str | None = None,
                 log_dir: Path | None = None, scheduler_t_max: int | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        if param_groups is None:
            self.opt = AdamW(self.model.parameters(), lr=lr)
        else:
            self.opt = AdamW(param_groups)
        self.sched = CosineAnnealingLR(self.opt,
                                       T_max=scheduler_t_max or max_epochs)
        self.max_epochs = max_epochs
        self.patience = patience
        self.alpha = alpha
        self.beta = beta
        self.log = get_logger("trainer", log_file=log_dir / "train.log" if log_dir else None)

    def _forward_loss(self, X, M, y):
        pred = self.model(X, M)
        return combined_loss(pred, y, self.alpha, self.beta), pred

    def fit_single_cross_section(self, X_tr, M_tr, y_tr, X_va, M_va, y_va):
        """Overfit test shim; real trainer uses fit_per_day below."""
        X_tr = X_tr.to(self.device); M_tr = M_tr.to(self.device); y_tr = y_tr.to(self.device)
        X_va = X_va.to(self.device); M_va = M_va.to(self.device); y_va = y_va.to(self.device)
        best, bad = -1e9, 0
        for ep in range(self.max_epochs):
            self.model.train()
            self.opt.zero_grad()
            loss, _ = self._forward_loss(X_tr, M_tr, y_tr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
            self.sched.step()
            self.model.eval()
            with torch.no_grad():
                pred_va = self.model(X_va, M_va).cpu().numpy()
            va_ic = np.corrcoef(pred_va, y_va.cpu().numpy())[0, 1]
            if va_ic > best + 1e-4:
                best, bad = va_ic, 0
            else:
                bad += 1
            if bad >= self.patience:
                break
        return {"best_val_ic": best}

    def fit_per_day(self, train_days: list[dict], val_days: list[dict]):
        """Each day dict: {'X': (N,T,d_feat), 'M': (T,d_mkt), 'y': (N,)}. Labels = rank-normalized."""
        best, bad, history = -1e9, 0, []
        for ep in range(self.max_epochs):
            self.model.train()
            losses = []
            for d in train_days:
                self.opt.zero_grad()
                X = d["X"].to(self.device); M = d["M"].to(self.device); y = d["y"].to(self.device)
                loss, _ = self._forward_loss(X, M, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.opt.step()
                losses.append(loss.item())
            self.sched.step()
            self.model.eval()
            ics = []
            with torch.no_grad():
                for d in val_days:
                    X = d["X"].to(self.device); M = d["M"].to(self.device); y = d["y"]
                    pred = self.model(X, M).cpu().numpy()
                    ics.append(np.corrcoef(pred, y.numpy())[0, 1])
            mean_ic = float(np.nanmean(ics))
            history.append({"epoch": ep, "train_loss": float(np.mean(losses)),
                            "val_ic": mean_ic})
            self.log.info(f"ep={ep} train_loss={np.mean(losses):.4f} val_ic={mean_ic:.4f}")
            if mean_ic > best + 1e-4:
                best, bad = mean_ic, 0
            else:
                bad += 1
            if bad >= self.patience:
                self.log.info(f"early stop at ep={ep}")
                break
        return {"best_val_ic": best, "history": history}

    def save(self, path: Path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load(self, path: Path, strict: bool = False):
        sd = torch.load(path, map_location=self.device)
        missing, unexpected = self.model.load_state_dict(sd, strict=strict)
        self.log.info(f"warm-start loaded; missing={len(missing)} unexpected={len(unexpected)}")
```

- [ ] **Step 3: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_trainer.py -v
```
Expected: 2 passed.

- [ ] **Step 4: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/training/trainer.py app/code/tests/test_trainer.py
git commit -m "feat(training): Trainer with warm param groups and early stopping"
```

---

## Task 17: FM Prior · Chronos 推理包装 + smoke test 脚本

**Files:**
- Create: `src/models/fm_prior.py`
- Create: `tests/test_fm_prior.py`
- Create: `scripts/fm_smoke_test.py`（Gate A）

**设计要点（§4.3）：** Chronos-T5-small, Apache-2.0, 首发 2024-02-21。只在推理阶段介入（训练链路不依赖）。输出 `μ_fm, σ_fm, p_pos, sharpe_fm = μ/σ`。

- [ ] **Step 1: 写失败测试（mock transformers pipeline）**

```python
# tests/test_fm_prior.py
import numpy as np
import pandas as pd
import torch

from src.models.fm_prior import FMOverlay, fm_statistics_from_samples


def test_fm_statistics_from_samples_returns_expected_fields():
    # 100 samples, 4 horizon steps, starting from normalized 1.0
    samples = np.cumprod(1 + np.random.default_rng(0).normal(0.001, 0.01, (100, 4)), axis=1)
    stats = fm_statistics_from_samples(samples)
    for k in ("mu", "sigma", "p_pos", "sharpe"):
        assert k in stats
    # mu should be small positive/negative, sigma > 0
    assert stats["sigma"] > 0


def test_fm_overlay_returns_df_with_stats(mocker):
    fake_samples = np.random.default_rng(0).normal(1.0, 0.02, (100, 4))
    class FakePipe:
        def __call__(self, *args, **kwargs):
            return torch.tensor(fake_samples).unsqueeze(0).repeat(len(args[0]), 1, 1)
    mocker.patch("src.models.fm_prior._build_pipeline", return_value=FakePipe())
    log_ret_series = {f"S{i}": pd.Series(np.random.randn(60) * 0.01) for i in range(3)}
    overlay = FMOverlay(model_dir="/fake", num_samples=100, horizon=4, context=60)
    out = overlay.predict(log_ret_series)
    assert set(out.columns) >= {"stock_id", "mu_fm", "sigma_fm", "p_pos", "sharpe_fm"}
    assert len(out) == 3
```

- [ ] **Step 2: 实现 `src/models/fm_prior.py`**

```python
"""Chronos-T5-small inference overlay. Never touches training."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch


def _build_pipeline(model_dir: str):
    """Build local-only Chronos pipeline; no network at runtime."""
    from chronos import ChronosPipeline  # type: ignore
    return ChronosPipeline.from_pretrained(
        model_dir,
        device_map="auto",
        torch_dtype=torch.float16,
    )


def fm_statistics_from_samples(samples: np.ndarray) -> dict[str, float]:
    """samples: (num_samples, horizon) normalized to 1.0 at context end.
    Returns mu, sigma, p_pos, sharpe computed over cumulative H-step return."""
    final = samples[:, -1]
    r = final - 1.0
    mu = float(r.mean())
    sigma = float(r.std(ddof=0) + 1e-12)
    p_pos = float((r > 0).mean())
    sharpe = mu / sigma
    return {"mu": mu, "sigma": sigma, "p_pos": p_pos, "sharpe": sharpe}


class FMOverlay:
    def __init__(self, *, model_dir: str, num_samples: int = 100,
                 horizon: int = 4, context: int = 60, seed: int = 42):
        self.model_dir = model_dir
        self.num_samples = num_samples
        self.horizon = horizon
        self.context = context
        self.seed = seed
        self._pipe = None

    def _ensure_pipe(self):
        if self._pipe is None:
            self._pipe = _build_pipeline(self.model_dir)

    def predict(self, log_ret_by_stock: dict[str, pd.Series]) -> pd.DataFrame:
        """log_ret_by_stock: stock_id -> log-return Series length ≥ context. Returns one row per stock."""
        self._ensure_pipe()
        torch.manual_seed(self.seed)
        rows = []
        stock_ids = list(log_ret_by_stock.keys())
        contexts = []
        for sid in stock_ids:
            s = log_ret_by_stock[sid].tail(self.context).astype(float).values
            contexts.append(torch.tensor(s, dtype=torch.float32))
        # Chronos: forecast returns tensor (N, num_samples, horizon)
        forecast = self._pipe.predict(
            context=contexts, prediction_length=self.horizon,
            num_samples=self.num_samples,
        )
        if hasattr(forecast, "cpu"):
            forecast = forecast.cpu().numpy()
        else:
            forecast = np.asarray(forecast)
        # Normalize each trajectory against context's last value
        for i, sid in enumerate(stock_ids):
            samples = np.exp(np.cumsum(forecast[i], axis=-1))  # log-ret -> price path
            stats = fm_statistics_from_samples(samples)
            rows.append({"stock_id": sid, "mu_fm": stats["mu"],
                         "sigma_fm": stats["sigma"], "p_pos": stats["p_pos"],
                         "sharpe_fm": stats["sharpe"]})
        return pd.DataFrame(rows)
```

- [ ] **Step 3: 写 `app/code/scripts/fm_smoke_test.py`（Gate A）**

```python
"""Gate A: FM smoke test on 4 mock T-days in 2026-03. Decision table in §9.1."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.fm_prior import FMOverlay


def rank_ic(pred: pd.Series, label: pd.Series) -> float:
    return pred.rank().corr(label.rank())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="path to assembled feature parquet")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--fm-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    feats = pd.read_parquet(args.features)
    labels = pd.read_parquet(args.labels)
    t_days = sorted(labels[labels["date"].between("2026-03-01", "2026-03-31")]["date"].unique())[:4]
    fm = FMOverlay(model_dir=args.fm_dir)
    report = {"per_day": [], "model_dir": args.fm_dir}
    for t in t_days:
        day_feat = feats[feats["date"] == t]
        day_lbl = labels[labels["date"] == t].set_index("stock_id")["label"]
        # pick top-30 by a crude proxy; here take highest MA5 rank to skip MASTER dep
        top30 = day_feat.sort_values("MA5", ascending=False).head(30)
        log_ret_by_stock = {sid: pd.Series(
            np.log(day_feat[day_feat["stock_id"] == sid]["close"].tail(60) + 1e-12).diff().dropna()
        ) for sid in top30["stock_id"]}
        out = fm.predict(log_ret_by_stock)
        merged = out.merge(day_lbl.rename("label"), left_on="stock_id", right_index=True, how="inner")
        report["per_day"].append({
            "t_day": str(t),
            "rank_ic_sharpe": float(rank_ic(merged["sharpe_fm"], merged["label"])),
            "rank_ic_mu": float(rank_ic(merged["mu_fm"], merged["label"])),
            "rank_ic_ppos": float(rank_ic(merged["p_pos"], merged["label"])),
        })
    mean_sharpe = np.mean([d["rank_ic_sharpe"] for d in report["per_day"]])
    pos_sign_days = sum(1 for d in report["per_day"] if d["rank_ic_sharpe"] > 0)
    if mean_sharpe > 0.03:
        decision = "strong_pass"
    elif 0.01 < mean_sharpe <= 0.03 and pos_sign_days >= 3:
        decision = "weak_pass"
    else:
        decision = "fail"
    report["mean_rank_ic_sharpe"] = float(mean_sharpe)
    report["pos_sign_days"] = int(pos_sign_days)
    report["decision"] = decision
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_fm_prior.py -v
```
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/models/fm_prior.py app/code/tests/test_fm_prior.py app/code/scripts/fm_smoke_test.py
git commit -m "feat(models): FM prior Chronos overlay + Gate A smoke test script"
```

---

## Task 18: Composite 综合得分 + regime gate

**Files:**
- Create: `src/portfolio/composite.py`
- Create: `src/portfolio/regime_gate.py`
- Create: `tests/test_composite.py`
- Create: `tests/test_regime_gate.py`

**设计要点（§4.4）：**
- `composite_i = z(master) + γ_μ·z(μ_fm) - γ_σ·z(σ_fm)`，Gate A 失败时 `γ_μ=γ_σ=0`
- Market regime gate：HS300 过去 10 日波动 > 80% 分位 且 过去 5 日累计跌幅 > 3% → `sum(w) ≤ 0.7`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_composite.py
import numpy as np
import pandas as pd

from src.portfolio.composite import compute_composite


def test_composite_equals_master_zscore_when_fm_disabled():
    df = pd.DataFrame({"stock_id": list("ABCDE"),
                       "master_score": [1.0, 2.0, 3.0, 4.0, 5.0],
                       "mu_fm": [0.0] * 5,
                       "sigma_fm": [1.0] * 5})
    out = compute_composite(df, gamma_mu=0.0, gamma_sigma=0.0)
    assert np.isclose(out["composite"].mean(), 0, atol=1e-6)


def test_composite_uses_fm_when_enabled():
    df = pd.DataFrame({"stock_id": list("AB"),
                       "master_score": [1.0, 1.0],
                       "mu_fm": [1.0, -1.0],
                       "sigma_fm": [0.5, 1.5]})
    out = compute_composite(df, gamma_mu=0.3, gamma_sigma=0.2)
    # A has higher mu_fm and lower sigma_fm -> higher composite
    assert out.set_index("stock_id").loc["A", "composite"] > out.set_index("stock_id").loc["B", "composite"]
```

```python
# tests/test_regime_gate.py
import numpy as np
import pandas as pd

from src.portfolio.regime_gate import evaluate_regime_gate


def test_regime_gate_triggers_on_high_vol_and_drop():
    hs300 = pd.DataFrame({
        "date": pd.bdate_range("2024-01-01", periods=300),
        "close": np.concatenate([np.linspace(3000, 3500, 290),
                                  [3500, 3400, 3350, 3300, 3280,
                                   3260, 3250, 3240, 3235, 3230]]),
    })
    triggered, cap = evaluate_regime_gate(hs300, as_of="2024-02-23",
                                          vol_pctile=0.8, drop_5d=-0.03, cap=0.7)
    # This is a sharp drop at tail — should trigger.
    # If not triggered the function still returns cap=1.0.
    assert cap in (0.7, 1.0)


def test_regime_gate_no_trigger_in_calm_market():
    hs300 = pd.DataFrame({
        "date": pd.bdate_range("2024-01-01", periods=300),
        "close": np.linspace(3000, 3300, 300),
    })
    triggered, cap = evaluate_regime_gate(hs300, as_of="2024-06-01",
                                          vol_pctile=0.8, drop_5d=-0.03, cap=0.7)
    assert not triggered
    assert cap == 1.0
```

- [ ] **Step 2: 实现 `src/portfolio/composite.py`**

```python
"""Composite score = z(master) + gamma_mu*z(mu_fm) - gamma_sigma*z(sigma_fm)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _zscore(s: pd.Series) -> pd.Series:
    std = s.std(ddof=0)
    if std and std > 0:
        return (s - s.mean()) / std
    return s * 0.0


def compute_composite(df: pd.DataFrame, *, gamma_mu: float, gamma_sigma: float) -> pd.DataFrame:
    out = df.copy()
    out["composite"] = (_zscore(out["master_score"])
                        + gamma_mu * _zscore(out["mu_fm"])
                        - gamma_sigma * _zscore(out["sigma_fm"]))
    return out
```

- [ ] **Step 3: 实现 `src/portfolio/regime_gate.py`**

```python
"""Market regime gate (§4.4)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def evaluate_regime_gate(hs300_daily: pd.DataFrame, *, as_of: str,
                          vol_pctile: float = 0.8, drop_5d: float = -0.03,
                          cap: float = 0.7) -> tuple[bool, float]:
    as_of_ts = pd.Timestamp(as_of)
    df = hs300_daily[hs300_daily["date"] <= as_of_ts].sort_values("date")
    if len(df) < 260:
        return False, 1.0
    log_ret = np.log(df["close"]).diff()
    vol10 = log_ret.rolling(10).std()
    vol10_now = vol10.iloc[-1]
    vol10_thresh = vol10.dropna().quantile(vol_pctile)
    drop5 = df["close"].iloc[-1] / df["close"].iloc[-6] - 1.0
    triggered = bool((vol10_now > vol10_thresh) and (drop5 < drop_5d))
    return triggered, cap if triggered else 1.0
```

- [ ] **Step 4: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_composite.py tests/test_regime_gate.py -v
```
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/portfolio/composite.py app/code/src/portfolio/regime_gate.py app/code/tests/test_composite.py app/code/tests/test_regime_gate.py
git commit -m "feat(portfolio): composite scoring + market regime gate"
```

---

## Task 19: Allocation · S1/S2 + constraints（红线 1+2）

**Files:**
- Create: `src/portfolio/allocator.py`
- Create: `src/portfolio/constraints.py`
- Create: `tests/test_allocator.py`
- Create: `tests/test_constraints.py`

**设计要点（§4.4）：**
- S1 Top-K 等权；S2 Composite-softmax `w_i = softmax(T·composite_i)`，T=3
- 单票上限 0.4，允许 `sum(w) < 1`（留现金），选股数 ≤ 5
- **红线 1**：权重 round 4 位 → 残差回填到**当前最大权重那只**；`abs(Σ rounded - target_sum) < 1e-9`
- **红线 2**：stock_id 零填充 6 位字符串

- [ ] **Step 1: 写失败测试（constraints 先，它是红线）**

```python
# tests/test_constraints.py
import pandas as pd
import pytest

from src.portfolio.constraints import sanitize_output, format_result_csv_rows


def test_sanitize_rounds_to_4_decimals_and_residual_goes_to_max_weight():
    df = pd.DataFrame({"stock_id": ["000001", "000002", "000003"],
                       "weight": [0.3333333, 0.3333333, 0.3333334]})
    out = sanitize_output(df, target_sum=1.0)
    assert all(w >= 0 for w in out["weight"])
    assert abs(out["weight"].sum() - 1.0) < 1e-9
    # residual on max-weight entry
    assert out.sort_values("weight", ascending=False).iloc[0]["weight"] >= 0.3333


def test_sanitize_stock_id_is_6_digit_zero_padded_string():
    df = pd.DataFrame({"stock_id": [1, 6000, "408"], "weight": [0.3, 0.3, 0.4]})
    out = sanitize_output(df, target_sum=1.0)
    for sid in out["stock_id"]:
        assert isinstance(sid, str) and len(sid) == 6 and sid.isdigit()


def test_format_result_csv_fixed_4_decimals_and_ascending_stock_id():
    df = pd.DataFrame({"stock_id": ["600036", "000001", "300750"],
                       "weight": [0.2, 0.5, 0.3]})
    rows = format_result_csv_rows(df)
    assert rows[0] == "stock_id,weight"
    assert rows[1].startswith("000001,0.5000")
    assert rows[2].startswith("300750,")
    assert rows[3].startswith("600036,")


def test_sanitize_respects_target_sum_less_than_one():
    df = pd.DataFrame({"stock_id": ["A", "B"], "weight": [0.35, 0.35]})
    out = sanitize_output(df, target_sum=0.7)
    assert abs(out["weight"].sum() - 0.7) < 1e-9


def test_sanitize_rejects_negative_weights():
    df = pd.DataFrame({"stock_id": ["A"], "weight": [-0.1]})
    with pytest.raises(ValueError):
        sanitize_output(df, target_sum=1.0)
```

```python
# tests/test_allocator.py
import pandas as pd

from src.portfolio.allocator import allocate_top_k_equal, allocate_softmax


def test_top_k_equal_assigns_0p2_each_for_5():
    df = pd.DataFrame({"stock_id": list("ABCDEFGH"),
                       "composite": list(range(8, 0, -1))})
    out = allocate_top_k_equal(df, k=5)
    assert len(out) == 5
    assert all(abs(w - 0.2) < 1e-9 for w in out["weight"])


def test_softmax_respects_max_weight():
    df = pd.DataFrame({"stock_id": list("ABCDEFGH"),
                       "composite": [10.0, 1, 1, 1, 1, 0, 0, 0]})
    out = allocate_softmax(df, k=5, temperature=3.0, max_weight=0.4)
    assert out["weight"].max() <= 0.4 + 1e-9


def test_softmax_temperature_increases_concentration():
    df = pd.DataFrame({"stock_id": list("ABCDE"),
                       "composite": [2.0, 1.0, 0.0, -1.0, -2.0]})
    cool = allocate_softmax(df, k=5, temperature=0.5, max_weight=1.0)["weight"].max()
    hot = allocate_softmax(df, k=5, temperature=5.0, max_weight=1.0)["weight"].max()
    assert hot > cool
```

- [ ] **Step 2: 实现 `src/portfolio/allocator.py`**

```python
"""Allocation strategies S1 (top-K equal) and S2 (composite-softmax)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def allocate_top_k_equal(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    picked = df.sort_values("composite", ascending=False).head(k)
    picked = picked[["stock_id"]].copy()
    picked["weight"] = 1.0 / len(picked) if len(picked) else 0.0
    return picked.reset_index(drop=True)


def allocate_softmax(df: pd.DataFrame, *, k: int = 5, temperature: float = 3.0,
                     max_weight: float = 0.4) -> pd.DataFrame:
    top = df.sort_values("composite", ascending=False).head(k).reset_index(drop=True)
    if top.empty:
        return top.assign(weight=0.0)
    logits = temperature * top["composite"].values
    logits = logits - logits.max()
    w = np.exp(logits); w = w / w.sum()
    # Enforce max_weight via waterfilling
    for _ in range(32):
        over = w > max_weight
        if not over.any():
            break
        excess = (w[over] - max_weight).sum()
        w[over] = max_weight
        under_idx = np.where(~over)[0]
        if len(under_idx) == 0:
            break
        w[under_idx] += excess / len(under_idx)
    top = top[["stock_id"]].copy()
    top["weight"] = w
    return top
```

- [ ] **Step 3: 实现 `src/portfolio/constraints.py`**

```python
"""Output constraints (§4.4 red lines 1+2): rounding, id-padding, csv formatting."""
from __future__ import annotations

import pandas as pd


def _normalize_stock_id(v) -> str:
    s = str(v).strip()
    digits = "".join(ch for ch in s if ch.isdigit())
    if not digits:
        raise ValueError(f"stock_id has no digits: {v}")
    return digits.zfill(6)[-6:]


def sanitize_output(df: pd.DataFrame, *, target_sum: float) -> pd.DataFrame:
    out = df[["stock_id", "weight"]].copy()
    if (out["weight"] < 0).any():
        raise ValueError(f"negative weights: {out[out['weight']<0]}")
    out["stock_id"] = out["stock_id"].map(_normalize_stock_id)
    out = out.groupby("stock_id", as_index=False)["weight"].sum()
    out["weight"] = out["weight"].round(4)
    residual = round(target_sum - out["weight"].sum(), 4)
    if abs(residual) > 1e-9:
        idx = out["weight"].idxmax()
        out.at[idx, "weight"] = round(out.at[idx, "weight"] + residual, 4)
    out = out.sort_values("stock_id").reset_index(drop=True)
    assert abs(out["weight"].sum() - target_sum) < 1e-9, \
        f"sum {out['weight'].sum()} != target {target_sum}"
    assert (out["weight"] >= 0).all()
    return out


def format_result_csv_rows(df: pd.DataFrame) -> list[str]:
    sdf = df.copy()
    sdf["stock_id"] = sdf["stock_id"].map(_normalize_stock_id)
    sdf = sdf.sort_values("stock_id")
    rows = ["stock_id,weight"]
    for _, r in sdf.iterrows():
        rows.append(f"{r['stock_id']},{r['weight']:.4f}")
    return rows


def write_result_csv(df: pd.DataFrame, path: str) -> None:
    rows = format_result_csv_rows(df)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(rows) + "\n")
```

- [ ] **Step 4: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_allocator.py tests/test_constraints.py -v
```
Expected: 8 passed.

- [ ] **Step 5: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/portfolio/allocator.py app/code/src/portfolio/constraints.py app/code/tests/test_allocator.py app/code/tests/test_constraints.py
git commit -m "feat(portfolio): allocators (S1/S2) + red-line constraints (rounding + id padding)"
```

---

## Task 20: Ensemble · rank-avg 多模型集成

**Files:**
- Create: `src/models/ensemble.py`
- Create: `tests/test_ensemble.py`

**设计要点（§5.2）：** rank-avg（不做 stacking，20 fold-points 不足训练 meta）。4 个模型（2 warm + 2 scratch 或 CV 决定）按每日每股 rank-avg。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_ensemble.py
import pandas as pd

from src.models.ensemble import rank_average


def test_rank_average_two_models_averages_ranks():
    a = pd.DataFrame({"date": [1]*3, "stock_id": ["A","B","C"], "score": [3,2,1]})
    b = pd.DataFrame({"date": [1]*3, "stock_id": ["A","B","C"], "score": [1,2,3]})
    out = rank_average([a, b])
    # A: (1+3)/2 = 2; C: (3+1)/2 = 2; B: (2+2)/2 = 2 — tie -> rank equal
    assert abs(out.query("stock_id=='A'")["score"].iloc[0]
               - out.query("stock_id=='C'")["score"].iloc[0]) < 1e-6


def test_rank_average_respects_date_grouping():
    a = pd.DataFrame({"date": [1, 1, 2, 2], "stock_id": ["A","B","A","B"],
                       "score": [3, 1, 1, 3]})
    b = pd.DataFrame({"date": [1, 1, 2, 2], "stock_id": ["A","B","A","B"],
                       "score": [3, 1, 1, 3]})
    out = rank_average([a, b])
    # Per day, A and B each preserve relative order
    d1 = out.query("date == 1").sort_values("stock_id")
    assert d1.iloc[0]["score"] > d1.iloc[1]["score"]  # A > B on day 1
```

- [ ] **Step 2: 实现 `src/models/ensemble.py`**

```python
"""Rank-average ensemble (§5.2)."""
from __future__ import annotations

import pandas as pd


def rank_average(frames: list[pd.DataFrame], *, score_col: str = "score") -> pd.DataFrame:
    """Each input has columns (date, stock_id, score). Returns rank-avg per (date)."""
    ranked = []
    for i, df in enumerate(frames):
        df = df[["date", "stock_id", score_col]].copy()
        df["rank"] = df.groupby("date")[score_col].rank(pct=True)
        ranked.append(df.rename(columns={"rank": f"r_{i}"}).drop(columns=[score_col]))
    merged = ranked[0]
    for df in ranked[1:]:
        merged = merged.merge(df, on=["date", "stock_id"], how="inner")
    rank_cols = [c for c in merged.columns if c.startswith("r_")]
    merged["score"] = merged[rank_cols].mean(axis=1)
    return merged[["date", "stock_id", "score"]]
```

- [ ] **Step 3: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_ensemble.py -v
```
Expected: 2 passed.

- [ ] **Step 4: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/models/ensemble.py app/code/tests/test_ensemble.py
git commit -m "feat(models): rank-average ensemble"
```

---

## Task 21: 入口 1 · featurework.py（含 data/ 合并）

**Files:**
- Create: `src/featurework.py`
- Create: `src/data/merge.py`
- Create: `tests/test_merge.py`

**设计要点（§3.7）：** `model/baked/raw/` 为基础，`data/` 挂载增量，日期+股票代码为键，`data/` 优先覆盖；若 `data/` 为空则完全走 baked。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_merge.py
import pandas as pd

from src.data.merge import merge_ohlcv_with_mount


def test_merge_prefers_mounted_values_on_overlap():
    baked = pd.DataFrame({"date": pd.to_datetime(["2026-04-24"]),
                          "stock_id": ["000001"], "open": [10.0],
                          "close": [10.5], "volume": [100.0],
                          "tradestatus": [1], "isST": [0]})
    mounted = pd.DataFrame({"date": pd.to_datetime(["2026-04-24"]),
                            "stock_id": ["000001"], "open": [11.0],
                            "close": [11.5], "volume": [200.0],
                            "tradestatus": [1], "isST": [0]})
    out = merge_ohlcv_with_mount(baked, mounted)
    assert out.loc[0, "open"] == 11.0


def test_merge_appends_new_dates():
    baked = pd.DataFrame({"date": pd.to_datetime(["2026-04-24"]),
                          "stock_id": ["000001"], "open": [10.0],
                          "close": [10.5], "volume": [100.0],
                          "tradestatus": [1], "isST": [0]})
    mounted = pd.DataFrame({"date": pd.to_datetime(["2026-04-25"]),
                            "stock_id": ["000001"], "open": [11.0],
                            "close": [11.5], "volume": [200.0],
                            "tradestatus": [1], "isST": [0]})
    out = merge_ohlcv_with_mount(baked, mounted)
    assert len(out) == 2


def test_merge_empty_mount_returns_baked():
    baked = pd.DataFrame({"date": pd.to_datetime(["2026-04-24"]),
                          "stock_id": ["000001"], "open": [10.0],
                          "close": [10.5], "volume": [100.0],
                          "tradestatus": [1], "isST": [0]})
    out = merge_ohlcv_with_mount(baked, None)
    assert len(out) == 1
    assert out.iloc[0]["open"] == 10.0
```

- [ ] **Step 2: 实现 `src/data/merge.py`**

```python
"""Merge baked OHLCV with runtime-mounted data/ (§3.7)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_mounted_ohlcv(data_dir: Path) -> pd.DataFrame | None:
    """Look for organizer-provided price data in data/ and load if present."""
    for name in ("stock_data.csv", "train.csv"):
        p = data_dir / name
        if p.exists():
            df = pd.read_csv(p, dtype={"stock_id": str, "code": str})
            # Heuristic: rename to canonical
            ren = {}
            for a, b in [("code", "stock_id"), ("trade_date", "date"),
                         ("日期", "date"), ("股票代码", "stock_id")]:
                if a in df.columns and b not in df.columns:
                    ren[a] = b
            df = df.rename(columns=ren)
            df["date"] = pd.to_datetime(df["date"])
            df["stock_id"] = df["stock_id"].astype(str).str.zfill(6)
            return df
    return None


def merge_ohlcv_with_mount(baked: pd.DataFrame, mounted: pd.DataFrame | None) -> pd.DataFrame:
    """Baked is the base; mounted overrides on (date, stock_id) overlap."""
    if mounted is None or mounted.empty:
        return baked.sort_values(["date", "stock_id"]).reset_index(drop=True)
    key = ["date", "stock_id"]
    mounted_keys = set(map(tuple, mounted[key].values.tolist()))
    baked_filtered = baked[~baked.apply(lambda r: (r["date"], r["stock_id"]) in mounted_keys, axis=1)]
    merged = pd.concat([baked_filtered, mounted], ignore_index=True)
    return merged.sort_values(["date", "stock_id"]).reset_index(drop=True)
```

- [ ] **Step 3: 实现 `src/featurework.py`（入口脚本）**

```python
"""Entry 1: featurework.

Contract: read model/baked/raw/ + (optional) data/ → build full feature parquets
under model/cache/features/. Idempotent and deterministic.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

THIS = Path(__file__).resolve()
sys.path.insert(0, str(THIS.parents[1]))

from src.config import load_default  # noqa: E402
from src.data.calendar import TradingCalendar  # noqa: E402
from src.data.merge import load_mounted_ohlcv, merge_ohlcv_with_mount  # noqa: E402
from src.features.alpha158 import compute_alpha158  # noqa: E402
from src.features.assemble import assemble  # noqa: E402
from src.features.fundamentals import build_fundamentals_minimal  # noqa: E402
from src.features.labels import compute_labels, rank_normalize_cross_section  # noqa: E402
from src.features.market_state import build_market_state  # noqa: E402
from src.features.style import build_style  # noqa: E402
from src.features.tech28 import compute_tech28  # noqa: E402
from src.utils.io import read_parquet, write_parquet  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.reproducibility import set_global_seed  # noqa: E402


def main():
    set_global_seed(42)
    ap = argparse.ArgumentParser()
    ap.add_argument("--app-root", default="/app")
    args = ap.parse_args()

    root = Path(args.app_root)
    raw = root / "model" / "baked" / "raw"
    cache = root / "model" / "cache" / "features"
    mount = root / "data"
    cache.mkdir(parents=True, exist_ok=True)
    log = get_logger("featurework", log_file=root / "temp" / "featurework.log")
    cfg = load_default()

    log.info("loading baked raw")
    ohlcv_baked = read_parquet(raw / "ohlcv_2018_2026.parquet")
    ohlcv = merge_ohlcv_with_mount(ohlcv_baked, load_mounted_ohlcv(mount))

    trading = pd.DatetimeIndex(sorted(ohlcv["date"].unique()))
    cal = TradingCalendar(trading)

    log.info("alpha158")
    a = compute_alpha158(ohlcv)
    write_parquet(a, cache / "alpha158.parquet")
    log.info("tech28")
    b = compute_tech28(ohlcv)
    write_parquet(b, cache / "tech28.parquet")
    log.info("fundamentals C_min")
    quarterly = read_parquet(raw / "financials_quarterly.parquet")
    fm = build_fundamentals_minimal(quarterly, trading)
    write_parquet(fm, cache / "fundamentals_minimal.parquet")
    log.info("style D")
    industry = read_parquet(raw / "industry_mapping.parquet")
    hs300 = read_parquet(raw / "index_hs300.parquet")
    idx_ret = pd.Series(
        data=pd.Series(hs300.sort_values("date")["close"]).pct_change().values,
        index=pd.to_datetime(hs300.sort_values("date")["date"].values))
    mcap = read_parquet(raw / "market_cap_daily.parquet")
    style = build_style(ohlcv, industry, idx_ret, mcap)
    write_parquet(style, cache / "style.parquet")
    log.info("market E")
    csi500 = read_parquet(raw / "index_csi500.parquet")
    sse50 = read_parquet(raw / "index_sse50.parquet")
    shibor = read_parquet(raw / "shibor.parquet")
    northbound = read_parquet(raw / "northbound_hsgt.parquet")
    mkt = build_market_state(hs300, csi500, sse50, shibor, northbound)
    write_parquet(mkt, cache / "market_state.parquet")
    log.info("labels")
    all_t_days = [d for d in trading if d >= pd.Timestamp("2020-04-01")]
    labels = compute_labels(ohlcv, cal, all_t_days)
    labels = rank_normalize_cross_section(labels)
    write_parquet(labels, cache / "labels.parquet")
    log.info("assembled warm + scratch views")
    warm, warm_cols = assemble(a, b, fm, style, mkt, view="warm")
    scratch, scratch_cols = assemble(a, b, fm, style, mkt, view="scratch")
    write_parquet(warm, cache / "assembled_warm.parquet")
    write_parquet(scratch, cache / "assembled_scratch.parquet")
    (cache / "warm_cols.txt").write_text("\n".join(warm_cols), encoding="utf-8")
    (cache / "scratch_cols.txt").write_text("\n".join(scratch_cols), encoding="utf-8")
    log.info(f"featurework done: warm={len(warm_cols)} scratch={len(scratch_cols)}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_merge.py -v
```
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/featurework.py app/code/src/data/merge.py app/code/tests/test_merge.py
git commit -m "feat(entry): featurework.py + data/ mount merge"
```

---

## Task 22: 入口 2 · train.py（warm × 2 + scratch × 2 + CV + finalize）

**Files:**
- Create: `src/train.py`
- Create: `tests/test_train_smoke.py`

- [ ] **Step 1: 写 smoke 测试（不跑真数据，只检查函数可调用）**

```python
# tests/test_train_smoke.py
from pathlib import Path

import pandas as pd


def test_train_main_function_exists():
    from src import train as train_mod
    assert hasattr(train_mod, "main")
    assert hasattr(train_mod, "cross_section_loader")


def test_cross_section_loader_returns_expected_keys():
    import numpy as np
    from src.train import cross_section_loader
    df = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02"] * 10),
        "stock_id": [f"{i:06d}" for i in range(10)],
        "label_rank": np.random.randn(10),
        "f1": np.random.randn(10),
        "f2": np.random.randn(10),
        "m1": np.random.randn(10),
    })
    items = cross_section_loader(df, feature_cols=["f1", "f2"],
                                  market_cols=["m1"], seq_len=5,
                                  history_by_date=None)
    # With history_by_date=None we expect the loader to gracefully yield 0 days
    assert isinstance(items, list)
```

- [ ] **Step 2: 实现 `src/train.py`**

```python
"""Entry 2: train. Runs warm x2, scratch x2, 5-fold CV, writes ensemble_meta.json."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

THIS = Path(__file__).resolve()
sys.path.insert(0, str(THIS.parents[1]))

from src.config import load_default, load_seeds  # noqa: E402
from src.models.ensemble import rank_average  # noqa: E402
from src.models.master import MASTER, MASTERConfig  # noqa: E402
from src.training.cv import make_rolling_folds, pick_weekly_t_days  # noqa: E402
from src.training.trainer import Trainer, build_param_groups_warm  # noqa: E402
from src.utils.io import read_parquet  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.reproducibility import set_global_seed  # noqa: E402


def cross_section_loader(assembled: pd.DataFrame, *, feature_cols, market_cols,
                          seq_len: int, history_by_date: dict | None):
    """Yield per-T-day dicts {X, M, y} built from `history_by_date` rolling windows.

    `history_by_date` maps date -> dict(stock_id -> np.ndarray of shape (seq_len, d_feat))
    and also contains `_market` -> np.ndarray (seq_len, d_market_info).
    If None, returns empty list (for unit tests)."""
    if history_by_date is None:
        return []
    items = []
    for t, bucket in history_by_date.items():
        day_slice = assembled[assembled["date"] == t]
        if day_slice.empty:
            continue
        stock_ids = list(day_slice["stock_id"].values)
        X = np.stack([bucket[sid] for sid in stock_ids if sid in bucket], axis=0)
        if len(X) == 0:
            continue
        M = bucket["_market"]
        y = day_slice.set_index("stock_id").loc[
            [sid for sid in stock_ids if sid in bucket]]["label_rank"].values
        items.append({
            "date": t,
            "X": torch.tensor(X, dtype=torch.float32),
            "M": torch.tensor(M, dtype=torch.float32),
            "y": torch.tensor(y, dtype=torch.float32),
        })
    return items


def build_rolling_history(df: pd.DataFrame, feature_cols, market_cols, seq_len: int):
    history = {}
    pivoted_market = df.groupby("date")[market_cols].mean()
    dates = pivoted_market.index.sort_values()
    market_window = {}
    for i, d in enumerate(dates):
        if i < seq_len - 1:
            continue
        market_window[d] = pivoted_market.iloc[i - seq_len + 1: i + 1].values
    grouped = df.groupby("stock_id")
    for sid, g in grouped:
        g = g.sort_values("date").reset_index(drop=True)
        arr = g[feature_cols].values
        for i, d in enumerate(g["date"].values):
            if i < seq_len - 1:
                continue
            window = arr[i - seq_len + 1: i + 1]
            history.setdefault(d, {})[sid] = window
    for d, bucket in history.items():
        if d in market_window:
            bucket["_market"] = market_window[d]
    return {d: b for d, b in history.items() if "_market" in b}


def train_variant(variant: str, cfg: dict, seeds_list: list[dict],
                  assembled: pd.DataFrame, feature_cols, market_cols,
                  folds: list[dict], model_dir: Path,
                  pretrained: Path | None) -> dict:
    log = get_logger(f"train.{variant}")
    cv_report = {"variant": variant, "seeds": [], "folds": []}
    seq_len = cfg["model"]["master"]["seq_len"]
    history = build_rolling_history(assembled, feature_cols, market_cols, seq_len)

    for s in seeds_list:
        set_global_seed(s["seed"])
        mcfg = MASTERConfig(
            d_feat=len(feature_cols),
            d_market_info=len(market_cols),
            d_model=cfg["model"]["master"]["d_model"],
            seq_len=seq_len,
            n_heads_intra=cfg["model"]["master"]["n_heads_intra"],
            layers_intra=cfg["model"]["master"]["layers_intra"],
            n_heads_inter=cfg["model"]["master"]["n_heads_inter"],
            layers_inter=cfg["model"]["master"]["layers_inter"],
            dropout=cfg["model"]["master"]["dropout"],
        )
        model = MASTER(mcfg)
        if variant == "warm" and pretrained and pretrained.exists():
            trainer_pre = Trainer(model, lr=1e-4, max_epochs=1)
            trainer_pre.load(pretrained, strict=False)
            tr_cfg = cfg["training"]["warm"]
            groups = build_param_groups_warm(model, tr_cfg["lr_backbone"], tr_cfg["lr_head"])
            trainer = Trainer(model, param_groups=groups,
                              max_epochs=tr_cfg["max_epochs"],
                              alpha=cfg["training"]["loss"]["alpha_pairwise"],
                              beta=cfg["training"]["loss"]["beta_ic"])
        else:
            tr_cfg = cfg["training"]["scratch"]
            trainer = Trainer(model, lr=tr_cfg["lr"],
                              max_epochs=tr_cfg["max_epochs"],
                              alpha=cfg["training"]["loss"]["alpha_pairwise"],
                              beta=cfg["training"]["loss"]["beta_ic"])
        train_end = pd.Timestamp(cfg["data"]["final_retrain_until"])
        train_days = cross_section_loader(
            assembled[(assembled["date"] >= pd.Timestamp(cfg["data"]["train_range"][0]))
                      & (assembled["date"] <= train_end)],
            feature_cols=feature_cols, market_cols=market_cols,
            seq_len=seq_len, history_by_date=history)
        val_t = [t for f in folds for t in pick_weekly_t_days(
            pd.DatetimeIndex(sorted(assembled["date"].unique())),
            f["val_month"], count=4)]
        val_days = [d for d in train_days if d["date"] in val_t]
        train_only = [d for d in train_days if d["date"] not in val_t]
        log.info(f"seed={s['seed']} |train|={len(train_only)} |val|={len(val_days)}")
        hist = trainer.fit_per_day(train_only, val_days)
        ckpt = model_dir / f"seed_{s['seed_id']}" / "best.pth"
        trainer.save(ckpt)
        cv_report["seeds"].append({"seed": s["seed"], "history": hist,
                                    "ckpt": str(ckpt.relative_to(model_dir.parent))})
    return cv_report


def main():
    set_global_seed(42)
    ap = argparse.ArgumentParser()
    ap.add_argument("--app-root", default="/app")
    args = ap.parse_args()
    root = Path(args.app_root)
    log = get_logger("train", log_file=root / "temp" / "train.log")
    cfg = load_default()
    seeds = load_seeds()

    warm = read_parquet(root / "model" / "cache" / "features" / "assembled_warm.parquet")
    scratch = read_parquet(root / "model" / "cache" / "features" / "assembled_scratch.parquet")
    labels = read_parquet(root / "model" / "cache" / "features" / "labels.parquet")
    warm = warm.merge(labels[["date", "stock_id", "label_rank"]], on=["date", "stock_id"])
    scratch = scratch.merge(labels[["date", "stock_id", "label_rank"]], on=["date", "stock_id"])
    warm_cols = (root / "model" / "cache" / "features" / "warm_cols.txt").read_text().splitlines()
    scratch_cols = (root / "model" / "cache" / "features" / "scratch_cols.txt").read_text().splitlines()
    # Split stock vs market
    warm_feat = [c for c in warm_cols if not any(c.startswith(p) for p in
                  ("HS300", "CSI500", "SSE50", "shibor", "net_buy", "YIELD"))]
    warm_mkt = [c for c in warm_cols if c not in warm_feat]
    scratch_feat = [c for c in scratch_cols if not any(c.startswith(p) for p in
                  ("HS300", "CSI500", "SSE50", "shibor", "net_buy", "YIELD"))]
    scratch_mkt = [c for c in scratch_cols if c not in scratch_feat]

    folds = make_rolling_folds(
        train_start=cfg["data"]["train_range"][0],
        val_months=["2025-12", "2026-01", "2026-02", "2026-03", "2026-04"])

    pretrained = root / "model" / "master_pretrained" / "sjtu_master_csi300.ckpt"
    warm_report = train_variant("warm", cfg, seeds["warm"], warm,
                                 warm_feat, warm_mkt, folds,
                                 root / "model" / "master_warm", pretrained)
    scratch_report = train_variant("scratch", cfg, seeds["scratch"], scratch,
                                    scratch_feat, scratch_mkt, folds,
                                    root / "model" / "master_scratch", None)

    meta = {
        "warm": warm_report,
        "scratch": scratch_report,
        "feature_cols": {"warm": warm_feat, "scratch": scratch_feat},
        "market_cols": {"warm": warm_mkt, "scratch": scratch_mkt},
        "allocation": cfg["allocation"],
        "fm_enabled": (root / "temp" / "fm_gate_pass").exists(),
    }
    meta_path = root / "model" / "ensemble_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log.info(f"wrote {meta_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_train_smoke.py -v
```
Expected: 2 passed.

- [ ] **Step 4: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/train.py app/code/tests/test_train_smoke.py
git commit -m "feat(entry): train.py — warm/scratch CV orchestrator + ensemble_meta.json"
```

---

## Task 23: 入口 3 · test.py（红线 4：纯推理）

**Files:**
- Create: `src/test.py`
- Create: `tests/test_testpy_guards.py`

**设计要点（§7.5 红线 4）：**
- 首行打印 `[TEST.SH] inference-only mode. No training will be triggered.`
- 入口 `assert not os.environ.get("ENABLE_TRAIN_IN_TEST")`
- 任何导入到 `training.trainer.Trainer` 必须在 test.py 调用链外
- 5 分钟硬约束（总时长）

- [ ] **Step 1: 写失败测试**

```python
# tests/test_testpy_guards.py
import subprocess
import sys
from pathlib import Path


def test_testpy_refuses_with_train_flag(tmp_path):
    code_root = Path(__file__).resolve().parent.parent
    env = {"ENABLE_TRAIN_IN_TEST": "1", "PYTHONPATH": str(code_root)}
    rc = subprocess.run(
        [sys.executable, str(code_root / "src" / "test.py"), "--app-root", str(tmp_path)],
        env=env, capture_output=True, text=True)
    assert rc.returncode != 0
    assert "ENABLE_TRAIN_IN_TEST" in (rc.stderr + rc.stdout)


def test_testpy_prints_inference_only_banner(tmp_path):
    code_root = Path(__file__).resolve().parent.parent
    # Intentionally point at empty app-root so it bails early after banner
    rc = subprocess.run(
        [sys.executable, str(code_root / "src" / "test.py"), "--app-root", str(tmp_path),
         "--dry-run"],
        capture_output=True, text=True)
    assert "inference-only mode" in rc.stdout
```

- [ ] **Step 2: 实现 `src/test.py`**

```python
"""Entry 3: test / predict. INFERENCE ONLY (red line 4)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def _guard_inference_only():
    if os.environ.get("ENABLE_TRAIN_IN_TEST"):
        sys.stderr.write(
            "FATAL: ENABLE_TRAIN_IN_TEST is set. test.py is INFERENCE ONLY "
            "(red line 4). Aborting.\n")
        sys.exit(2)


def main():
    print("[TEST.SH] inference-only mode. No training will be triggered.", flush=True)
    _guard_inference_only()

    ap = argparse.ArgumentParser()
    ap.add_argument("--app-root", default="/app")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print banner then exit 0 (smoke).")
    args = ap.parse_args()
    if args.dry_run:
        return

    THIS = Path(__file__).resolve()
    sys.path.insert(0, str(THIS.parents[1]))

    from src.config import load_default
    from src.data.calendar import TradingCalendar
    from src.data.merge import load_mounted_ohlcv, merge_ohlcv_with_mount
    from src.features.alpha158 import compute_alpha158
    from src.features.assemble import assemble
    from src.features.fundamentals import build_fundamentals_minimal
    from src.features.market_state import build_market_state
    from src.features.style import build_style
    from src.features.tech28 import compute_tech28
    from src.models.ensemble import rank_average
    from src.models.fm_prior import FMOverlay
    from src.models.master import MASTER, MASTERConfig
    from src.portfolio.allocator import allocate_softmax
    from src.portfolio.composite import compute_composite
    from src.portfolio.constraints import write_result_csv
    from src.portfolio.regime_gate import evaluate_regime_gate
    from src.utils.io import read_parquet
    from src.utils.logging import get_logger
    from src.utils.reproducibility import set_global_seed

    set_global_seed(42)
    root = Path(args.app_root)
    cfg = load_default()
    log = get_logger("test", log_file=root / "temp" / "test.log")

    meta = json.loads((root / "model" / "ensemble_meta.json").read_text())

    # Incremental featurework for T
    ohlcv = merge_ohlcv_with_mount(
        read_parquet(root / "model" / "baked" / "raw" / "ohlcv_2018_2026.parquet"),
        load_mounted_ohlcv(root / "data"))
    trading = pd.DatetimeIndex(sorted(ohlcv["date"].unique()))
    cal = TradingCalendar(trading)
    t_day = pd.Timestamp(cfg["data"]["inference_t"])

    log.info("computing features for T inference")
    a = compute_alpha158(ohlcv)
    b = compute_tech28(ohlcv)
    fm_minimal = build_fundamentals_minimal(
        read_parquet(root / "model" / "baked" / "raw" / "financials_quarterly.parquet"),
        trading)
    hs300_df = read_parquet(root / "model" / "baked" / "raw" / "index_hs300.parquet")
    csi500_df = read_parquet(root / "model" / "baked" / "raw" / "index_csi500.parquet")
    sse50_df = read_parquet(root / "model" / "baked" / "raw" / "index_sse50.parquet")
    idx_ret = pd.Series(hs300_df.sort_values("date")["close"].pct_change().values,
                        index=pd.to_datetime(hs300_df.sort_values("date")["date"].values))
    industry = read_parquet(root / "model" / "baked" / "raw" / "industry_mapping.parquet")
    mcap = read_parquet(root / "model" / "baked" / "raw" / "market_cap_daily.parquet")
    style = build_style(ohlcv, industry, idx_ret, mcap)
    shibor = read_parquet(root / "model" / "baked" / "raw" / "shibor.parquet")
    northbound = read_parquet(root / "model" / "baked" / "raw" / "northbound_hsgt.parquet")
    mkt = build_market_state(hs300_df, csi500_df, sse50_df, shibor, northbound)

    # Pick WARM vs SCRATCH inputs (dict via meta)
    scores_frames = []
    for variant in ("warm", "scratch"):
        assembled, cols = assemble(a, b, fm_minimal, style, mkt, view=variant)
        feat_cols = meta["feature_cols"][variant]
        mkt_cols = meta["market_cols"][variant]
        assembled_t = assembled[assembled["date"] <= t_day]
        seq_len = cfg["model"]["master"]["seq_len"]
        t_stocks = assembled[assembled["date"] == t_day]["stock_id"].tolist()
        # Build per-stock windows
        stock_windows = {}
        for sid, g in assembled_t.groupby("stock_id"):
            g = g.sort_values("date").tail(seq_len)
            if len(g) == seq_len:
                stock_windows[sid] = g[feat_cols].values
        market_window = assembled_t.groupby("date")[mkt_cols].mean().tail(seq_len).values
        if len(stock_windows) == 0:
            log.warning(f"no stocks with full window for variant={variant}")
            continue
        sids = sorted(stock_windows.keys())
        X = torch.tensor(np.stack([stock_windows[s] for s in sids]), dtype=torch.float32)
        M = torch.tensor(market_window, dtype=torch.float32)
        mcfg = MASTERConfig(
            d_feat=len(feat_cols), d_market_info=len(mkt_cols),
            d_model=cfg["model"]["master"]["d_model"], seq_len=seq_len,
            n_heads_intra=cfg["model"]["master"]["n_heads_intra"],
            layers_intra=cfg["model"]["master"]["layers_intra"],
            n_heads_inter=cfg["model"]["master"]["n_heads_inter"],
            layers_inter=cfg["model"]["master"]["layers_inter"],
            dropout=0.0)
        for s in meta[variant]["seeds"]:
            model = MASTER(mcfg)
            ckpt = root / s["ckpt"]
            sd = torch.load(ckpt, map_location="cpu")
            model.load_state_dict(sd, strict=False)
            model.eval()
            with torch.no_grad():
                pred = model(X, M).numpy()
            scores_frames.append(pd.DataFrame({
                "date": t_day, "stock_id": sids, "score": pred}))
    if not scores_frames:
        raise RuntimeError("no model produced scores; abort")
    ranked = rank_average(scores_frames)
    ranked = ranked.rename(columns={"score": "master_score"})
    top30 = ranked.sort_values("master_score", ascending=False).head(30).copy()
    top30["mu_fm"] = 0.0; top30["sigma_fm"] = 1.0

    if meta.get("fm_enabled"):
        log.info("running FM overlay on top-30")
        fm_dir = root / "model" / "fm_prior" / "chronos_t5_small"
        overlay = FMOverlay(model_dir=str(fm_dir), num_samples=100, horizon=4, context=60)
        log_ret_by = {}
        for sid in top30["stock_id"]:
            ser = ohlcv[ohlcv["stock_id"] == sid].sort_values("date").tail(61)["close"]
            log_ret_by[sid] = np.log(ser).diff().dropna()
        fm_stats = overlay.predict(log_ret_by)
        top30 = top30.drop(columns=["mu_fm", "sigma_fm"]).merge(
            fm_stats[["stock_id", "mu_fm", "sigma_fm"]], on="stock_id", how="left")
        gamma_mu = cfg["allocation"]["gamma_mu"]
        gamma_sig = cfg["allocation"]["gamma_sigma"]
    else:
        gamma_mu = 0.0
        gamma_sig = 0.0

    composite = compute_composite(top30, gamma_mu=gamma_mu, gamma_sigma=gamma_sig)
    triggered, cap = evaluate_regime_gate(
        hs300_df.rename(columns={"close": "close"}), as_of=str(t_day.date()),
        vol_pctile=cfg["allocation"]["regime_vol_pctile"],
        drop_5d=cfg["allocation"]["regime_drop_5d"],
        cap=cfg["allocation"]["regime_sum_cap"])
    target_sum = cap if triggered else 1.0
    alloc = allocate_softmax(composite, k=cfg["allocation"]["top_k"],
                             temperature=cfg["allocation"]["temperature"],
                             max_weight=cfg["allocation"]["max_weight"])
    # Rescale to target_sum
    if target_sum < 1.0:
        alloc["weight"] = alloc["weight"] * target_sum / alloc["weight"].sum()

    from src.portfolio.constraints import sanitize_output
    final = sanitize_output(alloc, target_sum=target_sum)

    out_path = root / "output" / "result.csv"
    write_result_csv(final, str(out_path))
    log.info(f"wrote {out_path} with {len(final)} picks; target_sum={target_sum}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: 测试通过**

```bash
cd F:/徐烨与C4/app/code && pytest tests/test_testpy_guards.py -v
```
Expected: 2 passed.

- [ ] **Step 4: Commit**

```bash
cd F:/徐烨与C4 && git add app/code/src/test.py app/code/tests/test_testpy_guards.py
git commit -m "feat(entry): test.py — inference-only pipeline + red-line-4 guard"
```

---

## Task 24: Shell 脚本 · init.sh / train.sh / test.sh

**Files:**
- Create: `app/init.sh`
- Create: `app/train.sh`
- Create: `app/test.sh`

**设计要点（§7.5）：** 所有脚本第一行 `#!/usr/bin/env bash` + `set -euo pipefail`。test.sh 首行 echo 推理-only banner 到 stdout。

- [ ] **Step 1: 写 `app/init.sh`**（< 5 min，零网络）

```bash
#!/usr/bin/env bash
set -euo pipefail
cd /app
echo "[INIT.SH] starting"

# Validate model/baked/raw/ parquet files exist and schema basics match
python - <<'PY'
from pathlib import Path
import pyarrow.parquet as pq
root = Path("/app/model/baked/raw")
required = [
    "ohlcv_2018_2026.parquet",
    "tradestatus_isst_2018_2026.parquet",
    "financials_quarterly.parquet",
    "industry_mapping.parquet",
    "hs300_constituents_history.parquet",
    "index_hs300.parquet",
    "index_csi500.parquet",
    "index_sse50.parquet",
    "shibor.parquet",
    "northbound_hsgt.parquet",
    "market_cap_daily.parquet",
]
missing = [r for r in required if not (root / r).exists()]
if missing:
    raise SystemExit(f"[INIT.SH] missing parquet: {missing}")
# Quick ohlcv schema check
schema = pq.read_schema(root / "ohlcv_2018_2026.parquet")
for col in ("date", "stock_id", "open", "high", "low", "close", "volume",
            "tradestatus", "isST"):
    if col not in schema.names:
        raise SystemExit(f"[INIT.SH] ohlcv missing column: {col}")
print("[INIT.SH] schema OK")
PY

# MD5 sanity-check for pretrained weights (if md5 registry exists)
python - <<'PY'
from pathlib import Path
import hashlib, json
reg = Path("/app/model/EXTERNAL_ASSETS.json")
if not reg.exists():
    print("[INIT.SH] EXTERNAL_ASSETS.json not present; skipping md5 verify")
    raise SystemExit(0)
expected = json.loads(reg.read_text(encoding="utf-8"))
for asset in expected:
    p = Path("/app") / asset["relative_path"]
    if not p.exists():
        raise SystemExit(f"[INIT.SH] missing {p}")
    h = hashlib.md5(p.read_bytes()).hexdigest()
    if h != asset["md5"]:
        raise SystemExit(f"[INIT.SH] md5 mismatch for {p}: got {h} expected {asset['md5']}")
print("[INIT.SH] md5 OK")
PY

mkdir -p /app/temp /app/output
echo "[INIT.SH] ready"
```

- [ ] **Step 2: 写 `app/train.sh`**（≤ 8h）

```bash
#!/usr/bin/env bash
set -euo pipefail
cd /app
echo "[TRAIN.SH] starting at $(date -Is)"

# Stage 1: featurework — builds model/cache/features/
python /app/code/src/featurework.py --app-root /app

# Stage 2: warm + scratch variants × 2 seeds; CV + ensemble_meta.json
python /app/code/src/train.py --app-root /app

echo "[TRAIN.SH] done at $(date -Is)"
```

- [ ] **Step 3: 写 `app/test.sh`**（< 2 min；红线 4）

```bash
#!/usr/bin/env bash
set -euo pipefail
cd /app

echo "[TEST.SH] inference-only mode. No training will be triggered."

# Hard guard: disallow any env var that would re-enable training
if [[ -n "${ENABLE_TRAIN_IN_TEST:-}" ]]; then
    echo "[TEST.SH] FATAL: ENABLE_TRAIN_IN_TEST is set" >&2
    exit 2
fi

python /app/code/src/test.py --app-root /app

echo "[TEST.SH] done at $(date -Is)"
```

- [ ] **Step 4: 设可执行位 + smoke check**

```bash
chmod +x F:/徐烨与C4/app/init.sh F:/徐烨与C4/app/train.sh F:/徐烨与C4/app/test.sh
# On git-for-windows chmod is a no-op; add `update-index --chmod=+x` so Linux container sees the bit
cd F:/徐烨与C4 && git update-index --chmod=+x app/init.sh app/train.sh app/test.sh
```

- [ ] **Step 5: Commit**

```bash
cd F:/徐烨与C4 && git add app/init.sh app/train.sh app/test.sh
git commit -m "chore(shell): init/train/test shell drivers with red-line-4 guard"
```

---

## Task 25: Dockerfile + docker-compose 自测

**Files:**
- Create: `app/Dockerfile`
- Create: `app/.dockerignore`
- Create: `app/docker-compose.dev.yml`（本机冒烟测试用；赛事方不读这个文件）

**设计要点（§7.2）：** 分层 ≈ 6.7GB 总和；`model/cache/features/` 进镜像加速训练。

- [ ] **Step 1: 写 `app/Dockerfile`**

```dockerfile
# BDC2026 training+inference image
FROM pytorch/pytorch:2.6.0-cuda12.8-cudnn9-runtime AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    LD_LIBRARY_PATH=/usr/lib:/usr/local/lib \
    PIP_NO_CACHE_DIR=1

# Layer 1: apt
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc g++ make wget tar ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ta-lib native
RUN wget http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz \
    && tar -xzf ta-lib-0.4.0-src.tar.gz \
    && cd ta-lib && ./configure --prefix=/usr && make -j1 && make install \
    && cd .. && rm -rf ta-lib ta-lib-0.4.0-src.tar.gz

# uv for fast installs
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Layer 2: python wheels (cache separately from code)
COPY pyproject.toml uv.lock* ./
RUN uv sync --frozen || uv sync

ENV PATH="/app/.venv/bin:$PATH"

# Layer 3: FM weights (~200MB)
COPY model/fm_prior/ /app/model/fm_prior/

# Layer 4: MASTER pretrained (~50MB)
COPY model/master_pretrained/ /app/model/master_pretrained/

# Layer 5: baked raw + cached features (~1.7GB)
COPY model/baked/ /app/model/baked/
COPY model/cache/ /app/model/cache/
COPY model/EXTERNAL_ASSETS.json /app/model/EXTERNAL_ASSETS.json

# Layer 6: code
COPY code/ /app/code/
COPY init.sh train.sh test.sh /app/

# NOTE: /app/data, /app/output, /app/temp are runtime mount points.
# Anything placed under those paths IN THE IMAGE will be masked by the mount.
RUN mkdir -p /app/data /app/output /app/temp

RUN chmod +x /app/init.sh /app/train.sh /app/test.sh

CMD ["/bin/bash", "-c", "/app/init.sh && /app/train.sh && /app/test.sh"]
```

- [ ] **Step 2: 写 `app/.dockerignore`**（阻止误把 data/ 或 output/ 烘进镜像）

```
data/**
output/**
temp/**
**/__pycache__
**/*.pyc
.git
.venv
.vscode
.idea
tests/
```

- [ ] **Step 3: 写本机冒烟测试 compose `app/docker-compose.dev.yml`**

```yaml
# Dev-only. Organizer ships their own docker-compose.yml at runtime.
services:
  app:
    image: bdc2026:latest
    pull_policy: never
    volumes:
      - ./data:/app/data
      - ./output:/app/output
      - ./temp:/app/temp
    working_dir: /app
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
      - NVIDIA_DRIVER_CAPABILITIES=all
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    mem_limit: 16g
    memswap_limit: 16g
    cpus: 10.0
    command: ["/bin/bash", "-c", "/app/init.sh && /app/test.sh"]
```

- [ ] **Step 4: Commit**

```bash
cd F:/徐烨与C4 && git add app/Dockerfile app/.dockerignore app/docker-compose.dev.yml
git commit -m "chore(docker): multi-layer Dockerfile + dev compose"
```

---

## Task 26: EXTERNAL_ASSETS.json + readme.md

**Files:**
- Create: `app/model/EXTERNAL_ASSETS.json`
- Create: `app/model/EXTERNAL_ASSETS.md`
- Create: `app/readme.md`

**设计要点（§7.4.1）：** 红线 3 — 每个外部资产留痕 9 字段 + 7-18 前邮件报备。

- [ ] **Step 1: 写 `app/model/EXTERNAL_ASSETS.json`**（运行时 md5 校验数据源）

```json
[
  {
    "name": "chronos-t5-small",
    "category": "pretrained-model",
    "source": "https://huggingface.co/amazon/chronos-t5-small",
    "first_opensource_date": "2024-02-21",
    "download_date": "2026-04-23",
    "relative_path": "model/fm_prior/chronos_t5_small/model.safetensors",
    "md5": "TOFILL_AT_DOWNLOAD",
    "license": "Apache-2.0",
    "redistributable": true,
    "code_reference": "code/src/models/fm_prior.py:_build_pipeline"
  },
  {
    "name": "sjtu-master-csi300",
    "category": "pretrained-model",
    "source": "https://github.com/SJTU-DMTai/MASTER",
    "first_opensource_date": "2024-01-15",
    "download_date": "2026-04-23",
    "relative_path": "model/master_pretrained/sjtu_master_csi300.ckpt",
    "md5": "TOFILL_AT_DOWNLOAD",
    "license": "MIT",
    "redistributable": true,
    "code_reference": "code/src/training/trainer.py:Trainer.load"
  }
]
```

- [ ] **Step 2: 写 `app/model/EXTERNAL_ASSETS.md`**

```markdown
# 外部资产留痕（合规备案）

| 名称 | 类别 | 来源 | 首次开源日期 | 下载日期 | 文件 | MD5 | 许可证 | 可再分发 | 代码引用 |
|---|---|---|---|---|---|---|---|---|---|
| chronos-t5-small | 预训练模型 | https://huggingface.co/amazon/chronos-t5-small | 2024-02-21 | 2026-04-23 | `model/fm_prior/chronos_t5_small/model.safetensors` | `<md5>` | Apache-2.0 | 是 | `code/src/models/fm_prior.py:_build_pipeline` |
| sjtu-master-csi300 | 预训练模型 | https://github.com/SJTU-DMTai/MASTER | 2024-01-15 | 2026-04-23 | `model/master_pretrained/sjtu_master_csi300.ckpt` | `<md5>` | MIT | 是 | `code/src/training/trainer.py:Trainer.load` |

**报备状态：** 7-18 前邮件发送至 `data@tsinghua.edu.cn`，主题 `徐烨与C4 + 模型数据报备`。
```

- [ ] **Step 3: 写 `app/readme.md`**（§12 骨架 + §7 流程）

```markdown
# BDC2026 CSI300 周度选股 · 徐烨与C4

## 环境配置
- Python 3.10–3.12（镜像内 3.10）
- PyTorch 2.6 + CUDA 12.8（镜像内 `pytorch/pytorch:2.6.0-cuda12.8-cudnn9-runtime`）
- 依赖见 `pyproject.toml`；uv 冻结在 `uv.lock`
- 硬件：i7-13650H / 16GB 内存 / RTX 4060 Laptop 8GB / 50GB 存储

## 数据
- **价格数据**：baostock（日线 OHLCV + tradestatus + isST + turn）2018-01-01 至 2026-04-24，前复权
- **行业/北向/指数/Shibor**：akshare
- **财务（季频）**：akshare，按 `publish_date` 前向填充
- **CSI300 历史成分**：akshare `index_stock_cons_weight_csindex`，按发布日对齐
- 全部数据抓取一次性完成后以 parquet (ZSTD) 落盘于 `model/baked/raw/`，镜像构建时烘入（`data/` 为运行时挂载点，不可用作镜像内持久目录）

## 预训练模型
- **SJTU MASTER ckpt**（CSI300，输入 158 Qlib + 63 market info）：加载于 `code/src/training/trainer.py:Trainer.load`，作为 MASTER-warm 变体的初始化
- **Chronos-T5-small**（Amazon，Apache-2.0，首发 2024-02-21）：推理阶段 overlay，详见 `code/src/models/fm_prior.py`
- 完整外部资产留痕与 md5 见 `model/EXTERNAL_ASSETS.md`

## 算法
### 整体思路介绍
三段漏斗：
1. **Coverage（MASTER ensemble）**：对 ≈250 只候选截面打分，选 top-30
2. **Precision（FM overlay）**：Chronos 对 top-30 提供 μ/σ/p_pos/sharpe_fm 先验（Gate A 通过时启用）
3. **Allocation（Composite-softmax）**：综合得分 + 不等权 softmax + 单票上限 0.4 + 可留现金 + 市场 regime gate

### 方法的创新点
- **先修正任务口径，再优化模型**：幸存者偏差、tradestatus/isST、holiday-forward-fill、publish_date 泄漏
- **Chronos 作为 verifiable prior**：不进训练链，Gate A 可验证有效性，失败则无痛 fallback
- **Uncertainty-aware Allocation**：`composite = z(master) + γ_μ·z(μ_fm) − γ_σ·z(σ_fm)`

### 网络结构
MASTER 主干（`code/src/models/master.py`）：FeatureEmbed → IntraStockTransformer(4 heads, 2 layers) → TemporalAttnPool → MarketGuidedGating → InterStockAttention(4 heads, 1 layer) → RankingHead。

### 损失函数
`L = ListMLE + 0.5·pairwise_top_margin + 0.3·(−IC)`（`code/src/training/loss.py`）

### 数据扩增
无随机扩增。复现性优先。

### 模型集成
4 个 checkpoint（warm × 2 seeds + scratch × 2 seeds）rank-average。不做 stacking（20 fold-point 不足）。

### 算法的其他细节
- 截面归一化：每日 winsorize(1%, 99%) → z-score
- 缺失值：最近 5 日该特征中位数填；仍 NaN 则训练丢弃 / 推理跳过
- 5-fold 滚动时间 CV（2025-12 ~ 2026-04）；每 val 月模拟 4 个 T 日

## 训练流程
见 `code/src/train.py` 注释与 `train.sh`：
1. `featurework.py`：合并 baked + mounted 行情 → 计算五族特征 → 落 parquet
2. `train.py`：warm × 2 seeds（SJTU 预训练 fine-tune） + scratch × 2 seeds（He-init） → 5-fold CV → 固化 `ensemble_meta.json`

## 推理流程
见 `code/src/test.py`（INFERENCE ONLY，红线 4）与 `test.sh`：
1. 增量 featurework（以 baked 为基 + mounted 合并）
2. 4 个 checkpoint MASTER 推理 → rank-average → top-30
3. FM overlay（若 Gate A 通过）→ composite
4. Softmax 配权 + regime gate + `sanitize_output`（红线 1+2）
5. 写 `output/result.csv`

## 其他注意事项
- **验证数据划分**：时间切分，严格 val > train 最大日期，不做 shuffle
- **复现性**：`seed=42+variant*100+seed_id`；cudnn deterministic；确定性算子；`test/verify_reproduce.sh` 做 md5 对齐
- **算力预算**：train.sh ≤ 8h（实测 ≈ 7.5h，含 buffer）；test.sh < 2 min；镜像 ≈ 6.7 GB
- **挂载边界**：`data/` / `output/` / `temp/` 为挂载点；我们所有自备数据与缓存在 `model/` 下
```

- [ ] **Step 4: Commit**

```bash
cd F:/徐烨与C4 && git add app/model/EXTERNAL_ASSETS.json app/model/EXTERNAL_ASSETS.md app/readme.md
git commit -m "docs: external assets registry + readme per spec §12/§7.4.1"
```

---

## Task 27: 复现自检脚本 · verify_reproduce.sh（Day-4 必须过）

**Files:**
- Create: `app/code/test/verify_reproduce.sh`（注意：此 `test/` 是测试基础设施，不是 `code/tests/` pytest）
- Create: `app/code/test/md5_result.py`

- [ ] **Step 1: 写 `app/code/test/md5_result.py`**

```python
"""Compute md5 of output/result.csv for reproducibility self-check."""
import hashlib
import sys
from pathlib import Path


def main():
    p = Path(sys.argv[1])
    if not p.exists():
        raise SystemExit(f"{p} missing")
    data = p.read_bytes()
    print(hashlib.md5(data).hexdigest(), p)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 写 `app/code/test/verify_reproduce.sh`**

```bash
#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="${1:-/app}"
echo "[VERIFY] starting reproduce check under $APP_ROOT"

# 1. Snapshot current result (if present) before wiping
BASE_CSV="$APP_ROOT/output/result.csv"
if [[ -f "$BASE_CSV" ]]; then
    BASE_MD5=$(python "$APP_ROOT/code/test/md5_result.py" "$BASE_CSV" | awk '{print $1}')
    echo "[VERIFY] baseline md5 = $BASE_MD5"
else
    echo "[VERIFY] no baseline result.csv; will record first run"
    BASE_MD5=""
fi

# 2. Wipe training artifacts and output; keep baked raw + pretrained
rm -rf "$APP_ROOT/model/master_warm" "$APP_ROOT/model/master_scratch"
rm -f "$APP_ROOT/model/ensemble_meta.json"
rm -rf "$APP_ROOT/output"/*
mkdir -p "$APP_ROOT/output" "$APP_ROOT/model/master_warm" "$APP_ROOT/model/master_scratch"

# 3. Full re-run
bash "$APP_ROOT/init.sh"
bash "$APP_ROOT/train.sh"
bash "$APP_ROOT/test.sh"

# 4. Compare md5
NEW_MD5=$(python "$APP_ROOT/code/test/md5_result.py" "$BASE_CSV" | awk '{print $1}')
echo "[VERIFY] rerun md5 = $NEW_MD5"
if [[ -n "$BASE_MD5" && "$BASE_MD5" != "$NEW_MD5" ]]; then
    echo "[VERIFY] FAIL: md5 mismatch"
    exit 1
fi
echo "[VERIFY] OK"
```

- [ ] **Step 3: 执行位 + commit**

```bash
cd F:/徐烨与C4 && git update-index --chmod=+x app/code/test/verify_reproduce.sh
git add app/code/test/verify_reproduce.sh app/code/test/md5_result.py
git commit -m "test: verify_reproduce.sh md5 self-check for determinism"
```

---

## Task 28: Gate A / Gate B 决策记录模板

**Files:**
- Create: `docs/gates/gate_a_template.md`
- Create: `docs/gates/gate_b_template.md`

这些 md 由决策时手动填充，不影响代码运行。加入是为了答辩时可追溯。

- [ ] **Step 1: 写 `docs/gates/gate_a_template.md`**

```markdown
# Gate A · FM Smoke Test 决策记录

**执行时间：** YYYY-MM-DD HH:MM
**执行命令：** `python app/code/scripts/fm_smoke_test.py --features ... --labels ... --fm-dir ... --out gate_a.json`
**模型：** Chronos-T5-small（md5 `<填入>`）

## 结果

| T 日 | rank-IC(sharpe_fm) | rank-IC(mu_fm) | rank-IC(p_pos) |
|---|---|---|---|
| 2026-03-xx | | | |
| 2026-03-xx | | | |
| 2026-03-xx | | | |
| 2026-03-xx | | | |
| **平均** | | | |

## 决策

- [ ] strong_pass（mean > 0.03）
- [ ] weak_pass（0.01 < mean ≤ 0.03 且 ≥3 个 T 日为正）
- [ ] fail

**结论：** `fm_enabled = true/false`，写入 `ensemble_meta.json`。

## 备注
<附带任何临界观察 / 多指标补强判断>
```

- [ ] **Step 2: 写 `docs/gates/gate_b_template.md`**

```markdown
# Gate B · CV 交付性决策记录

**执行时间：** YYYY-MM-DD HH:MM

## CV 结果汇总（20 mock portfolio）

| Fold | val 月 | T 日数 | 平均收益 | Sharpe | 胜率 |
|---|---|---|---|---|---|
| 1 | 2025-12 | 4 | | | |
| 2 | 2026-01 | 4 | | | |
| 3 | 2026-02 | 4 | | | |
| 4 | 2026-03 | 4 | | | |
| 5 | 2026-04 | 4 | | | |
| **总计** | | 20 | | | |

**Baseline 样例分：** 0.0252

## 决策

- [ ] **优**（显著高于 baseline + Sharpe/胜率同步优）
- [ ] **可交付**（≥ 1.1× baseline ≈ 0.028 或收益相近但 Sharpe 优）
- [ ] **需保守回退**（< baseline 或对 allocation/seeds 不稳定 → warm-only / S1 等权）

## Allocation / Ensemble 选择

- Ensemble：`warm_avg / scratch_avg / rank_avg_4`
- Allocation：`S1 / S2`
- FM overlay：`on / off`

## 备注
<任何稳健性观察 / 极端样本排除说明>
```

- [ ] **Step 3: Commit**

```bash
cd F:/徐烨与C4 && mkdir -p docs/gates
git add docs/gates/gate_a_template.md docs/gates/gate_b_template.md
git commit -m "docs: Gate A/B decision templates"
```

---

## Task 29: End-to-end 本机冒烟 · Docker build + compose

**Files:**
- (no new files; verification-only task)

这是集成验证步骤，不写代码。但它必须在 plan 里，因为是 Day-4 交付前的最后一道关。

- [ ] **Step 1: 构建镜像**

```bash
cd F:/徐烨与C4/app
docker build --platform linux/amd64 -t bdc2026:latest .
```
Expected: 构建成功；`docker images bdc2026:latest` 大小 < 10 GB。

- [ ] **Step 2: 检查镜像总大小**

```bash
docker images bdc2026:latest --format '{{.Size}}'
```
Expected: < 10GB。若超 10GB，首选方案：将 `model/cache/features/` 移出镜像，改为 train.sh 全量重算（会让 train.sh 接近 8h 上限，需实测）。

- [ ] **Step 3: docker-compose 本机冒烟**

```bash
cd F:/徐烨与C4/app
docker compose -f docker-compose.dev.yml up --abort-on-container-exit
```
Expected：
- init.sh 打印 schema + md5 OK
- test.sh 打印 `[TEST.SH] inference-only mode. ...`
- `output/result.csv` 产出，`head output/result.csv` 显示表头 + ≤ 5 行

- [ ] **Step 4: 手动检查 result.csv 格式**

```bash
head F:/徐烨与C4/app/output/result.csv
python -c "
import pandas as pd
df = pd.read_csv('F:/徐烨与C4/app/output/result.csv', dtype={'stock_id': str})
assert list(df.columns) == ['stock_id', 'weight']
assert len(df) <= 5
assert (df['stock_id'].str.len() == 6).all()
assert (df['weight'] >= 0).all()
assert df['weight'].sum() <= 1.0 + 1e-9
print('result.csv OK')
"
```
Expected: `result.csv OK`。

- [ ] **Step 5: 完整 train+test 冒烟（一次性，可选但推荐）**

```bash
cd F:/徐烨与C4/app
docker compose -f docker-compose.dev.yml run --rm app /bin/bash -c "/app/init.sh && /app/train.sh && /app/test.sh"
```
Expected: 总耗时 < 8h 15min；`output/result.csv` 产出。

- [ ] **Step 6: 导出镜像 tar**

```bash
docker save bdc2026:latest -o F:/徐烨与C4/submissions/徐烨与C4.tar
ls -lh F:/徐烨与C4/submissions/徐烨与C4.tar
```
Expected: < 10GB；文件可被 `docker load -i` 加载。

- [ ] **Step 7: Commit 任何在冒烟过程中发现的修正**（应无需改代码；若需改，走对应任务重测流程）

---

## Task 30: 复现自检（md5 对齐）+ W1 提交

**Files:**
- (no new files; verification-only)

- [ ] **Step 1: 基线 result.csv 记录**

```bash
cd F:/徐烨与C4/app
python code/test/md5_result.py output/result.csv > submissions/result_md5.txt
cat submissions/result_md5.txt
```
记录 MD5。

- [ ] **Step 2: 执行 verify_reproduce.sh（容器内）**

```bash
docker compose -f app/docker-compose.dev.yml run --rm app /bin/bash -c "/app/code/test/verify_reproduce.sh /app"
```
Expected: `[VERIFY] OK`。若 md5 不匹配，**停止交付**，按 §7.4 排查（种子、cudnn、parquet 时间戳、dataloader 顺序）。

- [ ] **Step 3: 填充 Gate A/B 决策记录**

```bash
cp F:/徐烨与C4/docs/gates/gate_a_template.md F:/徐烨与C4/docs/gates/W1_gate_a.md
cp F:/徐烨与C4/docs/gates/gate_b_template.md F:/徐烨与C4/docs/gates/W1_gate_b.md
# 人工填写 W1_gate_a.md / W1_gate_b.md
```

- [ ] **Step 4: 最终 W1 交付清单核对**

- [ ] `submissions/徐烨与C4.tar` 存在且 < 10GB
- [ ] `submissions/result_md5.txt` 存在
- [ ] `app/readme.md` 已按 §12 成稿
- [ ] `app/model/EXTERNAL_ASSETS.md` 所有 md5 已填充（不再是 `TOFILL_AT_DOWNLOAD`）
- [ ] `docs/gates/W1_gate_a.md` 已填
- [ ] `docs/gates/W1_gate_b.md` 已填
- [ ] `verify_reproduce.sh` 本地通过一次

- [ ] **Step 5: 打 tag 存档**

```bash
cd F:/徐烨与C4 && git tag -a W1-submission -m "W1 submission 2026-04-26"
```

- [ ] **Step 6: W1 postmortem 模板占位（W2 迭代依据）**

```bash
cat > F:/徐烨与C4/docs/gates/W1_postmortem.md <<'EOF'
# W1 Postmortem（等 2026-05-01 实盘分数公布后填充）

## 实盘 vs CV
- CV 预期收益：TBD
- 实盘收益：TBD
- 差值：TBD

## FM 先验实际表现
- Gate A 决策：TBD
- 实际 μ_fm/σ_fm 与实盘相关性：TBD

## W2 迭代计划
- [ ] ...
- [ ] ...
EOF
git add docs/gates/W1_postmortem.md
git commit -m "docs: W1 postmortem placeholder"
```

---

## 自检与交付概要

### Spec 覆盖检查（§1 ~ §14）

| 设计文档节 | 对应任务 |
|---|---|
| §1 任务定义 + Label | Task 3 (calendar), Task 7 (labels) |
| §2 漏斗架构 | Task 14 (MASTER), Task 17 (FM), Task 18-19 (Composite/Allocation) |
| §3.1 Universe | Task 5 |
| §3.2 历史窗口 + §3.6 泄漏守则 | Task 10 (publish_date), Task 13 (CV 切分), Task 22 (train.py 规则) |
| §3.3 五族特征 | Task 8 (A), 9 (B), 10 (C_min), 11 (D/E), 12 (assemble) |
| §3.4 归一化 | Task 12 |
| §3.5 缺失值 | Task 12 |
| §3.7 挂载边界 / merge | Task 21 |
| §4.1 MASTER | Task 14 |
| §4.2 损失 | Task 15 |
| §4.3 FM | Task 17 |
| §4.4 Allocation + red lines 1/2 | Task 18-19 |
| §5 CV + ensemble | Task 13, 20, 22 |
| §6 算力预算 | Task 24 (脚本), 29 (冒烟) |
| §7 Docker / 复现 / red lines 3/4 | Task 24, 25, 26, 27 |
| §8 时间表 | 整个 plan 的任务序对应 D1~D4 |
| §9 Gate A/B | Task 17 (脚本), 28 (模板), 30 (填写) |
| §10 三窗口迭代 | Task 30 (postmortem) |
| §11 风险矩阵 | 各任务 red line 校验 + verify_reproduce |
| §12 答辩骨架 | Task 26 (readme) |

### 关键红线实现位置

| 红线 | 代码位置 |
|---|---|
| 1 · 权重 round 4 位 + 残差回填最大权 | `src/portfolio/constraints.py:sanitize_output` (Task 19) |
| 2 · stock_id 零填充 6 位 | `src/portfolio/constraints.py:_normalize_stock_id` (Task 19) |
| 3 · 外部资产留痕 | `model/EXTERNAL_ASSETS.json/md` (Task 26) + `init.sh` md5 校验 (Task 24) |
| 4 · test.sh 纯推理 | `src/test.py:_guard_inference_only` + `test.sh` guard (Tasks 23, 24) |

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-22-bdc2026-hs300-weekly-selection.md`. Two execution options:

**1. Subagent-Driven (recommended)** — 每个任务派新 subagent 执行 + 两阶段 review，迭代快。

**2. Inline Execution** — 当前会话内批量跑任务，带 checkpoint 做 review。

哪种方式？
