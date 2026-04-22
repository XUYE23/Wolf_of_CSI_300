# 2026 大数据挑战赛（BDC2026）CSI300 周度选股 · 设计文档

- **日期**：2026-04-22
- **赛题**：基于沪深 300 成分股历史数据，预测未来一周（T+1 开盘买入 → T+5 开盘卖出）收益最高的股票组合，至多 5 只，权重和 ≤ 1
- **团队**：徐烨 + Claude（协同设计 + 实现）
- **目标定位**：创新博高位（兼顾答辩叙事）+ 稳定超过官方 baseline
- **交付节奏**：三次提交（W1=2026-04-26 / W2≈2026-05-28 / W3≈2026-06-26），情景乙（每窗口可重新提交）

---

## 1. 任务定义

### 1.1 评估机制（赛事方官告）

| 窗口 | 预测期 | 评分口径 |
|---|---|---|
| W1 | 2026-04-27 ~ 2026-05-01 | 由于 5-1 休市，评委按"5-1 开盘价 = 4-30 开盘价"计算（等效 3 交易日持有）|
| W2 | 2026-06-01 ~ 2026-06-05 | 正常 4 交易日持有 |
| W3 | 2026-06-29 ~ 2026-07-03 | 正常 4 交易日持有 |

最终排名使用三窗口收益聚合（具体聚合口径以赛事方公告为准；我们的架构对"平均 / 和 / 几何平均"均鲁棒）。

### 1.2 Label 定义（对齐评分脚本）

```
label_{i,T} = (open_{i, T+5_calendar, holiday-forward-fill}
             − open_{i, T+1_calendar, holiday-forward-fill})
            / open_{i, T+1_calendar, holiday-forward-fill}
```

- **假期向前填充**：若 T+k 日无交易（节假日/周末），使用该日期之前最近一个交易日的 open。这与评委方"5-1 open = 4-30 open"处理一致。
- **同时修掉 baseline 的 "未来 5 日必须连续自然日" bug**：训练分布自动覆盖跨假期场景，与真实评估周同构。
- **训练起点**：2020-01-02（2020-04 起为有效训练样本）。选此起点是为覆盖 2020 疫情 / 2021 抱团 / 2022 下跌 / 2023-24 震荡 / 2025-26 近期共 5 种市场状态。

### 1.3 关键日期（W1 视角）

| 标记 | 日期 |
|---|---|
| T 日（最后可观测收盘） | 2026-04-24（周五）|
| 交付截止 | 2026-04-26（周日）|
| T+1 买入 | 2026-04-27（周一）|
| T+5 卖出（实际 = 4-30）| 2026-05-01 ≡ 2026-04-30 open |

---

## 2. 顶层架构：Coverage → Precision → Allocation 漏斗

```
                [离线数据抓取 + parquet 缓存]
                           │
        ┌──────────────────┼────────────────────┐
        ▼                  ▼                    ▼
     量价日线       历史成分+行业        宏观/市场/北向
  (baostock/akshare)  (akshare csindex)  (akshare+baostock)
        └──────────────────┬────────────────────┘
                           ▼
                  [feature store: parquet]
                           ▼
              ┌────────────┴────────────┐
              ▼                         ▼
    [Stage A · Coverage]       [仅 Day-1 Gate A 通过时]
     MASTER ensemble              Chronos-small FM
     对 ~250 只打分 → Top-30       不进训练，仅推理
              │                         │
              └────────────┬────────────┘
                           ▼
               [Stage B · Precision]
           composite_i = z(master) + γμ·z(μ_fm) − γσ·z(σ_fm)
                           ▼
               [Stage C · Allocation]
         Uncertainty-aware Softmax（S2）
         + 单票上限 0.4 + 可留现金 + 市场 regime gate
                           ▼
                     [result.csv]
```

**漏斗设计的答辩价值**：对"高潜力股票"高精度预测 + 重排，对尾部股票不浪费模型容量；同时保留 top-30 软截断而非硬过滤，避免 stage-1 误排除真实获胜者。

---

## 3. 数据层

### 3.1 股票池（universe）

对每个预测日 `d`，候选 = "d 日最近一次发布的 CSI300 成分股"经以下过滤：

| 过滤条件 | 来源 |
|---|---|
| `tradestatus == 1`（d 日正常交易）| baostock `query_history_k_data_plus`，显式请求 `tradestatus` |
| `isST == 0` | baostock `isST` |
| 最近 5 日平均换手率 > 0 | 自算 |
| T+1 日正常交易 | 同上 |
| 上市满 60 交易日 | 自算 |

**与 baseline 差异**：baseline 用当前 `hs300_stock_list.csv` 快照套所有历史日期，带幸存者偏差；我们用 AKShare `index_stock_cons_weight_csindex` 的历史发布版本对齐。

### 3.2 历史窗口

| 集合 | 起止（T 日口径，取有 label 的样本）| 用途 |
|---|---|---|
| 数据抓取（价格） | 2018-01-01 ~ 2026-04-24 | 60 日 warm-up + label 所需的 T+5 未来价 |
| 有效训练样本（T 日）| 2020-04-01 ~ 2026-02-27 | 主训练。val 月之前，用于多折训练 |
| 滚动 CV val（T 日）| 2025-12 ~ 2026-04-03 | 5-fold（详见 §5.1）|
| 最终重训（T 日）| 2020-04-01 ~ 2026-04-17 | 提交前用 CV 选定超参重训（详见下方说明）|
| 推理目标（无 label）| T = 2026-04-24 | 真实预测目标，用于生成 result.csv |

**最终重训截止为 2026-04-17 的规则说明**：
- T 日上界取 04-17 是**保守选择**：04-17 的 T+5 label 需要 04-24 开盘价（我们最后一个可观测日，正好够）
- 2026-04-20 及之后理论上仍能按 holiday-forward-fill 公式构造标签，但那些样本的实际持有 horizon 被压缩（T+5 撞到 W1 评估窗口的 04-27 ~ 04-30，与未来价格信息同日期），**既有泄漏风险也与训练 horizon 一致性冲突**
- 因此显式规则：**尽管按 holiday-forward-fill 公式后续少数交易日可构造压缩后的标签，但为保持训练 horizon 与比赛目标近似一致、避开与评估窗口的数据重叠，最终重训不纳入 2026-04-20 及之后的尾部样本。**

### 3.3 特征族（总计 ≈ 228 维）

| 族 | 维度 | 说明 | 来源 |
|---|---|---|---|
| A · Qlib Alpha158 | 158 | K 线形态、动量、均线、波动、回归、极值、分位、排名、RSV、极值位置、量价相关、涨跌天数、涨跌贡献、量均/量波、加权量价、量变贡献 | `pyqlib.contrib.data.handler.Alpha158DL` 离线重写 |
| B · 扩展技术指标 | 28 | SMA/EMA/RSI/MACD/OBV/KDJ/BOLL/ATR/波动率/价差（复用 baseline `utils.py` 口径，独立实现）| 自算 |
| C_min · 基本面极简 | 4 | PE、PB、ROE、营收同比（可拔插模块 `fundamentals_minimal`，Day 2 消融无增益则整族关闭）| baostock 季频 + forward fill by publish_date |
| D · 市场/风格因子 | ~20 | 行业嵌入（8 维）、市值分位、换手率分位、beta_60、beta_252、Barra 近似（size / momentum / volatility / liquidity / value 自算 5 个）| akshare 行业 + 自算 |
| E · 宏观/指数状态 | ~10 | HS300/CSI500/SSE50 当日涨跌、过去 20 日指数动量、Shibor-3M、10Y 国债、中美利差、北向资金近 5 日净流入、市场波动近似 | akshare macro + hsgt |

**MASTER 输入切分**：E 族作为 MASTER 的 `market info` 向量用于 gating，A+B+C_min+D 作为 `stock features`。

### 3.4 标签与截面归一化

- 单股 label 按 §1.2 公式计算
- 截面 label（供 ranking loss）：对每个日期 d，对当日候选集的 label 做 **rank 归一化到 [-1, +1]**
- 连续特征每日截面 winsorize 到 [1%, 99%]，然后每日截面 z-score

### 3.5 缺失值与异常值（训练=推理同口径，消掉 baseline bug）

| 情形 | 处理 |
|---|---|
| OHLCV 停牌 | 用前一交易日 close 填 open/high/low/close，volume=0；但该行不作训练样本 |
| 计算特征 inf | `replace(±inf, nan)` |
| 特征 nan | 按该股票最近 5 日该特征中位数填；仍 nan 则丢弃样本（训练）|
| **推理时** 特征 nan | **同训练**（中位数填，**不用 0 填**）|

### 3.6 数据泄漏守则

1. 季频财务用 `publish_date` 而非 `report_date` forward fill
2. CSI300 成分历史按发布日对齐
3. 所有截面统计量只用当日及之前数据
4. train/val 时间切分，严格 val > train 最大日期，不做 shuffle split

### 3.7 特征存储（注意挂载边界）

**挂载边界**（关键约束，来自赛事规范）：
- `data/`、`output/`、`temp/` 是赛事方通过 `docker-compose.yml` 挂载的目录，**镜像内放的东西会被 mount 遮盖**
- `code/`、`model/` 是 docker-internal，镜像内烘进的文件在运行时可见

**职责边界（强制）**：
- `data/` 的角色 = **"赛事方输入增量入口"**，不是我们自备数据的持久目录；镜像内往 `data/` 放任何东西都会被挂载遮盖，因此不要依赖
- `model/baked/raw/` 的角色 = **镜像内事实上的只读基座数据**，是我们训练与推理的真实数据源

因此我们的**所有自备数据和特征缓存**都存在 `model/` 下：

```
model/
├── baked/raw/                           # 我们抓取、烘进镜像
│   ├── ohlcv_2018_2026.parquet
│   ├── tradestatus_isst_2018_2026.parquet
│   ├── financials_quarterly.parquet
│   ├── industry_mapping.parquet
│   ├── hs300_constituents_history.parquet
│   ├── northbound_hsgt.parquet
│   └── macro.parquet
└── cache/features/                      # 预计算，烘进镜像加速 train.sh
    ├── alpha158.parquet
    ├── tech28.parquet
    ├── fundamentals_minimal.parquet
    ├── style.parquet
    ├── market_state.parquet
    └── labels.parquet
```

**运行时 `data/` 的处理**：赛事方可能在 `data/` 挂载 `train.csv` / `test.csv`。`featurework.py` 的策略：
1. 若挂载 `data/` 中存在 `train.csv` 或 `stock_data.csv` → 视为"赛事方补充的新行情"，**与 `model/baked/raw/` 做合并**（以 `日期+股票代码` 为键，赛事方数据优先覆盖）
2. 始终以 `model/baked/raw/` 作为基础数据，`data/` 作为增量输入
3. 若 `data/` 为空或不含行情，完全走 `model/baked/raw/`（W1 场景）

格式：pyarrow + ZSTD + partition by year，合计 < 3 GB。

---

## 4. 模型层

### 4.1 Stage A · MASTER 主干

**结构**（复用 SJTU-DMTai/MASTER）：

| 模块 | 维度/超参 | 作用 |
|---|---|---|
| FeatureEmbed | `d_feat → d_model=256` | 特征线性投影 |
| IntraStockTransformer | `n_heads=4, layers=2` | 单股 60 日时序 attention |
| TemporalAggregation | attention pooling | 压缩时序维 |
| MarketGuidedGating | `σ(W·[h; m])`，m = E 族 | MASTER 创新点：市场状态调制 |
| InterStockAttention | `n_heads=4, layers=1` | 截面内股票相互 attention |
| RankingHead | `d_model → 1` | 排序分 |

参数量 ≈ 5-8M，单日截面（≤300 × 60）在 4060 上 FP32 < 3GB。

**两变体（每变体 2 种子）**：

| 变体 | 输入 | 初始化 | 学习率 |
|---|---|---|---|
| MASTER-warm | **严格 158 Qlib + 63 market info**（与 SJTU ckpt 同构）| 加载 `sjtu_master_csi300.ckpt`，fine-tune 全层 | backbone 3e-5 / head+gating 1e-4 |
| MASTER-scratch | **全量 ~228 维**（A+B+C_min+D + E 作 market info）| He-init | 统一 1e-3 cosine |

**为什么 warm 输入严格卡 158+63**：SJTU ckpt 是这个口径训的；混输入必须重训输入嵌入，等于半 warm-start，不如做 clean A/B：warm 吃预训练红利但特征少；scratch 从零但特征丰富。CV 决定谁留/谁混。

### 4.2 损失（两变体共用）

```
L = L_listwise + α · L_pairwise_top + β · L_IC
```

- `L_listwise`：MASTER 原 ListMLE（按 label 排序的似然）
- `L_pairwise_top`：真实前 5 vs 其他的 pairwise margin loss
- `L_IC`：-1 × 批次内 Pearson(pred, label)
- 默认 `α=0.5, β=0.3`（Day 2 消融细调）

### 4.3 Stage B · FM Secondary Reranker / Uncertainty Overlay

**核心设计原则**：FM 仅在推理阶段参与，作为 **verifiable prior**，而非 end-to-end predictor 的一部分。

- **训练**：MASTER 完全不依赖 FM。Day-1 Gate A 失败 → fallback 零成本。
- **推理**：对 Stage A 输出的 top-30 候选，每只股票：
  - 输入：过去 60 日对数收益序列
  - 模型：Chronos-T5-small（47M，首发 2024-02-21，Apache-2.0，md5 报备）
  - 采样 100 条 horizon=4 的预测分布
  - 提取：`μ_fm`（均值累计收益）、`σ_fm`（标准差）、`p_pos`（P(R>0)）、`sharpe_fm = μ/σ`
- **推理时间**：30 只 × 60 上下文 × 4 步 × 4060 FP16 ≈ 30 秒

**Moirai-small 备选**：若 Chronos smoke test 贴近临界值，Moirai 作为多变量升级（可同时输入股价 + 指数 + 换手率）。

### 4.4 Stage C · Uncertainty-aware Allocation

**综合得分**：

```
composite_i = zscore(master_score_i)
            + γ_μ · zscore(μ_fm_i)        # Gate A 通过时
            - γ_σ · zscore(σ_fm_i)
```

默认 `γ_μ = 0.3, γ_σ = 0.2`（CV grid search 调优）；Gate A 失败时 `γ_μ = γ_σ = 0`。

**配权策略**（v1 实现 S1 + S2，默认主跑 S2）：

| 策略 | 公式 | 备注 |
|---|---|---|
| S1 · Top-K 等权 | 前 5 各 0.2 | 保底 |
| **S2 · Composite-softmax（默认）** | 前 5，`w_i = softmax(T·composite_i)`，T=3 | 向高分倾斜 + 分散 |
| S3 · Mean-Variance-Lite（可选） | `max Σw·c − λw'Σw`，Σ 用 60 日日收益协方差 | Day 3 有时间再加 |

**安全约束**（全策略共用）：
- 单票上限 0.4
- 允许 `sum(w) < 1`（低置信度日留现金）
- 允许选股数 < 5

**输出格式硬约束**（`portfolio/constraints.py` 里实现，`test.py` 结尾前必跑）：

1. **权重精度与数值容差**（红线 1）：
   - 先算浮点权重 → 统一 `round(w, 4)` 到 4 位小数
   - 计算四舍五入后的残差 `δ = target_sum − Σ rounded_w`（`target_sum` 为 `sum(w)` 原值或 gate 决定的上限）
   - 把残差 `δ` 加到**当前权重最大的那只**股票上（不是加到"最后一只"，因为按 stock_id 排序时最后一只可能恰好权重最小，放大相对误差）
   - 最终校验：`abs(Σ rounded_w − target_sum) < 1e-9` 且所有 `w ≥ 0`
   - 目的：避免 `0.3333 × 3 = 0.9999` 或 `0.1667 × 6 = 1.0002` 被线上严格校验拒绝

2. **stock_id 格式**（红线 2）：
   - 统一**零填充 6 位字符串**（`f"{int_code:06d}"`）
   - 绝不允许 `6000`、`1`、`000001.SZ`、`600036.SH` 等变体混入
   - 写 CSV 时显式 `dtype=str`，pandas 默认会把 `000408` 读成 int 导致丢零 —— 必须 `dtype={'stock_id': str}`

3. **CSV 输出**（red line 辅助）：
   - UTF-8 无 BOM；LF 换行；小数点后 4 位固定（`f"{w:.4f}"`）
   - 表头严格 `stock_id,weight`
   - 按 `stock_id` 升序排列（复现确定性）

**Market Regime Gate**（尾部风险开关）：
- 若 HS300 过去 10 日波动率 > 历史 80% 分位 **且** 过去 5 日指数累计跌幅 > 3%，强制 `sum(w) ≤ 0.7`
- W1 推理时对 2026-04-24 的实际指数状态评估是否触发

---

## 5. 集成与 CV 策略

### 5.1 滚动时间 CV（5 fold）

| Fold | train | val |
|---|---|---|
| 1 | 2020-04 ~ 2025-11 | 2025-12 |
| 2 | 2020-04 ~ 2025-12 | 2026-01 |
| 3 | 2020-04 ~ 2026-01 | 2026-02 |
| 4 | 2020-04 ~ 2026-02 | 2026-03 |
| 5 | 2020-04 ~ 2026-03 | 2026-04（至 04-03）|

每个 val 月内模拟 4 个"T 日"（每周一次）→ 共 **20 个 mock portfolio**。

### 5.2 最终集成决策（rank-avg，不做 stacking）

| CV 结果 | 最终提交 |
|---|---|
| warm 显著更好 | MASTER-warm 2 seeds avg |
| scratch 显著更好 | MASTER-scratch 2 seeds avg |
| 不相上下 | rank-avg 4 模型（2 warm + 2 scratch）|

配权策略 S1/S2 按 CV 决定，默认 S2。

**不做 stacking 的理由**：20 个 fold-point 对 meta-learner 严重不足；rank-avg 更稳、更可答辩。

---

## 6. 算力预算

### 6.1 `train.sh`（4060 8GB，≤ 8h 硬约束）

| Stage | 时间 |
|---|---|
| featurework | ~30 min |
| MASTER-warm × 2 seeds × 30 ep | ~2 h |
| MASTER-scratch × 2 seeds × 40 ep | ~2.5 h |
| 5-fold CV | ~30 min |
| finalize + 最终重训 | ~1 h |
| buffer | ~1.5 h |
| **合计** | **≈ 7.5 h** ✓ |

### 6.2 `test.sh`（≤ 5 分钟硬约束）

| 步骤 | 时间 |
|---|---|
| incremental featurework | ~10 s |
| MASTER ensemble 推理 | ~30 s |
| Chronos FM × 30 | ~30 s |
| Allocation | < 5 s |
| **合计** | **< 2 min** ✓ |

### 6.3 种子策略

**全程 2 种子**（开发与交付同口径）。A100 只用来加速开发迭代，不用于额外种子扩充。

---

## 7. 交付 · Docker · 复现

### 7.1 目录结构（严格贴规范）

**挂载标记**：🔒 = docker-internal（烘进镜像）；🔗 = 运行时挂载（由赛事方 compose 提供）

> ⚠️ **镜像内任何放在 `data/` 路径下的文件运行时都不可见**（会被挂载遮盖）。我们所有的自备数据、特征缓存、模型权重都必须在 🔒 路径下。

```
app/
├── code/src/                            # 🔒
│   ├── featurework.py                   # 必选：特征工程入口
│   ├── train.py                         # 必选：训练入口
│   ├── test.py                          # 必选：推理入口
│   ├── config/{default.yaml, seeds.yaml}
│   ├── data/{sources.py, universe.py, features.py}
│   ├── models/{master.py, fm_prior.py, ensemble.py}
│   ├── portfolio/{optimizer.py, constraints.py}
│   ├── training/{loss.py, cv.py, trainer.py}
│   └── utils/{reproducibility.py, logging.py}
├── data/                                # 🔗 赛事方挂载（镜像内放的东西会被遮盖）
│   ├── train.csv                        # 赛事方可能提供（或为空）
│   └── test.csv                         # 赛事方可能提供（或为空）
├── model/                               # 🔒 docker-internal
│   ├── baked/raw/*.parquet              # 我们自备的原始数据（烘进镜像）
│   ├── cache/features/*.parquet         # 我们预计算的特征（烘进镜像，加速训练）
│   ├── master_pretrained/sjtu_ckpt.pth  # SJTU 公开 ckpt（md5 报备）
│   ├── master_warm/{seed_0, seed_1}/    # 训练产出
│   ├── master_scratch/{seed_0, seed_1}/ # 训练产出
│   ├── fm_prior/chronos_t5_small/       # Chronos 权重（md5 报备）
│   └── ensemble_meta.json               # CV 后固化的集成配置
├── output/                              # 🔗 赛事方挂载
│   └── result.csv
├── temp/                                # 🔗 赛事方挂载（中间结果）
├── init.sh                              # 🔒
├── train.sh                             # 🔒
├── test.sh                              # 🔒
├── Dockerfile                           # 🔒
└── readme.md                            # 🔒
```

### 7.2 Docker 分层（加速三次提交迭代）

```
Layer 1: apt 依赖                                   ~50 MB
Layer 2: pip wheels（离线）                          ~1.5 GB
Layer 3: model/fm_prior/                            ~200 MB
Layer 4: model/master_pretrained/                   ~50 MB
Layer 5: model/baked/raw/ + model/cache/features/   ~1.7 GB
Layer 6: code/                                      ~2 MB
Base PyTorch image                                  ~3.0 GB
———————————————————————————————————————————————————————
合计                                                ≈ 6.5-6.7 GB（10 GB 上限留 3 GB 余量）
```

**W1 策略**：`model/cache/features/` 进镜像（用训练加速 + 复现稳定性换 1.2GB 空间）。后续若逼近体积上限再移出。

**注意**：所有"数据"层都放在 `model/` 下（不是 `data/`），因为 `data/` 是运行时挂载点，镜像里的同路径内容会被遮盖。

### 7.3 复现与训练/推理缓存边界

- **训练依赖 full feature cache**（放镜像内）
- **推理依赖 incremental featurework**（对 T 日现算）+ optional full cache
- 理由：赛事方会替换 `data/` 下测试数据 → `test.sh` 必须能现算新日特征；full cache 仅作训练加速 + 官方验证复现加速

### 7.4 复现性硬约束

| 环节 | 措施 |
|---|---|
| 种子 | Python/numpy/torch/cuda 全设 `seed=42+variant_id+seed_id` |
| cuDNN | `deterministic=True, benchmark=False` |
| 确定性算子 | `torch.use_deterministic_algorithms(True)` |
| DataLoader | `num_workers=2`，显式 `worker_init_fn` |
| 特征计算 | 全向量化，零随机 |
| FM 采样 | `num_samples=100` 固定，采样前 `torch.manual_seed` |
| 输出 | parquet 无时间戳；CSV 按 stock_id asc 排序 |
| 构建 | `--platform linux/amd64`，pin 所有版本 |

**复现验证**：`test/verify_reproduce.sh` —— 清空 model/ 和 output/，完整 train+test，与原 result.csv md5 对比。Day-4 必须过。

### 7.4.1 外部模型/数据合规留痕（红线 3）

在 `readme.md` 和 `model/EXTERNAL_ASSETS.md` 都记录每一个外部资产的以下字段，便于报备邮件与答辩合规审查：

| 字段 | 示例 |
|---|---|
| 名称 | `chronos-t5-small` |
| 类别 | 预训练模型 / 开源数据集 |
| 来源仓库 | `https://huggingface.co/amazon/chronos-t5-small` |
| 首次开源日期（早于 2026-04-01） | 2024-02-21 |
| 下载日期 | 2026-04-23 |
| 文件名 | `pytorch_model.bin` |
| md5 | `xxxxxxxx...` |
| 许可证 | Apache-2.0 |
| 是否允许再分发 | 是 |
| 使用位置（代码引用点） | `code/src/models/fm_prior.py:L14` |

**必须留痕的资产清单（v1）**：
- MASTER SJTU 公开 ckpt（`sjtu_master_csi300.ckpt`）
- Chronos-T5-small（或启用时的 Moirai-small）
- 任何 Qlib 官方提供的特征定义（若作为"数据"类报备）

**7-18 前把本表内容以邮件形式报备 `data@tsinghua.edu.cn`**。

### 7.5 `init.sh` / `train.sh` / `test.sh` 职责

- **init.sh（< 5 min）**：校验 `model/baked/raw/` parquet schema、FM/MASTER 预训练 md5、建立运行时空目录，零网络
- **train.sh（≤ 8 h）**：featurework（读 `model/baked/raw/` + 可选合并 `data/` mount → 写 `model/cache/features/`）→ warm × 2 → scratch × 2 → CV → finalize（写 `model/ensemble_meta.json`）
- **test.sh（< 2 min，红线 4：只推理，不训练）**：
  - **硬规则**：`test.sh` **只做推理，绝不触发模型重训、不调用 `train.py`、不修改 `model/*.pth`**
  - 流程：incremental featurework(T)（以 `model/cache/features/` 为基、对 T 日补算）→ MASTER ensemble 推理 → FM overlay（若启用）→ composite → allocation → 写 `output/result.csv`
  - 首行打印 `[TEST.SH] inference-only mode. No training will be triggered.` 作为明确标记
  - CI 守卫：`test.py` 入口 `assert not os.environ.get("ENABLE_TRAIN_IN_TEST")`，并在 `trainer.py` 入口做相反 assert（被 test.py 调用链不应出现）

---

## 8. 时间表（4 天）

| 日 · 半日 | 动作 | 产出 | 门禁 |
|---|---|---|---|
| D1 · 4/22 晚 | 仓库骨架 + 依赖 + .gitignore | 目录结构 + `pyproject.toml` | |
| D1 · 4/23 上 | `data/sources.py` + `universe.py` + raw parquet 落盘 | `model/baked/raw/*.parquet` | |
| D1 · 4/23 下 | `features.py` 实现 A/B/D/E + C_min 并行 | `model/cache/features/*.parquet` | |
| D1 · 4/23 晚 | **FM smoke test** | smoke_test.log | **⚑ Gate A**（详见 §9）|
| D2 · 4/24 上 | MASTER-warm 单 seed 首训（A100）| `warm/seed_0/best.pth` | |
| D2 · 4/24 下 | MASTER-scratch 单 seed 首训（A100）+ 对比 | `scratch/seed_0/best.pth` | |
| D2 · 4/24 晚 | 两变体 × 两 seeds 完整训练 + IC 曲线 | 4 ckpts | |
| D3 · 4/25 上 | 5-fold CV + S1/S2 对比 + C_min 消融 | `cv_results.json` | |
| D3 · 4/25 下 | 选 ensemble + allocation；市场 gate 参数定 | `ensemble_meta.json` | **⚑ Gate B**（详见 §9）|
| D3 · 4/25 晚 | 4060 本地 `train.sh` 全流程实测 ≤ 8h | 时序 log | |
| D4 · 4/26 上 | 对 T=2026-04-24 真实数据出预测 + 复现 md5 自检 | `result.csv` | |
| D4 · 4/26 下 | Docker 镜像构建；`docker-compose up` 模拟；readme 成稿 | `bdc2026.tar` | |
| D4 · 4/26 晚 | 最终交付 + `W1_postmortem.md` 模板 | 提交 | |

---

## 9. 决策门（Gate A / Gate B）

### 9.1 Gate A · FM Smoke Test（D1 4/23 晚）

**取 2026-03 的 4 个模拟 T 日，对每个 T 日**：
1. 用一个粗训的 MASTER-warm 单 seed 选 top-30
2. 对 30 × 4 = 120 个 (股票, T 日) 对，计算 Chronos 的 `sharpe_fm`、`μ_fm`、`p_pos`
3. 与真实 4 日收益（假期前向填充口径）计算 rank-IC

**决策规则**（两级阈值 + 稳定性）：

| 条件 | 结论 |
|---|---|
| 强通过 | 平均 rank-IC(`sharpe_fm`) > 0.03 |
| 弱通过 | 平均 rank-IC ∈ (0.01, 0.03] **且** 4 个 T 日中 **至少 3 个** rank-IC 为正 |
| 失败 | 平均 rank-IC ≤ 0.01 **或** 符号在 4 个 T 日中不稳定 |

**多指标补强**：
- 主判据：`sharpe_fm`
- 若主判据临界（在弱通过边缘），检查 `μ_fm` 和 `p_pos` 是否显著为正（> 0.02 IC）。任一稳定为正 → 保留 FM 进入 Day 2 小规模验证
- 若最终无法通过 → **切路线 A**：关闭 FM 分支，Day 2/3 剩余时间投入强化 MASTER-scratch 的特征工程与消融

### 9.2 Gate B · CV 交付性（D3 4/25 下午）

**放弃硬数字单指标**（避免同口径混淆 + 单指标方差过大）。采用**分层决策规则**：

| 层级 | 条件 | 结论 |
|---|---|---|
| 优 | CV 平均收益率 **明显高于** baseline 样例分（0.0252），**且** Sharpe / 胜率同步更好 | 保留当前 ensemble + allocation，直接交付 |
| 可交付 | CV 平均收益率 ≥ baseline 样例分 × 1.1（≈ 0.028），**或** 收益相近但 Sharpe 更优 | 进入最终交付 |
| 需保守回退 | CV 收益率 < baseline 样例分，**或** 对 allocation / seeds 极不稳定 | 回退更简单组合（warm-only / S1 等权）|

**核心原则**：鲁棒 > 峰值。三窗口评估下，保 1.1x baseline 且 Sharpe 更稳 > 冒险搏 2x baseline 但高方差。

---

## 10. 三窗口迭代策略

| 窗口 | 预测期 | 提交截止 | 策略要点 |
|---|---|---|---|
| W1 | 4-27 ~ 5-01 | 4-26 | 本文档对应的 v1 完整交付（2020-04 ~ 2026-04-24 训练）|
| W2 | 6-01 ~ 6-05 | ~5-28 | 训练数据延至 5-28；对比 W1 实盘 vs CV：FM 有效则稳固，FM 无效则试 Moirai 或整族关闭；W1 异常低 → 激进改特征 / 换 allocation |
| W3 | 6-29 ~ 7-03 | ~6-26 | 沉淀答辩用 paper-like 数据；W2 学到的模块化改进固化 |

**关键做法**：W1 提交时保留 `ensemble_meta.json` 和 CV 结果，每次窗口后写 `postmortem.md` 对比实盘 vs CV，作为下次迭代依据。

---

## 11. 风险矩阵

| 风险 | 概率 | 影响 | 缓解 |
|---|---|---|---|
| baostock/akshare 接口限流或失效 | 中 | 数据缺口 | 三源冗余（baostock + akshare + tushare 只读），抓完立即 parquet 落盘 |
| warm-start ckpt 输入维度不匹配 | 中 | warm 路径失效 | 严格卡 warm 输入 = 158 Qlib + 63 market |
| 4060 训练超 8h | 中 | 违反硬规范 | A100 预跑测时间；`max_epochs` 自适应降档 |
| FM smoke test 失败 | 中 | 失创新点 | Gate A 已定义；fallback 强化 MASTER-scratch |
| cuDNN 非确定导致复现不一致 | 低 | 取消资格 | deterministic + 固定种子 + md5 自检 |
| 基本面 publish_date 对齐错误 | 中 | CV 虚高、实盘崩 | publish_date forward fill；单元测试覆盖 |
| W1 适逢极端行情 | 中 | 单窗口异常 | Market regime gate + 留现金；W2/W3 有纠偏机会 |
| 赛事方修改评分规则 | 低 | 架构不适 | 配权策略模块化，切换成本低 |
| Docker 镜像 > 10GB | 低 | 提交失败 | 预算 6.7GB，余量充足；可 ZSTD 高压 |
| 权重和/格式违规 | 低 | 0 分 | 见 §4.4 输出格式硬约束（红线 1+2）：round 4 位 + 残差回填最大权重 + stock_id 零填充 6 位；`constraints.py` 校验；`test.py` 结尾前必跑 |
| test.sh 误触发训练或超时 | 低 | 违规 | 见 §7.5 红线 4：`test.sh` 纯推理，代码入口 assert 守卫 |
| 外部模型/数据未在 2026-04-01 前开源或未报备 md5 | 低 | 资格风险 | 见 §7.4.1：`model/EXTERNAL_ASSETS.md` 维护表，7-18 前邮件报备 |

---

## 12. 答辩叙事（6 点骨架，readme.md 与 PPT 共用）

1. **问题重新定义**：单周评估高方差 → 三窗口平均 → 我们显式为"鲁棒胜峰值"设计
2. **先修正任务口径，再优化模型**（⭐ 金句）
   - 历史成分股修正幸存者偏差
   - `tradestatus` / `isST` 修正不可交易样本
   - 交易日 + 假期前向填充修正自然日错位（完全对齐评委口径）
   - `publish_date` 修正财报数据泄漏
3. **主干模型**：MASTER（AAAI'24，为 CSI300 定制）作为 Coverage ranker 选 top-30
4. **先验重排**：**Chronos 作为 verifiable prior，不是 end-to-end predictor**（⭐ 设计智慧）
   - 仅推理阶段介入，训练链路完全干净
   - Gate A 可验证先验价值，失败则无痛 fallback
   - 定位为 secondary reranker / uncertainty overlay
5. **组合层**：不等权 Composite-softmax + 单票上限 + 可留现金 + 市场 regime gate；显式风险控制
6. **工程可信度**：离线复现、固定种子、md5 自检、自适应 fallback、三窗口 postmortem 迭代

---

## 13. 开放问题（留待 W2/W3 迭代或赛事方澄清）

1. 三窗口最终排名的聚合口径（平均 / 和 / 几何平均 / 中位数）—— 我们的架构对各口径鲁棒，但了解后可微调 allocation 的 γ_μ/γ_σ
2. 是否允许在 W1 和 W2 之间观察到的实盘分数反馈进 CV loss？（伦理/规则层面需赛事方澄清）
3. C_min 若 Day 2 消融显示无增益，W2 是否换成另一简约特征族（例如 analyst 一致预期修正？）
4. 是否在 W2 尝试 Moirai-small 作为 FM 升级（多变量版，可输入股价 + 指数 + 换手率）

---

## 14. 下一步

1. 用户 review 本设计文档
2. 进入 `writing-plans` 技能，产出可执行的分步实现计划
3. 按 §8 时间表开始 Day 1 实施
