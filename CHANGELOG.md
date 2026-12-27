# Changelog

本项目版本演进记录遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 与语义化版本规范。

---

## [5.0.0] - 2026-12-27

> **深度优化、低内存重构与扣费净收益里程碑**：股票池扩展至 50 只跨 10 行业核心龙头股，支持 `1d / 60m / 30m / 15m` 多周期，升级 63 维严格因果零泄露特征与 6+1 异构模型，完成零拷贝低内存改造及真实 A 股双边 `20 bps` 成本 + 严格 `T+1` 净收益回测。

### Added
- **多周期数据引擎 (`src/quant_lab/data/`)**：
  - 支持 `1d`（50 股近 5 年 + 沪深 300 指数 `1,243` 条）、`60m`（50 股近 3 年）、`30m`（50 股近 2 年）、`15m`（30 股近 1.5 年）真实前复权 K 线，按 `data/raw/{tf}/` 分周期管理；精确推演 A 股小时线槽位（`10:30 / 11:30 / 14:00 / 15:00`）。
- **63 维严格因果特征与零泄露审计 (`src/quant_lab/features/`)**：
  - 新增 `shift(1)` 同时间成交量比 `tod_vol_ratio`、日内微观结构指标、严格滞后 `shift(1)` 的跨日上下文（换手/PE/PB/MA20/RSI/RVOL），以及同时间戳横截面排名与行业/大盘超额 Alpha。
  - 新增 `tests/test_leakage_audit.py`，截断未来 K 线比对历史特征值实现 `max_abs_diff == 0.0`。
- **6+1 异构模型阵列 (`src/quant_lab/models/`)**：
  - 在 `PatchTST v2`、`BiGRU-TCN-Attn`、`LightGBM (L1)` 基础上新增 `iTransformer`、`XGBoost (CUDA hist)`、`CatBoost (MAE)`，并升级为带 SLSQP 权重优化、逐期收缩与 Logistic 方向校准的 `Stacking` 融合。
- **真实 A 股扣费净收益回测评估器 (`src/quant_lab/training/backtest.py`)**：
  - 保守双边 `20 bps` 成本（买 `7.5 bps` = 佣金 `2.5` + 滑点 `5.0`；卖 `12.5 bps` = 印花税 `5.0` + 佣金 `2.5` + 滑点 `5.0`）与严格 `T+1`。
  - 采用低换手周期逆波动率调仓（默认 `top_k=8, rebal_every=5, inv_vol_weight=True, use_regime_filter=False`），并在 `OverviewPage` 新增净值/毛值/基准曲线与 KPI 卡片。
  - 新增单元测试 `tests/test_backtest.py`。
- **研究报告与基准数据**：
  - 新增 `docs/research_report.md`、`docs/alpha_optimization.json`、`scripts/optimize_alpha.py`、`scripts/research_benchmark.py`。

### Changed
- **低内存零拷贝重构 (`src/quant_lab/features/dataset.py`, `training/trainer.py`)**：
  - 针对 `15 GiB RAM / 0B swap` 硬件环境，引入 `RobustFeatureScaler.fit_2d`、`LazyWindowDataset`（仅存 2D `float32` + `int32` 索引）、`iter_x_batches(batch_size=512)` 与 2D 直算 `6×C=378` 表格特征；树模型限线程 `n_jobs=8`，逐模型落盘后立即释放内存与显存。
  - 解决旧全量 3D 张量在 `30m/15m` 下触发内核 OOM（`9.9 ~ 11.7 GB`）的问题，峰值 `VmRSS` 降至 `3.43 GB`（`1d`）/ `3.76 GB`（`60m`），系统可用内存始终 ≥ `7.60 GiB`。
- **消融实验驱动的策略与特征收敛**：
  - 多周期对比显示 `30m` 已退化至负 MAPE Skill（`-0.02% / -0.15%`）与近零/负 IC，确立 **「`1d` 主波段策略 + `60m` 择时参考」** 双周期架构（注：早期 `15m` 基准任务因旧版 OOM 未落盘）。
  - 剔除仅覆盖 2 年并前 3 年补零的 `30m→1d` 跨频聚合特征，消除协变量偏移（`IC 0.0503 → 0.0723`、`Top-20% DA 53.94% → 57.41%`）；保留 `compute_intraday_to_daily_factors` 为独立已测试工具函数。
  - 实证滞后 `MA20/MA60` 大盘过滤在 A 股 V 型反转中大幅拖累收益（`H=5` `+17.22% → +1.74%`），默认关闭 `use_regime_filter`。
- **前端、文档与工程工具**：
  - 前后端支持多周期切换、6+1 模型筛选、MAPE Skill、Top-30% 高置信星标与 `net_backtest` 曲线；更新 `Makefile`（`TF` / `MODELS` 变量）、`README.md`、`ASSUMPTIONS.md`、`docs/system_design.md`、`docs/user_guide.md`、`docs/agent_report.md`。
  - 修复 `scripts/optimize_alpha.py` 11 处 `E702` 与 `tests/test_backtest.py` 1 处 `I001`；`make ci` 全绿（`ruff` 0 errors、`pytest` **33 passed / 85% 覆盖率**、前端 `npm run build` 0 errors）。

### Benchmarks
- **`1d` 50 股样本外测试（`L=40, H=5, Test ≥ 2026-04-27`，Naive MAPE `2.6484%`，基准 `-4.20%`，扣 `20 bps` + `T+1`）**：
  - 全部 **7/7** 个模型扣费后实现净盈利并跑赢基准；多股成对相关系数 `0.1135 ~ 0.2772`。
  - **`ensemble_1d` (Stacking)**：MAPE `2.6360%`（Skill `+0.466%`）、DA `52.61%`（Top-30% `53.35%`）、IC `0.0715`、RankIC `0.0859`、PICP `79.91%`、净收益 **`+11.40%`**（毛收益 `+16.38%`、超额 **`+15.60%`**、夏普 **`1.023`**、MDD `-11.50%`、总成本 `4.38%`）。
- **`60m` 50 股样本外测试（`L=48, H=1, Test ≥ 2026-07-28 11:30`，Naive MAPE `0.6194%`）**：
  - **`ensemble_60m` (Stacking)**：MAPE `0.6180%`（Skill `+0.231%`）、DA `51.68%`、IC **`0.0791`**、RankIC `0.0763`、PICP **`80.05%`**、多股相关 `0.2255`。
- **已知权衡**：`1d` Stacking 的 `Top-30% DA`（`53.35%`）略低于 `lightgbm_1d`（`56.05%`）；`60m` 深度模型在低信噪比小时线早停处 DA 停在 `50.91%`；3 折 Walk-Forward 中 Fold 2 存在 `-7.70%` 阶段性回撤；`/api/health` 接口内 `version` 字段目前仍为 `4.0.0`。

---

## [4.0.0] - 2026-12-26

> **彻底重构里程碑**：清理历史废弃目录、旧 BERT/Gradio、硬偏置补丁与 11 个过度耦合旧模型，重构为模块化 `src/quant_lab` + `backend` + `frontend`（Material Design 3）体系，从根源解决“多股预测雷同、代码抓取失败、训练误差大”三大问题。

### Added
- **三源容错 A 股日线引擎 (`src/quant_lab/data/`)**：沪/深/北交所代码规范化（`symbol_utils.py`）、`BaoStock → 腾讯前复权分段 API → Akshare` 自动容错与复权重叠校验（≤ `1%`）、5,570 只全市场目录搜索，内置 30 只沪深 300 核心龙头股 + 沪深 300 基准指数。
- **43 维个股相对 Alpha 特征工程 (`src/quant_lab/features/`)**：禁用绝对价格直入并移除纯共享大盘/日历列，按全局交易日严格切分（`gap = horizon`），仅在训练集拟合 `RobustScaler`。
- **精选异构模型阵列**：`PatchTSTForecaster`（RevIN 双分支 + Softplus 防交叉分位数头）、`BiGRUAttentionForecaster`、`LightGBMForecaster` 与 SLSQP 验证集自适应融合；新增多股差异度指标 `mean_pairwise_corr`。
- **FastAPI SSE 后端与 Material Design 3 前端 (`backend/`, `frontend/`)**：`React 18 + Vite + TypeScript + @material/web + ECharts` 四大视图（总览 / 数据 / 训练 / 预测），支持亮/暗主题与 SSE 实时推送。
- **工程脚本与测试**：新增 `scripts/cli.py`、`scripts/start.sh`，30 项 `pytest` 测试（覆盖率 `84%`）。

### Changed
- 深度模型复合损失统一放大至百分比收益尺度（`×100`），解决 Huber 与 BCE 量级失衡及过早早停问题。
- 实测（30 股 5 年日线）：全 4 模型 MAPE `2.58% ~ 2.60%`（Naive `2.59%`），PatchTST IC `0.069`、DA `51.88%`，LightGBM 多股成对相关系数从 `0.984` 降至 `0.097`。

### Removed
- 彻底清理旧版 `bert_data/`、`fig_lstm/`、`fig_transformer/`、`png/`、`output/`、`install_files/`、`stock_handle/`、`stock_data/`、`pkl_handle/`、`stock_daily/`、`logs/`、`启动前端.bat`、`分钟预测修改点.txt`、`test_codes.txt`、`_verify.py`、`conftest.py`、旧 Gradio 工作台、`bias_*.json` 补丁及 `src/stock_prediction/` 下旧模型与旧测试（全部保留在 Git 历史中）。

---

## [3.0.1] - 2026-08-21（GitHub: `0582535`）

> **Bugfix**：修复滚动预测 OHLC 列错位与偏置校正自我衰减。

### Fixed
- **滚动预测 OHLC 列错位** (`src/stock_prediction/predict.py`, `train.py`)：改为基于 `name_list / use_list` 动态推导输出列顺序，修复原硬编码 `[Open, High, Low, Close]` 与实际 `[Open, Close, High, Low]` 不一致导致的错位问题。
- **偏置校正自我衰减** (`predict.py`, `train.py`)：改为先基于未校正预测计算并保存偏差（`smoothing=0.5`），再应用偏置校正，避免校正量稳态减半。

### Maintenance（同期提交）
- `dcea9bd`（2026-08-09）：移除已跟踪的 `__pycache__` 字节码，改为 `.gitignore` 忽略。

---

## [3.0.0] - 2026-07-17（GitHub: `57033c7`, `2026-08-09` 入库）

> **历史里程碑**：实现“1 步 → 5 步直接多步预测”、“全局归一化 → per-symbol 反归一化”、“命令行脚本 → Gradio 四步工作台”。

### Added
- **LSTM 直接多步预测架构** (`models/lstm_basic.py`)：新增 `linear_multi` 输出头（64→40）与 `linear_single` 并行切换，设置 `MAX_PREDICT_STEPS=10`。
- **训练后自动偏置修正** (`train.py`, `scripts/gen_all_biases.py`)：遍历 16 只股票生成 `output/bias_{symbol}_{model}.json`（注：已在 `v4.0.0` 移除）。
- **Gradio 全流程工作台** (`scripts/gradio_app.py`)：重写为四步工作流（获取数据 → 预处理 → 训练/加载 → 图表验证），实时解析 `[EPOCH]` 进度。
- **per-symbol 归一化参数生成** (`scripts/fix_norm_per_symbol.py`) 与 `config/stock_list.txt`（16 只 A 股）。

### Changed & Fixed
- 超参修复：`LEARNING_RATE` `1e-5 → 0.001`、`WEIGHT_DECAY` `0.05 → 0.0001`、`WARMUP_STEPS` `60000 → 1000`、`safe_save` `False → True`。
- 修复 `CustomSchedule` 未传入 Trainer、`Stock_Data mode=2` 清空统计量、`common.py` DataFrame 布尔歧义、反归一化越界、滚动特征零填充、多步维度解析与预测日期错位等 13 项缺陷。
- 使用 Tencent API 拉取 16 只股票 5 分钟 K 线（各 800 条，`2025-03-24 ~ 2026-07-17`）并在 RTX 4060 Laptop 上训练 500 epoch LSTM。

---

## [2.1.0] - 2026-07-11（GitHub: `54488af`）

### Added & Changed & Fixed
- 新增 `scripts/auto_fetch.py`、`scripts/gradio_app.py`、`_verify.py` 及偏置/raw 输出诊断日志。
- 全局临时禁用偏差修正（规避历史 `-712` 错误偏移），`PREDICT_STEPS` 从 `-1` 改为 `-5`；确认 `log_return` 目标模式与 per-symbol 归一化方案，单步 RMSE 从 ~616 改善至合理范围。

---

## [2.0.1] - 2026-07-09（相关提交：`9ac1031`, `2026-06-30`）

### Fixed & Added
- Gradio Windows 兼容：`WindowsSelectorEventLoopPolicy` 与 `server_name="127.0.0.1"` / `inbrowser=False`。
- `9ac1031` 新增 `scripts/accumulate_csv.py`、`scripts/setup_autorun.py` 并更新训练脚本与 `603777.csv`。

---

## [2.0.0] - 2025-12-28（参考 GitHub `HEAD:CHANGELOG.md` & 提交 `907ebaa`, `2026-06-28`）

### Added & Fixed
- 迁移核心代码至 `src/stock_prediction/`，统一包结构并引入 `config.py`、`scripts/`、测试用例与 `Makefile`。
- `907ebaa`（2026-06-28）：重构导入并提升类型安全性；修复旧版导入路径与 `is_number()` 正则问题。

---

## [1.0.0] - 2025-06-28（GitHub 首次入库提交：`3c8b2b9`, `2026-06-27`）

### Added
- 初始版本：多源数据 + 多模型分钟级预测框架（LSTM / Transformer / HYBRID / PTFT_VSSM 等）。
- 腾讯 API 5 分钟 K 线抓取、CSV→PKL 预处理管线、`config/config.yaml` 统一配置、30 维技术指标计算（MACD/KDJ/RSI/BOLL/CCI/ATR 等）与 matplotlib 预测对比图。
