# 本次自动执行报告 | Automation Execution Report (v5.0)

## 需求摘要 | Requirement Summary
- **背景与目标**：重构并深度优化 A 股量化研究课题项目（QuantLab v5.0），在零前视泄露、真实 A 股双边交易成本（`20 bps`）及严格 `T+1` 限制下，尽可能降低 MAPE（相对 Naive 取得正 Skill）、提高方向准确率（含高置信度 Top-30%/Top-20% 过滤）、保持多股预测独立性、提升扣费后净收益与超额 Alpha，同时在 `15 GiB RAM / 0B swap` 硬件上杜绝 OOM 杀进程。
- **核心功能点**：
  1. 50 只跨 10 行业核心龙头股多周期真实数据抓取（`1d` 5 年 / `60m` 3 年 / `30m` 2 年 / `15m` 1.5 年）+ 5,570 只全市场目录。
  2. 多周期实证对比，确立「`1d` 主波段策略 + `60m` 日内择时参考」双周期方案。
  3. 63 维严格因果无量纲特征 + `test_leakage_audit.py` 零泄露审计（`diff == 0.0`）+ 协变量偏移消融验证。
  4. 6+1 异构模型阵列（`LightGBM` / `XGBoost CUDA` / `CatBoost` / `PatchTST v2` / `iTransformer` / `BiGRU-TCN-Attn` / `Stacking 融合`）与 `LazyWindowDataset` 零拷贝低内存重构。
  5. 保守 A 股双边 `20 bps` 成本 + 严格 `T+1` + 逆波动率低换手调仓评估器与 `OverviewPage` 净值曲线可视化（无任何实盘/模拟下单脚本）。

## 关键假设 | Key Assumptions
- 详见 [ASSUMPTIONS.md](../ASSUMPTIONS.md) 与 [research_report.md](research_report.md)。

## 方案概览 | Solution Overview
- **架构与模块**：`src/quant_lab/`（`data` / `features` / `models` / `training` / `inference`）、`backend/`（FastAPI + SSE）、`frontend/`（React 18 + Vite + `@material/web` + ECharts）、`scripts/`（`cli.py` / `optimize_alpha.py` / `research_benchmark.py` / `start.sh`）、`tests/`（33 项测试）。
- **关键工程决策**：
  - 剔除导致协变量偏移的零填充 `30m→1d` 跨频因子（IC `0.0723 → 0.0503`）。
  - 关闭滞后 `MA20/MA60` 过滤（`use_regime_filter=False`），改用周期逆波动率调仓（`top_k=8, rebal_every=5`）。
  - 重构 `RobustFeatureScaler.fit_2d`、`LazyWindowDataset`、`iter_x_batches` 与 2D 直算 `6×C=378` 表格特征，树模型限线程 `n_jobs=8` 并逐模型释放显存/内存。

## 实现与自测 | Implementation & Self-testing
- **一键命令**：`make ci` && `bash scripts/start.sh`（访问 `http://127.0.0.1:8000`）。
- **质量闸门（`make ci`，耗时 `13s`）**：
  - `ruff check src backend scripts tests`：**All checks passed!（0 errors）**
  - `pytest --cov=src/quant_lab --cov-report=term-missing -q`：**33 passed, 1 warning，总覆盖率 85%（8.46s）**
  - `cd frontend && npm run build`：**0 errors（2.09s，产物 `frontend/dist/`）**
- **训练内存与模型实测**：
  - `1d` 50 股 6+1 模型（峰值 `VmRSS=3.43 GB`，≥ `7.84 GiB` 可用）：**7/7 扣 20bps 费滑点净盈利且跑赢 `-4.20%` 基准**，`ensemble_1d_multi_20261227_004429` 达 **MAPE `2.6360%`（Skill `+0.466%`）、DA `52.61%`、IC `0.0715`、RankIC `0.0859`、PICP `79.91%`、净收益 `+11.40%`（超额 `+15.60%`、夏普 `1.023`、MDD `-11.50%`）、多股相关 `0.1790`**。
  - `60m` 50 股 6+1 模型（耗时 `8m8s`，峰值 `VmRSS=3.76 GB`，≥ `7.60 GiB` 可用）：`ensemble_60m_multi_20261227_005248` 达 **MAPE `0.6180%`（Skill `+0.231%`）、DA `51.68%`、IC `0.0791`、RankIC `0.0763`、PICP `80.05%`、多股相关 `0.2255`**。
- **多股预测多样性检验（`eval-diversity`）**：`1d` 全 7 模型成对平均相关系数 `0.1135 ~ 0.2772`；`60m` 全 7 模型 `0.1484 ~ 0.2651`（全部远低于 `0.70`）。
- **在线服务与端到端 HTTP 冒烟（`uvicorn` PID `80682`，`127.0.0.1:8000`）**：
  - `GET /`、`GET /api/health`、`GET /api/system/status`、`GET /api/data/stocks?timeframe=1d|60m`（各 50 只）、`GET /api/models?timeframe=1d|60m`（各 7 个，含 `net_backtest.equity_curve` 160 点）全部 HTTP 200 且校验通过。
  - `POST /api/predict`：`600519` vs `300750` 在 `1d`（`[-0.119, -0.04, -0.064, 0.018, -0.012]` vs `[-0.032, 0.052, 0.09, -0.002, -0.222]`，含 `high_confidence`）与 `60m`（`2026-12-28 10:30` `-0.044%` vs `+0.003%`）均返回 200 且预测显著分化。
- **构建产物与核心文档**：`frontend/dist/`、14 个模型目录（`models/*_{1d,60m}_multi_20261227_*/`）、[research_report.md](research_report.md)、[alpha_optimization.json](alpha_optimization.json)、[system_design.md](system_design.md)、[user_guide.md](user_guide.md)、[README.md](../README.md)、[CHANGELOG.md](../CHANGELOG.md)、[ASSUMPTIONS.md](../ASSUMPTIONS.md)。

## 风险与后续改进 | Risks & Next Steps
- **已知限制**：① `1d` Stacking 的 `Top-30% DA`（`53.35%`）略低于 `LightGBM`（`56.05%`）；② `60m` 深度模型因低信噪比早停导致 DA 停在 `50.91%`；③ 3 折 Walk-Forward 中 Fold 2 存在 `-7.70%` 阶段性回撤；④ 早期 `15m` 基准任务因旧全量 3D 张量 OOM 未落盘；⑤ 未模拟涨跌停封板与冲击成本，不构成投资建议；⑥ `/api/health` 响应中的 `version` 字段仍保留 `4.0.0`，可在下个小版本同步。
- **建议迭代**：为 `60m` 深度模型引入截面 RankNet 损失与分类阈值重标定、接入 A 股法定交易日历、增加资金流向/北向资金等正交因子。
