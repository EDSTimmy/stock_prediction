# QuantLab · A 股多周期量化研究与预测工作台 (v5.0)

基于 **50 只沪深 300/500 跨 10 行业核心龙头股**真实前复权多周期数据（`1d / 60m / 30m / 15m`），采用 **63 维严格因果零泄露特征 + 低内存零拷贝滑窗架构 + 6+1 异构模型（GPU 深度学习 + 三大 GBDT + Stacking 校准融合）+ 真实 A 股双边 `20 bps` 费滑点与 `T+1` 净收益回测**，并提供遵循 **Material Design 3（`m3.material.io/develop/web`）** 规范的交互式 Web 工作台。

> 说明：本项目仅用于数据抓取、模型训练、回测评估与未来走势预测研究，不包含任何实盘或模拟交易执行脚本。完整研究过程、多周期对比与消融实验见 [docs/research_report.md](docs/research_report.md)。

## 核心亮点

- **双周期实证定位**：经 `1d / 60m / 30m` 系统对比（`30m` 负 Skill 淘汰），确立 **「日线 `1d` 主波段策略 + 小时线 `60m` 择时参考」** 方案。
- **三源容错多周期引擎**：覆盖沪/深/北交所，按 `BaoStock → 腾讯 API → Akshare` 自动容错与复权一致性（≤1%）校验；内置 50 只龙头股 + 沪深 300 基准指数 + **5,570 只全市场 A 股目录**。
- **63 维零泄露因果特征 & 多股去雷同**：全部 `1d` / `60m` 模型通过 `test_leakage_audit.py`（`diff == 0.0`），多股成对平均相关系数降至 `0.1135 ~ 0.2772`（远低于 `0.70`）。
- **低内存零拷贝训练**：针对 `15 GiB RAM / 0B swap` 环境重构 `LazyWindowDataset` 与 2D 直算表格特征，峰值 `VmRSS` 稳定在 `3.43 GB`（`1d`）/ `3.76 GB`（`60m`）。
- **真实扣费净收益可视化**：`OverviewPage` 支持查看扣双边 `20 bps` 成本 + 严格 `T+1` 后的 `Net / Gross / Benchmark` 净值曲线、超额收益与夏普比率 KPI。

## 快速开始（≤ 3 条命令）

```bash
# 1. 启动一体化 Web 服务（自动托管构建后的 M3 前端，默认端口 8000）
bash scripts/start.sh

# 2. 浏览器访问
# http://127.0.0.1:8000

# （可选）开发热更新模式（后端 8000 + Vite 前端 5173）
bash scripts/start.sh --dev
```

## 实测表现（50 只龙头股 · 63 维因果特征 · 6+1 异构模型）

### `1d` 主波段周期（`L=40, H=5`，Naive MAPE `2.6484%`，基准 `-4.20%`，扣双边 `20 bps` + `T+1`）

| 模型 | 设备 / 耗时 | MAPE (Skill) | DA (Top-30%) | IC / RankIC | PICP | 多股相关 | 净收益 (超额) | 夏普 / MDD |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Ensemble (Stacking)`** | Hybrid / `238.2s` | **`2.6360%` (`+0.466%`)** | `52.61%` (`53.35%`) | **`0.0715`** / `0.0859` | **`79.91%`** | `0.1790` | **`+11.40%` (`+15.60%`)** | **`1.023`** / `-11.50%` |
| `PatchTST v2` | RTX 4060 / `41.8s` | `2.6420%` (`+0.238%`) | `52.43%` (`54.44%`) | `0.0680` / `0.0675` | `74.60%` | `0.2772` | `+10.36%` (`+14.56%`) | `0.939` / `-13.89%` |
| `CatBoost (MAE)` | CPU / `51.4s` | `2.6384%` (`+0.378%`) | `52.72%` (`55.75%`) | `0.0675` / `0.0903` | `75.61%` | `0.1830` | `+9.16%` (`+13.36%`) | `0.797` / `-14.12%` |
| `XGBoost (CUDA)` | RTX 4060 / `21.6s` | `2.6381%` (`+0.386%`) | `52.34%` (`56.02%`) | `0.0632` / `0.0884` | `75.63%` | `0.1327` | `+8.03%` (`+12.23%`) | `0.800` / `-17.46%` |
| `iTransformer` | RTX 4060 / `43.4s` | `2.6636%` (`-0.576%`) | `52.84%` (`53.95%`) | `0.0463` / `0.0496` | `75.99%` | **`0.1135`** | `+7.60%` (`+11.80%`) | `0.749` / `-15.02%` |
| `LightGBM (L1)` | CPU / `26.7s` | `2.6370%` (`+0.427%`) | **`53.22%` (`56.05%`)** | `0.0669` / **`0.0907`** | `75.07%` | `0.1230` | `+3.19%` (`+7.39%`) | `0.371` / **`-11.05%`** |
| `BiGRU-TCN-Attn` | RTX 4060 / `53.3s` | `2.6713%` (`-0.866%`) | `52.44%` (`55.30%`) | `0.0381` / `0.0377` | `93.64%` | `0.2362` | `+0.87%` (`+5.07%`) | `0.164` / `-14.49%` |

### `60m` 日内择时参考（`L=48, H=1`，Naive MAPE `0.6194%`，20,500 测试样本）

- **`Ensemble (Stacking)`**：MAPE `0.6180%`（Skill `+0.231%`）、**DA `51.68%`**（Top-30% `52.96%`）、**IC `0.0791`**、RankIC `0.0763`、**PICP `80.05%`**、多股相关 `0.2255`。

## 目录结构

```
.
├─ config/             # config.yaml 与 50 只跨 10 行业核心股池 stock_list.txt
├─ data/               # raw/{1d,60m,30m,15m}/*.csv、metadata_*.json、stock_catalog.json
├─ models/             # 1d 与 60m 共 14 个模型快照（manifest.json、scaler.json、权重）
├─ src/quant_lab/      # 核心量化包（data / features / models / training / inference）
├─ backend/            # FastAPI 服务与 SSE 实时流
├─ frontend/           # React + Vite + @material/web + ECharts (M3 工作台)
├─ scripts/            # cli.py、optimize_alpha.py、research_benchmark.py、start.sh
├─ tests/              # 33 项 pytest 单元测试/零泄露审计/端到端测试（覆盖率 85%）
└─ docs/               # research_report.md / system_design.md / user_guide.md / agent_report.md
```

## 常用任务 (`Makefile`)

```bash
make fetch TF=1d      # 抓取 50 只龙头股 + 沪深 300 真实前复权数据（支持 1d/60m/30m/15m）
make train TF=1d      # 使用 GPU + 低内存模式训练 6+1 异构模型
make diversity TF=1d  # 检验 5 只不同行业股票未来预测轨迹差异度
make ci               # 一键执行 ruff lint + pytest（85% 覆盖率）+ 前端 build
```

## 环境要求与文档

- 必须使用 `stock_prediction` 环境（Python 3.11 + PyTorch CUDA）：`micromamba activate stock_prediction`。
- 详见 [docs/research_report.md](docs/research_report.md)、[docs/system_design.md](docs/system_design.md)、[docs/user_guide.md](docs/user_guide.md)、[ASSUMPTIONS.md](ASSUMPTIONS.md)、[docs/agent_report.md](docs/agent_report.md)。

## 常见问题

| 问题 | 解决方式 |
| :--- | :--- |
| `stock_prediction` 环境激活报错 | 执行 `make setup` 创建并安装 CUDA 依赖，或确认 `micromamba` 已加入 `PATH` |
| 部分北交所代码 BaoStock 拉不到 | 系统已自动切换为 `腾讯接口 → Akshare` |
| 担心低内存机器训练被 OOM 杀死 | v5.0 已默认启用 `LazyWindowDataset` 与 `n_jobs=8`，避免全量 3D 物化 |
| 前端修改后页面未更新 | 运行 `bash scripts/start.sh --build` 重新打包 `frontend/dist`，或使用 `--dev` 模式 |
