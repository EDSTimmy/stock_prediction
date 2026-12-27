# QuantLab v5.0 使用指南

## 1. 一键启动 Web 工作台

```bash
# 生产一体化模式（自动托管前端构建产物，单端口访问）
bash scripts/start.sh
# 浏览器访问 http://127.0.0.1:8000

# 开发热更新模式（后端 8000 + Vite 前端 5173）
bash scripts/start.sh --dev
```

## 2. 四大界面功能

1. **实验总览（支持 `1d / 60m / 30m / 15m` 切换）**：
   - 查看 GPU 显存与算力状态、本地股票池规模与最新数据时间；
   - 查看扣 `20 bps` 成本净收益、超额收益、夏普比率 KPI 卡片与 **Net / Gross / Benchmark 净值曲线图**（`1d` 多股模型）；
   - 对比 6+1 模型测试集 MAPE / MAPE Skill、DA / Top-30% 高置信 DA、IC 与多股独立性徽章。
2. **数据管理与抓取**：
   - 支持选择周期（`1d / 60m / 30m / 15m`），输入任意 A 股代码或中文名称联想；
   - 通过 SSE 实时流展示抓取进度并查看前复权 K 线及 `MA5/MA20/MA60`。
3. **GPU 模型训练**：
   - 支持自由勾选 **6+1 模型**（`PatchTST v2`、`iTransformer`、`BiGRU-TCN-Attn`、`LightGBM`、`XGBoost CUDA`、`CatBoost`、`Stacking 融合`）；
   - 支持周期、窗口长度、预测步长、Epochs、Batch Size、学习率与 CUDA AMP 配置，实时推送 SSE 曲线与 GPU 显存。
4. **走势预测与对比**：
   - 选择股票、周期与多个已训练模型（Filter Chips），展示样本外回测曲线、未来预测收盘价/涨跌幅、`10%~90%` 防交叉置信带、上涨概率及 **高置信星标（`high_confidence`）**；
   - 小时线 `60m` 预测精准输出 A 股未来交易槽位（`10:30 / 11:30 / 14:00 / 15:00`）。

## 3. REST API 概览

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| GET | `/api/health` | 健康检查 |
| GET | `/api/system/status` | PyTorch/CUDA/GPU 显存与多周期数据模型统计 |
| GET | `/api/data/search?q=...` | A 股代码/名称模糊搜索 |
| GET | `/api/data/stocks?timeframe=1d` | 指定周期本地已抓取股票列表 |
| GET | `/api/data/stocks/{code}/kline?timeframe=1d` | 单股 K 线与均线 |
| POST | `/api/data/fetch` | 触发手动抓取（返回 `task_id`） |
| GET | `/api/data/tasks/{task_id}/stream` | 抓取进度 SSE 流 |
| POST | `/api/train/start` | 启动 GPU 训练任务（返回 `task_id`） |
| GET | `/api/train/tasks/{task_id}/stream` | 训练 Epoch/Loss/GPU SSE 流 |
| POST | `/api/train/tasks/{task_id}/cancel` | 中止运行中的训练任务 |
| GET | `/api/models?timeframe=1d` | 列出指定周期模型及其测试指标与 `net_backtest` |
| POST | `/api/predict` | 执行多周期单股多模型预测与回测对比 |

## 4. 命令行快捷入口

```bash
# 抓取 50 股多周期真实数据
micromamba run -n stock_prediction python scripts/cli.py fetch --timeframe 1d --refresh-catalog
micromamba run -n stock_prediction python scripts/cli.py fetch --timeframe 60m

# 训练 1d / 60m 全套 6+1 模型（低内存零拷贝模式）
micromamba run -n stock_prediction python scripts/cli.py train --timeframe 1d --seq-len 40 --horizon 5 --epochs 40 --batch-size 512 --models patchtst,itransformer,bigru_attn,lightgbm,xgboost,catboost,ensemble
micromamba run -n stock_prediction python scripts/cli.py train --timeframe 60m --seq-len 48 --horizon 1 --epochs 25 --batch-size 512 --models patchtst,itransformer,bigru_attn,lightgbm,xgboost,catboost,ensemble

# 多股预测差异度检验与单股预测
micromamba run -n stock_prediction python scripts/cli.py eval-diversity --timeframe 1d
micromamba run -n stock_prediction python scripts/cli.py eval-diversity --timeframe 60m
micromamba run -n stock_prediction python scripts/cli.py predict --symbol 600519 --timeframe 1d
```
