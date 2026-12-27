# QuantLab v5.0 系统设计文档

## 1. 总体架构

```mermaid
flowchart LR
    subgraph Sources["多源 A 股多周期引擎"]
        BS["BaoStock\n(1d/60m/30m/15m qfq)"]
        TX["腾讯 API\n(分段日线/分钟兜底)"]
        AK["Akshare 兜底"]
    end

    subgraph Core["src/quant_lab 核心层 (低内存零拷贝)"]
        DATA["symbol_utils / catalog / fetcher\n(data/raw/{tf}/*.csv, 50股+指数)"]
        FEAT["63维严格因果特征\n+ 截面排名/超额Alpha\n+ LazyWindowDataset(gap=H)"]
        MOD["树模型: LightGBM / XGBoost(CUDA) / CatBoost\n深度: PatchTST v2 / iTransformer / BiGRU-TCN-Attn\n集成: SLSQP + Logistic Stacking 校准"]
        BT["A 股净收益评估器\n(20bps双边成本 + T+1 + 逆波动率调仓)"]
        INF["QuantPredictor\n(多周期回测 + 高置信星标 + 精准时间槽位)"]
    end

    subgraph Backend["FastAPI 后端"]
        API["REST API + SSE 流式推送\n(多周期抓取/训练/预测/GPU监控)"]
    end

    subgraph Frontend["Material Design 3 前端"]
        UI["React 18 + Vite + @material/web + ECharts\n总览(净值曲线) | 数据抓取 | GPU训练 | 走势预测"]
    end

    Sources --> DATA --> FEAT --> MOD --> BT --> INF
    DATA <--> API
    MOD <--> API
    INF <--> API
    API <--> UI
```

## 2. 关键工程设计

| 模块 | 核心设计 | 解决的问题 |
| :--- | :--- | :--- |
| `data/` | `BaoStock → Tencent → Akshare` 三源容错，复权重叠误差 ≤1%，支持 `1d/60m/30m/15m` | 解决代码抓取失败、复权断层与周期单一问题 |
| `features/indicators.py` | 63 维严格因果无量纲特征（`shift(1)` 同时间量比与跨日上下文 + 同时间戳截面排名/行业超额） | 彻底消除前视泄露与多股雷同（成对相关度降至 `0.11 ~ 0.28`） |
| `features/dataset.py` | `RobustFeatureScaler.fit_2d` + `LazyWindowDataset`（仅存 2D `float32` + `int32` 索引）+ 2D 直算 `6×C=378` 表格特征 | 将 `15 GiB RAM / 0B swap` 下峰值内存从 OOM（`9.9~11.7 GB`）降至 `3.43 ~ 3.76 GB` |
| `models/` | 3 异构树模型（L1/MAE）+ 3 异构深度模型（RevIN + Softplus 非交叉分位数头）+ Stacking 校准 | 提升 IC、MAPE Skill、PICP 覆盖率与样本外稳健性 |
| `training/backtest.py` | 双边 `20 bps`（买 `7.5` / 卖 `12.5`）、严格 `T+1`、`rebal_every=5`、`top_k=8` 逆波动率权重 | 真实评估扣除多次交易费滑点后的净收益与超额 Alpha |

## 3. 深度模型多任务复合损失函数

训练时收益率与分位数统一放大至百分比尺度（$\times 100$），并加入 SmoothL1（`beta=0.25%`）、Batch IC 损失、Pairwise Rank 损失、Pinball 分位数损失、标签平滑 BCE 与差分损失，辅以 Linear Warmup + CosineAnnealingLR 与 EMA（`0.995`），同时兼顾点误差 MAPE、横截面排序 IC 与方向概率校准。

> 完整实证数据、消融实验与风险披露见 [research_report.md](research_report.md)。
