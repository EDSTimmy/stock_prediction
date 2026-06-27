# getdata.py — 多源股票数据获取工具

> 从多种上游 API 拉取 A 股分钟级 K 线数据，自动 Fallback，输出标准 CSV 供下游训练/预测使用。

---

## 快速开始

```bash
# 自动模式：腾讯优先，失败自动切换 akshare
python scripts/getdata.py --code 600519

# 指定只使用腾讯源
python scripts/getdata.py --code 000001 --source tencent

# 指定只使用 akshare
python scripts/getdata.py --code 600036 --source akshare

# 批量获取（从配置文件读取代码）
python scripts/getdata.py

# 获取全市场股票列表（需要 akshare 支持）
python scripts/getdata.py --api akshare
```

---

## 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--code` | `""` | 股票代码，如 `600519`。为空时使用 `config.yaml` 中的 `stock_code` |
| `--api` | `auto` | 数据源模式：`auto`（自动 Fallback）、`tencent`、`akshare` |
| `--source` | `""` | 直接指定单一数据源，优先级高于 `--api` |
| `--adjust` | `hfq` | 复权方式（仅 akshare 支持）：`none`、`qfq`、`hfq` |

---

## 数据源对比

| 特性 | 腾讯 (`tencent`) | Akshare (`akshare`) |
|------|:--:|:--:|
| 免费使用 | ✅ | ✅ |
| 需要 Token | ❌ | ❌ |
| 分钟级 K 线 | ✅ 1/5/15/30/60min | ✅ 1/5/15/30/60min |
| 网络稳定性 | ⭐⭐⭐ 稳定 | ⭐ 不稳定，常有代理/防火墙问题 |
| 需要安装额外库 | ❌ 只用标准库 + urllib3 | ✅ `pip install akshare` |
| 全市场股票列表 | ❌ | ✅ `stock_zh_a_spot_em()` |
| 数据字段完整度 | ⚠ 缺换手率、成交额需估算 | ✅ 完整 |

---

## 自动 Fallback 机制

```
tencent（腾讯）  ──成功──▶  返回数据
       │
       ▼ 失败
akshare（东方财富）──成功──▶  返回数据
       │
       ▼ 失败
    报错退出
```

每次请求按此顺序依次尝试，任何一个源成功即停止。可通过 `--source` 跳过此机制直接指定单一源。

---

## 输出格式

每个股票输出一个 CSV 文件到 `stock_daily/{代码}.csv`，固定 12 列：

| 列名 | 类型 | 说明 | 示例 |
|------|------|------|------|
| `ts_code` | str | 6 位股票代码 | `600519` |
| `trade_date` | str | 交易时间 `YYYYMMDD HHMMSS` | `20260626 150000` |
| `open` | float | 开盘价 | `1170.30` |
| `high` | float | 最高价 | `1170.30` |
| `low` | float | 最低价 | `1168.16` |
| `close` | float | 收盘价 | `1168.63` |
| `change` | float | 涨跌额（相对于前一 bar） | `-1.42` |
| `pct_change` | float | 涨跌幅 % | `-0.121` |
| `vol` | float | 成交量（股） | `211700.0` |
| `amount` | float | 成交额（元） | `247483651.0` |
| `amplitude` | float | 振幅 % | `0.183` |
| `exchange_rate` | float | 换手率 %（腾讯源填 0） | `0.0` |

> **降序排列**：最新数据在第一行，与项目下游处理逻辑一致。

---

## 数据源内部说明

### TencentSource

- **API 端点**：`https://ifzq.gtimg.cn/appstock/app/kline/mkline`
- **依赖**：仅 `urllib3`（无需 `akshare`）
- **市场前缀**：上海 `sh`，深圳 `sz`
- **数据量**：每次返回最近 320 根 bar
- **缺失字段处理**：
  - `change` / `pct_change`：根据相邻 bar 的 close 差值计算
  - `amount`：`均价 × 成交量` 估算
  - `exchange_rate`：填 0

### AkshareSource

- **API 端点**：`push2his.eastmoney.com`（通过 `akshare` 库）
- **依赖**：`pip install akshare`
- **数据量**：按日期范围精确筛选
- **数据字段**：完整，无需估算

### 如何添加新数据源

1. 继承 `src/stock_prediction/datasource.py` 中的 `DataSource` 抽象类
2. 实现 `is_available()` 和 `fetch_kline()` 两个方法
3. 在 `MultiSourceManager.__init__` 中注册新源

---

## 与下游的衔接

```
getdata.py
    │
    ▼  CSV
stock_daily/{code}.csv
    │
    ▼  data_preprocess.py
pkl_handle/train.pkl
    │
    ▼  train.py / predict.py
模型训练 / 预测推理
```

`getdata.py` 只负责最上游的数据获取，对下游完全透明。任何能产出上述 12 列 CSV 的工具都可以替代它。

---

## 常见问题

| 问题 | 解决 |
|------|------|
| akshare 提示 `ProxyError` | 网络代理拦截了 `push2his.eastmoney.com`，用 `--source tencent` 绕过 |
| 腾讯源返回数据量为 0 | 检查股票代码是否正确、该股是否有分钟数据 |
| 想拉日线而非分钟线 | 目前只支持分钟级。日线可改 `datasource.py` 中腾讯 API 参数 `klt=101` |
| 如何批量更新已有数据 | 用 `scripts/fetch_stocks_tencent.py`（备用脚本）或循环调用 `getdata.py` |
| CSV 中的成交额不准确 | 腾讯源用均价估算，建议换 akshare 获取准确值 |
