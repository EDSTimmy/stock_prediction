"""研究级无泄露特征工程 v2：量价核心 + 日内微结构 + 因果日线上下文 + 横截面/板块 Alpha。

铁律：
1. 所有特征严格因果（Zero Look-ahead Leakage），绝不访问 t+1 及以后数据。
2. 绝不包含绝对价格或全市场纯共享列，杜绝跨股票预测雷同。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_lab.data.catalog import get_sector
from quant_lab.data.sources import normalize_timeframe

_EPS = 1e-8

# 共 56 维严格因果、尺度无关、个股差异化特征
FEATURE_COLUMNS: list[str] = [
    # 1. 多周期收益与加速/反转 (8)
    "log_ret_1",
    "log_ret_2",
    "log_ret_3",
    "log_ret_5",
    "log_ret_10",
    "log_ret_20",
    "ret_accel_5_10",
    "ret_z_1",
    # 2. K 线形态 (5)
    "body_ratio",
    "hl_range",
    "upper_shadow",
    "lower_shadow",
    "close_pos",
    # 3. 均线乖离与趋势 (7)
    "bias_ma5",
    "bias_ma10",
    "bias_ma20",
    "bias_ma60",
    "ma5_ma20_diff",
    "ma10_ma60_diff",
    "slope_ma20",
    # 4. 量价与换手 (6)
    "vol_ratio_5",
    "vol_ratio_20",
    "log_vol_chg",
    "vol_price_corr_10",
    "obv_slope_10",
    "tod_vol_ratio",
    # 5. 动量与震荡 (9)
    "rsi_6",
    "rsi_14",
    "macd_dif_rel",
    "macd_hist_rel",
    "kdj_k",
    "kdj_d",
    "kdj_j",
    "boll_pos",
    "boll_width",
    # 6. 波动与风险 (3)
    "atr_rel_14",
    "rvol_5",
    "rvol_20",
    # 7. 日内微结构 (7)（分钟/小时线有效，日线自动为平滑零值/中性）
    "vwap_dev",
    "intraday_ret",
    "vs_prev_close",
    "intraday_pos",
    "bar_pos_in_day",
    "is_first_bar",
    "is_last_bar",
    # 8. 因果前日日线上下文 (6)
    "d_bias_ma20",
    "d_rsi_14",
    "d_rvol_20",
    "d_turn_ratio",
    "d_pe_zscore",
    "d_pb_zscore",
    # 9. 同刻横截面排名、行业板块与大盘相对 Alpha (12)
    "cs_rank_ret_1",
    "cs_rank_ret_5",
    "cs_rank_vol",
    "cs_rank_rsi",
    "cs_rank_vwap",
    "sector_excess_ret_1",
    "sector_excess_ret_5",
    "excess_ret_1",
    "excess_ret_5",
    "excess_ret_20",
    "rel_vol_mkt",
    "beta_20",
]

FEATURE_LABELS_ZH: dict[str, str] = {
    "log_ret_1": "1期对数收益",
    "log_ret_2": "2期对数收益",
    "log_ret_3": "3期对数收益",
    "log_ret_5": "5期对数收益",
    "log_ret_10": "10期对数收益",
    "log_ret_20": "20期对数收益",
    "ret_accel_5_10": "收益加速度(5-10)",
    "ret_z_1": "1期收益波动比(反转)",
    "body_ratio": "实体涨跌比",
    "hl_range": "振幅比",
    "upper_shadow": "上影线比率",
    "lower_shadow": "下影线比率",
    "close_pos": "收盘区间分位",
    "bias_ma5": "MA5乖离率",
    "bias_ma10": "MA10乖离率",
    "bias_ma20": "MA20乖离率",
    "bias_ma60": "MA60乖离率",
    "ma5_ma20_diff": "MA5-MA20差比",
    "ma10_ma60_diff": "MA10-MA60差比",
    "slope_ma20": "MA20斜率",
    "vol_ratio_5": "5期量比",
    "vol_ratio_20": "20期量比",
    "log_vol_chg": "成交量对数变化",
    "vol_price_corr_10": "10期量价相关",
    "obv_slope_10": "OBV 10期斜率",
    "tod_vol_ratio": "同刻相对量比",
    "rsi_6": "RSI(6)",
    "rsi_14": "RSI(14)",
    "macd_dif_rel": "MACD DIF相对值",
    "macd_hist_rel": "MACD柱相对值",
    "kdj_k": "KDJ-K",
    "kdj_d": "KDJ-D",
    "kdj_j": "KDJ-J",
    "boll_pos": "布林带位置",
    "boll_width": "布林带宽度",
    "atr_rel_14": "相对ATR(14)",
    "rvol_5": "5期实现波动率",
    "rvol_20": "20期实现波动率",
    "vwap_dev": "日内VWAP偏离",
    "intraday_ret": "日内累计收益",
    "vs_prev_close": "相对昨收收益",
    "intraday_pos": "日内高低分位",
    "bar_pos_in_day": "日内交易进度",
    "is_first_bar": "开盘首根标志",
    "is_last_bar": "尾盘末根标志",
    "d_bias_ma20": "前日MA20乖离",
    "d_rsi_14": "前日RSI(14)",
    "d_rvol_20": "前日20日波动",
    "d_turn_ratio": "前日换手比",
    "d_pe_zscore": "前日PE Z值",
    "d_pb_zscore": "前日PB Z值",
    "cs_rank_ret_1": "同刻1期收益排名",
    "cs_rank_ret_5": "同刻5期收益排名",
    "cs_rank_vol": "同刻量比排名",
    "cs_rank_rsi": "同刻RSI排名",
    "cs_rank_vwap": "同刻VWAP偏离排名",
    "sector_excess_ret_1": "板块1期超额收益",
    "sector_excess_ret_5": "板块5期超额收益",
    "excess_ret_1": "1期超额收益",
    "excess_ret_5": "5期超额收益",
    "excess_ret_20": "20期超额收益",
    "rel_vol_mkt": "相对市场波动比",
    "beta_20": "20期滚动Beta",
    "id_am_ret": "早盘收益",
    "id_pm_ret": "午盘收益",
    "id_pm_minus_am": "聪明钱尾盘差",
    "id_last_bar_ret": "尾盘末bar收益",
    "id_last_vol_share": "尾盘成交量占比",
    "id_first_vol_share": "开盘成交量占比",
    "id_vwap_dev": "收盘VWAP偏离",
    "id_down_vol_ratio": "下行波动占比",
    "id_skew": "日内收益偏度",
    "id_vp_corr": "日内量价相关",
    "id_pm_minus_am_ma5": "聪明钱效应MA5",
    "id_vwap_dev_ma5": "VWAP偏离MA5",
}


def _compute_rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / (avg_loss + _EPS)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return (rsi - 50.0) / 50.0


def _rolling_zscore(series: pd.Series, window: int = 60) -> pd.Series:
    mean = series.rolling(window, min_periods=15).mean()
    std = series.rolling(window, min_periods=15).std()
    z = (series - mean) / (std + _EPS)
    return z.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-5.0, 5.0)


def _a_share_bar_progress(hhmm_series: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """根据 `HH:MM` 计算 A 股固定交易进度 [0, 1]（09:30-11:30 / 13:00-15:00 共 240 分钟，严格因果）。"""
    prog = np.zeros(len(hhmm_series), dtype=np.float32)
    is_first = np.zeros(len(hhmm_series), dtype=np.float32)
    is_last = np.zeros(len(hhmm_series), dtype=np.float32)
    for i, s in enumerate(hhmm_series.astype(str)):
        try:
            hh, mm = int(s[0:2]), int(s[3:5])
            total_m = hh * 60 + mm
            if total_m <= 11 * 60 + 30:
                elapsed = max(0, total_m - (9 * 60 + 30))
            else:
                elapsed = 120 + max(0, min(120, total_m - 13 * 60))
            prog[i] = float(np.clip(elapsed / 240.0, 0.0, 1.0))
            if elapsed <= 60 and total_m <= 10 * 60 + 30:
                # 兼容 60m 首根 10:30，30m 首根 10:00，15m 首根 09:45
                is_first[i] = 1.0 if total_m <= 10 * 60 + 30 else 0.0
            if total_m >= 15 * 60:
                is_last[i] = 1.0
        except Exception:
            prog[i] = 0.5
    return prog, is_first, is_last


def _compute_daily_context_table(daily_df: pd.DataFrame) -> pd.DataFrame:
    """从日线构建严格因果的日线上下文指标表（`shift(1)` 确保日内仅使用前一日收盘后已知信息）。"""
    d = daily_df.copy()
    d["day"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    d = d.sort_values("day").drop_duplicates(subset=["day"], keep="last").reset_index(drop=True)
    c = d["close"].astype(float)
    log_c = np.log(c.clip(lower=_EPS))
    r1 = log_c - log_c.shift(1)
    ma20 = c.rolling(20, min_periods=5).mean()
    turn = pd.to_numeric(d["turn"], errors="coerce") if "turn" in d.columns else pd.Series(np.nan, index=d.index)
    pe = pd.to_numeric(d["pe_ttm"], errors="coerce") if "pe_ttm" in d.columns else pd.Series(np.nan, index=d.index)
    pb = pd.to_numeric(d["pb_mrq"], errors="coerce") if "pb_mrq" in d.columns else pd.Series(np.nan, index=d.index)

    ctx = pd.DataFrame({"day": d["day"]})
    ctx["d_bias_ma20"] = ((c - ma20) / (ma20 + _EPS)).fillna(0.0)
    ctx["d_rsi_14"] = _compute_rsi(c, 14).fillna(0.0)
    ctx["d_rvol_20"] = r1.rolling(20, min_periods=5).std().fillna(0.0)
    turn_clean = turn.replace([np.inf, -np.inf], np.nan)
    if turn_clean.notna().sum() > 20 and (turn_clean.fillna(0) > 0).sum() > 20:
        t_ma20 = turn_clean.rolling(20, min_periods=5).mean()
        ctx["d_turn_ratio"] = np.log(turn_clean.clip(lower=1e-4) / t_ma20.clip(lower=1e-4)).fillna(0.0)
    else:
        ctx["d_turn_ratio"] = 0.0
    pe_v = pe.where((pe.notna()) & (pe > -200) & (pe < 500), np.nan)
    pb_v = pb.where((pb.notna()) & (pb > -50) & (pb < 100), np.nan)
    ctx["d_pe_zscore"] = _rolling_zscore(pe_v, 60) if pe_v.notna().sum() > 20 else 0.0
    ctx["d_pb_zscore"] = _rolling_zscore(pb_v, 60) if pb_v.notna().sum() > 20 else 0.0

    # 关键因果隔离：全体特征 shift(1)，使当日所有分钟/小时 bar 仅能看到前一完整交易日统计
    for col in ("d_bias_ma20", "d_rsi_14", "d_rvol_20", "d_turn_ratio", "d_pe_zscore", "d_pb_zscore"):
        ctx[col] = ctx[col].shift(1).fillna(0.0)
    return ctx


_INTRADAY_AGG_COLS = [
    "id_am_ret",
    "id_pm_ret",
    "id_pm_minus_am",
    "id_last_bar_ret",
    "id_last_vol_share",
    "id_first_vol_share",
    "id_vwap_dev",
    "id_down_vol_ratio",
    "id_skew",
    "id_vp_corr",
    "id_pm_minus_am_ma5",
    "id_vwap_dev_ma5",
]


def compute_intraday_to_daily_factors(intraday_df: pd.DataFrame) -> pd.DataFrame:
    """将单只股票的 30m/60m 日内 K 线按交易日严格因果聚合成日线微结构 Alpha 因子。

    在每个交易日 t 收盘（15:00）节点，仅聚合该日 t 已完整结束的日内 bar，绝不读取 t+1。
    """
    if intraday_df is None or intraday_df.empty:
        return pd.DataFrame(columns=["day"] + _INTRADAY_AGG_COLS)

    idf = intraday_df.copy()
    dt_p = pd.to_datetime(idf["date"])
    idf["day"] = dt_p.dt.strftime("%Y-%m-%d")
    idf["hhmm"] = dt_p.dt.strftime("%H:%M")
    idf = idf.sort_values("date", ascending=True).reset_index(drop=True)

    open_p = idf["open"].astype(float).clip(lower=_EPS)
    close_p = idf["close"].astype(float).clip(lower=_EPS)
    vol = idf["volume"].astype(float).clip(lower=0.0)
    amt = pd.to_numeric(idf["amount"], errors="coerce").fillna(close_p * vol).clip(lower=0.0)
    idf["bar_ret"] = np.log(close_p / open_p)
    idf["vol"] = vol
    idf["amt"] = amt
    idf["close"] = close_p
    idf["open"] = open_p
    idf["is_am"] = idf["hhmm"] <= "11:30"

    rows = []
    for day, g in idf.groupby("day", sort=True):
        if len(g) < 2:
            continue
        r = g["bar_ret"].to_numpy(dtype=np.float64)
        v = g["vol"].to_numpy(dtype=np.float64)
        a = g["amt"].to_numpy(dtype=np.float64)
        is_am = g["is_am"].to_numpy(dtype=bool)
        tot_v = float(np.sum(v)) + _EPS
        tot_a = float(np.sum(a))

        am_ret = float(np.sum(r[is_am])) if is_am.any() else 0.0
        pm_ret = float(np.sum(r[~is_am])) if (~is_am).any() else 0.0
        last_ret = float(r[-1])
        last_vs = float(v[-1] / tot_v)
        first_vs = float(v[0] / tot_v)
        vwap = (tot_a / tot_v) if tot_a > 0 else float(g["close"].iloc[-1])
        vwap_dev = float(np.clip((float(g["close"].iloc[-1]) - vwap) / (vwap + _EPS), -0.1, 0.1))

        down_var = float(np.sum(r[r < 0] ** 2))
        tot_var = float(np.sum(r ** 2)) + 1e-12
        down_ratio = down_var / tot_var

        if len(r) >= 3 and np.std(r) > 1e-9:
            rc = r - np.mean(r)
            skew = float(np.clip(np.mean(rc ** 3) / ((np.std(r) + 1e-9) ** 3), -4.0, 4.0))
        else:
            skew = 0.0

        if len(r) >= 3 and np.std(r) > 1e-9 and np.std(v) > 1e-9:
            vp = float(np.corrcoef(r, v)[0, 1])
            vp = vp if np.isfinite(vp) else 0.0
        else:
            vp = 0.0

        rows.append(
            {
                "day": str(day),
                "id_am_ret": am_ret,
                "id_pm_ret": pm_ret,
                "id_pm_minus_am": pm_ret - am_ret,
                "id_last_bar_ret": last_ret,
                "id_last_vol_share": last_vs,
                "id_first_vol_share": first_vs,
                "id_vwap_dev": vwap_dev,
                "id_down_vol_ratio": down_ratio,
                "id_skew": skew,
                "id_vp_corr": vp,
            }
        )

    if not rows:
        return pd.DataFrame(columns=["day"] + _INTRADAY_AGG_COLS)
    out = pd.DataFrame(rows).sort_values("day").reset_index(drop=True)
    out["id_pm_minus_am_ma5"] = out["id_pm_minus_am"].rolling(5, min_periods=1).mean()
    out["id_vwap_dev_ma5"] = out["id_vwap_dev"].rolling(5, min_periods=1).mean()
    return out


def compute_features(
    stock_df: pd.DataFrame,
    market_df: pd.DataFrame | None = None,
    warmup_bars: int = 60,
    timeframe: str = "1d",
    daily_stock_df: pd.DataFrame | None = None,
    intraday_stock_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """为单只股票计算全部严格因果特征（日线与分钟/小时线通用）。

    返回 DataFrame 含 `date`, `close`（绝不进入特征列）及全部 `FEATURE_COLUMNS`。
    """
    tf = normalize_timeframe(timeframe)
    is_intraday = tf != "1d"

    df = stock_df.copy()
    dt_parsed = pd.to_datetime(df["date"])
    fmt = "%Y-%m-%d %H:%M" if is_intraday else "%Y-%m-%d"
    df["date"] = dt_parsed.dt.strftime(fmt)
    df["day"] = dt_parsed.dt.strftime("%Y-%m-%d")
    df["hhmm"] = dt_parsed.dt.strftime("%H:%M") if is_intraday else "15:00"
    df = df.sort_values("date", ascending=True).drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    open_p = df["open"].astype(float)
    high_p = df["high"].astype(float)
    low_p = df["low"].astype(float)
    close_p = df["close"].astype(float)
    prev_close = close_p.shift(1).replace(0.0, np.nan)
    vol = df["volume"].astype(float).clip(lower=1.0)
    amt = pd.to_numeric(df["amount"], errors="coerce").fillna(close_p * vol).clip(lower=0.0)

    feat = pd.DataFrame({"date": df["date"], "close": close_p})

    # 1. 多周期对数收益率、加速度与波动归一化反转因子
    log_close = np.log(close_p.clip(lower=_EPS))
    for w in (1, 2, 3, 5, 10, 20):
        feat[f"log_ret_{w}"] = log_close - log_close.shift(w)
    feat["ret_accel_5_10"] = feat["log_ret_5"] - 0.5 * feat["log_ret_10"]

    # 2. K 线形态
    hl_span = (high_p - low_p).clip(lower=_EPS)
    feat["body_ratio"] = (close_p - open_p) / open_p.clip(lower=_EPS)
    feat["hl_range"] = (high_p - low_p) / prev_close
    feat["upper_shadow"] = (high_p - pd.concat([open_p, close_p], axis=1).max(axis=1)) / hl_span
    feat["lower_shadow"] = (pd.concat([open_p, close_p], axis=1).min(axis=1) - low_p) / hl_span
    feat["close_pos"] = (close_p - low_p) / hl_span

    # 3. 均线乖离率与趋势斜率
    ma5 = close_p.rolling(5, min_periods=5).mean()
    ma10 = close_p.rolling(10, min_periods=10).mean()
    ma20 = close_p.rolling(20, min_periods=20).mean()
    ma60 = close_p.rolling(60, min_periods=60).mean()
    feat["bias_ma5"] = (close_p - ma5) / (ma5 + _EPS)
    feat["bias_ma10"] = (close_p - ma10) / (ma10 + _EPS)
    feat["bias_ma20"] = (close_p - ma20) / (ma20 + _EPS)
    feat["bias_ma60"] = (close_p - ma60) / (ma60 + _EPS)
    feat["ma5_ma20_diff"] = (ma5 - ma20) / (ma20 + _EPS)
    feat["ma10_ma60_diff"] = (ma10 - ma60) / (ma60 + _EPS)
    feat["slope_ma20"] = (ma20 - ma20.shift(5)) / (ma20.shift(5) + _EPS)

    # 4. 量价与同刻相对量比（使用 shift(1) 严格因果！）
    vol_ma5 = vol.rolling(5, min_periods=5).mean()
    vol_ma20 = vol.rolling(20, min_periods=20).mean()
    feat["vol_ratio_5"] = np.log((vol + _EPS) / (vol_ma5 + _EPS))
    feat["vol_ratio_20"] = np.log((vol + _EPS) / (vol_ma20 + _EPS))
    feat["log_vol_chg"] = np.log(vol) - np.log(vol.shift(1))
    feat["vol_price_corr_10"] = feat["log_ret_1"].rolling(10, min_periods=6).corr(feat["log_vol_chg"]).fillna(0.0)
    sign_dir = np.sign(close_p.diff().fillna(0.0))
    obv = (sign_dir * vol).cumsum()
    feat["obv_slope_10"] = (obv - obv.shift(10)) / (vol_ma20 * 10.0 + _EPS)

    if is_intraday:
        # 同 HH:MM 时刻过去 20 日均量（shift(1) 彻底隔离当前 bar）
        tod_avg = vol.groupby(df["hhmm"]).transform(lambda s: s.shift(1).rolling(20, min_periods=3).mean())
        feat["tod_vol_ratio"] = np.log((vol + _EPS) / (tod_avg.fillna(vol_ma20) + _EPS))
    else:
        feat["tod_vol_ratio"] = feat["vol_ratio_20"]

    # 5. 动量与震荡
    feat["rsi_6"] = _compute_rsi(close_p, 6)
    feat["rsi_14"] = _compute_rsi(close_p, 14)
    ema12 = close_p.ewm(span=12, adjust=False).mean()
    ema26 = close_p.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    feat["macd_dif_rel"] = dif / (close_p + _EPS)
    feat["macd_hist_rel"] = (dif - dea) * 2.0 / (close_p + _EPS)

    low_9 = low_p.rolling(9, min_periods=3).min()
    high_9 = high_p.rolling(9, min_periods=3).max()
    rsv = (close_p - low_9) / (high_9 - low_9 + _EPS)
    kdj_k = rsv.ewm(alpha=1.0 / 3.0, adjust=False).mean()
    kdj_d = kdj_k.ewm(alpha=1.0 / 3.0, adjust=False).mean()
    kdj_j = 3.0 * kdj_k - 2.0 * kdj_d
    feat["kdj_k"] = kdj_k - 0.5
    feat["kdj_d"] = kdj_d - 0.5
    feat["kdj_j"] = (kdj_j - 0.5).clip(-1.5, 1.5)

    std20 = close_p.rolling(20, min_periods=20).std()
    feat["boll_pos"] = (close_p - ma20) / (2.0 * std20 + _EPS)
    feat["boll_width"] = (4.0 * std20) / (ma20 + _EPS)

    # 6. 波动与风险
    tr = pd.concat([high_p - low_p, (high_p - prev_close).abs(), (low_p - prev_close).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    feat["atr_rel_14"] = atr14 / (close_p + _EPS)
    feat["rvol_5"] = feat["log_ret_1"].rolling(5, min_periods=3).std()
    feat["rvol_20"] = feat["log_ret_1"].rolling(20, min_periods=10).std()
    feat["ret_z_1"] = (feat["log_ret_1"] / (feat["rvol_20"].fillna(0.0) + 1e-4)).clip(-6.0, 6.0)

    # 7. 日内微结构因子（全部严格因果：仅使用当日 <= t 及前一日收盘价）
    if is_intraday:
        cum_amt = amt.groupby(df["day"]).cumsum()
        cum_vol = vol.groupby(df["day"]).cumsum()
        vwap = cum_amt / (cum_vol + _EPS)
        feat["vwap_dev"] = ((close_p - vwap) / (vwap + _EPS)).clip(-0.15, 0.15)

        day_open = open_p.groupby(df["day"]).transform("first")
        feat["intraday_ret"] = np.log(close_p.clip(lower=_EPS) / day_open.clip(lower=_EPS))

        day_last_close = close_p.groupby(df["day"]).last()
        prev_day_map = day_last_close.shift(1)
        prev_day_close = df["day"].map(prev_day_map)
        feat["vs_prev_close"] = np.log(close_p.clip(lower=_EPS) / prev_day_close.astype(float).clip(lower=_EPS)).fillna(
            feat["intraday_ret"]
        )

        cum_hi = high_p.groupby(df["day"]).cummax()
        cum_lo = low_p.groupby(df["day"]).cummin()
        feat["intraday_pos"] = (close_p - cum_lo) / (cum_hi - cum_lo + _EPS)

        prog, is_first, is_last = _a_share_bar_progress(df["hhmm"])
        # 严格用前一行 day 是否变化判断首根（100% 因果，不看未来）
        bar_first_flag = (df["day"] != df["day"].shift(1)).astype(np.float32).to_numpy()
        feat["bar_pos_in_day"] = prog
        feat["is_first_bar"] = bar_first_flag
        feat["is_last_bar"] = is_last
    else:
        feat["vwap_dev"] = feat["close_pos"] - 0.5
        feat["intraday_ret"] = feat["body_ratio"]
        feat["vs_prev_close"] = feat["log_ret_1"]
        feat["intraday_pos"] = feat["close_pos"]
        feat["bar_pos_in_day"] = 1.0
        feat["is_first_bar"] = 0.0
        feat["is_last_bar"] = 1.0

    # 8. 因果日线上下文（分钟/小时线仅使用前一完整交易日 shift(1) 信息）
    if is_intraday and daily_stock_df is not None and not daily_stock_df.empty:
        ctx_tbl = _compute_daily_context_table(daily_stock_df)
        merged_ctx = df[["day"]].merge(ctx_tbl, on="day", how="left")
        for col in ("d_bias_ma20", "d_rsi_14", "d_rvol_20", "d_turn_ratio", "d_pe_zscore", "d_pb_zscore"):
            feat[col] = merged_ctx[col].ffill().fillna(0.0).to_numpy()
    elif not is_intraday:
        turn = pd.to_numeric(df["turn"], errors="coerce") if "turn" in df.columns else pd.Series(np.nan, index=df.index)
        pe = pd.to_numeric(df["pe_ttm"], errors="coerce") if "pe_ttm" in df.columns else pd.Series(np.nan, index=df.index)
        pb = pd.to_numeric(df["pb_mrq"], errors="coerce") if "pb_mrq" in df.columns else pd.Series(np.nan, index=df.index)
        feat["d_bias_ma20"] = feat["bias_ma20"]
        feat["d_rsi_14"] = feat["rsi_14"]
        feat["d_rvol_20"] = feat["rvol_20"]
        turn_clean = turn.replace([np.inf, -np.inf], np.nan)
        if turn_clean.notna().sum() > 20 and (turn_clean.fillna(0) > 0).sum() > 20:
            t_ma20 = turn_clean.rolling(20, min_periods=5).mean()
            feat["d_turn_ratio"] = np.log(turn_clean.clip(lower=1e-4) / t_ma20.clip(lower=1e-4)).fillna(0.0)
        else:
            feat["d_turn_ratio"] = feat["vol_ratio_20"]
        pe_v = pe.where((pe.notna()) & (pe > -200) & (pe < 500), np.nan)
        pb_v = pb.where((pb.notna()) & (pb > -50) & (pb < 100), np.nan)
        feat["d_pe_zscore"] = _rolling_zscore(pe_v, 60) if pe_v.notna().sum() > 20 else 0.0
        feat["d_pb_zscore"] = _rolling_zscore(pb_v, 60) if pb_v.notna().sum() > 20 else 0.0
    else:
        for col in ("d_bias_ma20", "d_rsi_14", "d_rvol_20", "d_turn_ratio", "d_pe_zscore", "d_pb_zscore"):
            feat[col] = 0.0

    # 9. 先填默认中性值，日线模式下若有 market_df 则直接计算相对大盘 Alpha；截面与板块特征由 add_cross_sectional_features 填充
    for col in (
        "cs_rank_ret_1",
        "cs_rank_ret_5",
        "cs_rank_vol",
        "cs_rank_rsi",
        "cs_rank_vwap",
        "sector_excess_ret_1",
        "sector_excess_ret_5",
        "excess_ret_1",
        "excess_ret_5",
        "excess_ret_20",
        "rel_vol_mkt",
    ):
        feat[col] = 0.0
    feat["beta_20"] = 1.0

    if not is_intraday and market_df is not None and not market_df.empty:
        mdf = market_df[["date", "close"]].copy()
        mdf["date"] = pd.to_datetime(mdf["date"]).dt.strftime("%Y-%m-%d")
        mdf = mdf.sort_values("date").drop_duplicates(subset=["date"], keep="last")
        m_log = np.log(mdf["close"].astype(float).clip(lower=_EPS))
        mdf["mkt_ret_1"] = m_log - m_log.shift(1)
        mdf["mkt_ret_5"] = m_log - m_log.shift(5)
        mdf["mkt_ret_20"] = m_log - m_log.shift(20)
        mdf["mkt_rvol_20"] = mdf["mkt_ret_1"].rolling(20, min_periods=10).std()
        merged = feat[["date"]].merge(
            mdf[["date", "mkt_ret_1", "mkt_ret_5", "mkt_ret_20", "mkt_rvol_20"]],
            on="date",
            how="left",
        )
        m1 = pd.Series(merged["mkt_ret_1"].ffill().fillna(0.0).to_numpy(), index=feat.index)
        m5 = pd.Series(merged["mkt_ret_5"].ffill().fillna(0.0).to_numpy(), index=feat.index)
        m20 = pd.Series(merged["mkt_ret_20"].ffill().fillna(0.0).to_numpy(), index=feat.index)
        mrvol = pd.Series(merged["mkt_rvol_20"].ffill().fillna(0.0).to_numpy(), index=feat.index)
        feat["excess_ret_1"] = feat["log_ret_1"] - m1
        feat["excess_ret_5"] = feat["log_ret_5"] - m5
        feat["excess_ret_20"] = feat["log_ret_20"] - m20
        feat["rel_vol_mkt"] = np.log(feat["rvol_20"].fillna(0.0).clip(lower=1e-5) / mrvol.clip(lower=1e-5))
        cov = feat["log_ret_1"].rolling(20, min_periods=10).cov(m1)
        var = m1.rolling(20, min_periods=10).var()
        feat["beta_20"] = (cov / (var + _EPS)).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(-3.0, 5.0)
    else:
        feat["excess_ret_1"] = feat["log_ret_1"]
        feat["excess_ret_5"] = feat["log_ret_5"]
        feat["excess_ret_20"] = feat["log_ret_20"]

    # 日内聚合特征仅在显式调用 compute_intraday_to_daily_factors 时使用；默认 63 维全量 5 年同分布无协变量偏移
    if len(feat) > warmup_bars:
        feat = feat.iloc[warmup_bars:].reset_index(drop=True)

    for col in FEATURE_COLUMNS:
        vals = pd.to_numeric(feat[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        feat[col] = vals.astype(np.float32)

    return feat[["date", "close"] + FEATURE_COLUMNS]


def add_cross_sectional_features(
    feat_map: dict[str, pd.DataFrame],
    timeframe: str = "1d",
) -> dict[str, pd.DataFrame]:
    """严格仅在同一时间戳 t 上计算横截面排名、板块超额收益与市场相对 Alpha（零未来泄露）。"""
    if len(feat_map) < 2:
        return feat_map

    tf = normalize_timeframe(timeframe)
    is_intraday = tf != "1d"
    syms = sorted(feat_map.keys())

    def _pivot(col: str) -> pd.DataFrame:
        series_map = {s: feat_map[s].set_index("date")[col] for s in syms}
        return pd.DataFrame(series_map)

    p_ret1 = _pivot("log_ret_1")
    p_ret5 = _pivot("log_ret_5")
    p_ret20 = _pivot("log_ret_20")
    p_vol = _pivot("tod_vol_ratio" if is_intraday else "vol_ratio_20")
    p_rsi = _pivot("rsi_14")
    p_vwap = _pivot("vwap_dev")
    p_rvol20 = _pivot("rvol_20")

    # 横截面百分位排名（[-0.5, 0.5]），严格逐行（同刻 t）计算
    r_ret1 = p_ret1.rank(axis=1, pct=True) - 0.5
    r_ret5 = p_ret5.rank(axis=1, pct=True) - 0.5
    r_vol = p_vol.rank(axis=1, pct=True) - 0.5
    r_rsi = p_rsi.rank(axis=1, pct=True) - 0.5
    r_vwap = p_vwap.rank(axis=1, pct=True) - 0.5

    # 板块等权均值
    sector_groups: dict[str, list[str]] = {}
    for s in syms:
        sector_groups.setdefault(get_sector(s), []).append(s)

    sec_m1: dict[str, pd.Series] = {sec: p_ret1[cols].mean(axis=1) for sec, cols in sector_groups.items()}
    sec_m5: dict[str, pd.Series] = {sec: p_ret5[cols].mean(axis=1) for sec, cols in sector_groups.items()}

    # 分钟/小时线以股票池同刻等权均值作为大盘代理（严格因果）
    if is_intraday:
        mkt_m1 = p_ret1.mean(axis=1)
        mkt_m5 = p_ret5.mean(axis=1)
        mkt_m20 = p_ret20.mean(axis=1)
        mkt_rv = p_rvol20.mean(axis=1).clip(lower=1e-5)

    out_map: dict[str, pd.DataFrame] = {}
    for s in syms:
        fdf = feat_map[s].copy()
        idx = fdf["date"]
        sec = get_sector(s)
        fdf["cs_rank_ret_1"] = idx.map(r_ret1[s]).fillna(0.0).astype(np.float32)
        fdf["cs_rank_ret_5"] = idx.map(r_ret5[s]).fillna(0.0).astype(np.float32)
        fdf["cs_rank_vol"] = idx.map(r_vol[s]).fillna(0.0).astype(np.float32)
        fdf["cs_rank_rsi"] = idx.map(r_rsi[s]).fillna(0.0).astype(np.float32)
        fdf["cs_rank_vwap"] = idx.map(r_vwap[s]).fillna(0.0).astype(np.float32)
        fdf["sector_excess_ret_1"] = (fdf["log_ret_1"] - idx.map(sec_m1[sec]).fillna(0.0)).astype(np.float32)
        fdf["sector_excess_ret_5"] = (fdf["log_ret_5"] - idx.map(sec_m5[sec]).fillna(0.0)).astype(np.float32)

        if is_intraday:
            m1_s = pd.Series(idx.map(mkt_m1).fillna(0.0).to_numpy(), index=fdf.index)
            m5_s = pd.Series(idx.map(mkt_m5).fillna(0.0).to_numpy(), index=fdf.index)
            m20_s = pd.Series(idx.map(mkt_m20).fillna(0.0).to_numpy(), index=fdf.index)
            mr_s = pd.Series(idx.map(mkt_rv).fillna(1e-5).to_numpy(), index=fdf.index)
            fdf["excess_ret_1"] = (fdf["log_ret_1"] - m1_s).astype(np.float32)
            fdf["excess_ret_5"] = (fdf["log_ret_5"] - m5_s).astype(np.float32)
            fdf["excess_ret_20"] = (fdf["log_ret_20"] - m20_s).astype(np.float32)
            fdf["rel_vol_mkt"] = np.log(fdf["rvol_20"].clip(lower=1e-5) / mr_s).astype(np.float32)
            cov = fdf["log_ret_1"].rolling(20, min_periods=10).cov(m1_s)
            var = m1_s.rolling(20, min_periods=10).var()
            fdf["beta_20"] = (cov / (var + _EPS)).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(-3.0, 5.0).astype(np.float32)

        for col in FEATURE_COLUMNS:
            fdf[col] = pd.to_numeric(fdf[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
        out_map[s] = fdf
    return out_map
