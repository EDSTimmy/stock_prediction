"""严格因果零未来数据泄露（Zero Look-ahead Leakage）自动化审计测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_lab.features import FEATURE_COLUMNS, add_cross_sectional_features, compute_features


def _make_intraday_df(seed: int, days: int = 35, bars_per_day: int = 4, base: float = 50.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    bdays = pd.bdate_range("2025-01-02", periods=days).strftime("%Y-%m-%d")
    times = ["10:30", "11:30", "14:00", "15:00"][:bars_per_day]
    dates = [f"{d} {t}" for d in bdays for t in times]
    n = len(dates)
    rets = rng.normal(0.0002, 0.01, size=n)
    close = base * np.exp(np.cumsum(rets))
    open_p = close * (1.0 + rng.normal(0, 0.003, size=n))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0, 0.004, size=n)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0, 0.004, size=n)))
    vol = rng.uniform(1e5, 8e5, size=n)
    return pd.DataFrame(
        {
            "date": dates,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "amount": close * vol,
            "pct_chg": np.r_[0.0, np.diff(close) / close[:-1] * 100.0],
        }
    )


def _make_daily_df(seed: int, days: int = 90, base: float = 50.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-10-01", periods=days).strftime("%Y-%m-%d")
    rets = rng.normal(0.0003, 0.015, size=days)
    close = base * np.exp(np.cumsum(rets))
    vol = rng.uniform(1e6, 5e6, size=days)
    return pd.DataFrame(
        {
            "date": dates,
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": vol,
            "amount": close * vol,
            "pct_chg": np.r_[0.0, np.diff(close) / close[:-1] * 100.0],
            "turn": rng.uniform(0.5, 3.0, size=days),
            "pe_ttm": rng.uniform(12, 35, size=days),
            "pb_mrq": rng.uniform(1.5, 6.0, size=days),
        }
    )


def test_intraday_zero_lookahead_leakage() -> None:
    """篡改 t0+1 以后的所有行情（价格/成交量 × 3），断言 t0 及以前的全部 63 维特征变化严格为 0。"""
    s1_raw = _make_intraday_df(1, days=35, base=100.0)
    s2_raw = _make_intraday_df(2, days=35, base=20.0)
    d1_raw = _make_daily_df(11, days=120, base=100.0)
    d2_raw = _make_daily_df(22, days=120, base=20.0)

    # 切分点 t0（选第 28 天 11:30）
    cut_ts = s1_raw["date"].iloc[110]

    def _run(s1: pd.DataFrame, s2: pd.DataFrame, d1: pd.DataFrame, d2: pd.DataFrame):
        fm = {
            "600519": compute_features(s1, warmup_bars=20, timeframe="60m", daily_stock_df=d1),
            "000001": compute_features(s2, warmup_bars=20, timeframe="60m", daily_stock_df=d2),
        }
        return add_cross_sectional_features(fm, timeframe="60m")

    base_fm = _run(s1_raw, s2_raw, d1_raw, d2_raw)

    # 极端篡改未来分钟行情 & 当日/未来日线
    s1_mod = s1_raw.copy()
    s2_mod = s2_raw.copy()
    m_fut = s1_mod["date"] > cut_ts
    for col in ("open", "high", "low", "close", "volume", "amount"):
        s1_mod.loc[m_fut, col] *= 3.0
        s2_mod.loc[m_fut, col] *= 0.3

    cut_day = cut_ts[:10]
    d1_mod = d1_raw.copy()
    d2_mod = d2_raw.copy()
    # 当日日线也被篡改（必须因为 shift(1) 而完全不影响 <= cut_ts！）
    m_d = d1_mod["date"] >= cut_day
    for col in ("open", "high", "low", "close", "volume", "amount", "turn", "pe_ttm", "pb_mrq"):
        d1_mod.loc[m_d, col] *= 4.0
        d2_mod.loc[m_d, col] *= 0.25

    mod_fm = _run(s1_mod, s2_mod, d1_mod, d2_mod)

    for sym in ("600519", "000001"):
        b = base_fm[sym]
        m = mod_fm[sym]
        b_pre = b[b["date"] <= cut_ts].reset_index(drop=True)
        m_pre = m[m["date"] <= cut_ts].reset_index(drop=True)
        assert len(b_pre) > 10
        for col in FEATURE_COLUMNS:
            diff = np.max(np.abs(b_pre[col].to_numpy() - m_pre[col].to_numpy()))
            assert diff == 0.0, f"检测到未来数据泄露！股票={sym} 特征={col} 最大差异={diff}"


def test_intraday_to_daily_zero_leakage() -> None:
    """直接审计日内微结构聚合函数：篡改 cut_day 之后的 30m 行情，断言 <= cut_day 全部聚合因子差异为 0。"""
    from quant_lab.features import compute_intraday_to_daily_factors

    id_raw = _make_intraday_df(201, days=40, bars_per_day=4, base=80.0)
    days = sorted(set(id_raw["date"].str[:10]))
    cut_day = days[25]

    base_agg = compute_intraday_to_daily_factors(id_raw)
    id_mod = id_raw.copy()
    for col in ("open", "high", "low", "close", "volume", "amount"):
        id_mod.loc[id_mod["date"].str[:10] > cut_day, col] *= 3.5
    mod_agg = compute_intraday_to_daily_factors(id_mod)

    b_pre = base_agg[base_agg["day"] <= cut_day].reset_index(drop=True)
    m_pre = mod_agg[mod_agg["day"] <= cut_day].reset_index(drop=True)
    for col in b_pre.columns:
        if col == "day":
            continue
        assert np.max(np.abs(b_pre[col].to_numpy() - m_pre[col].to_numpy())) == 0.0, f"{col} 泄露！"
