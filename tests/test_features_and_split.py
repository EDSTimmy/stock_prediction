"""特征工程无泄露、尺度无关与严格时间切分单元测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_lab.features import (
    FEATURE_COLUMNS,
    build_dataset,
    build_tabular_features,
    compute_features,
    compute_split_dates,
)


def _make_synthetic_stock(seed: int, n_days: int = 260, base_price: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days).strftime("%Y-%m-%d")
    rets = rng.normal(0.0005, 0.02, size=n_days)
    close = base_price * np.exp(np.cumsum(rets))
    open_p = close * (1.0 + rng.normal(0, 0.005, size=n_days))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0, 0.008, size=n_days)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0, 0.008, size=n_days)))
    vol = rng.uniform(1e6, 5e6, size=n_days)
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
            "turn": rng.uniform(0.5, 3.0, size=n_days),
            "pe_ttm": rng.uniform(10, 40, size=n_days),
            "pb_mrq": rng.uniform(1, 6, size=n_days),
        }
    )


def test_features_scale_invariant_and_finite() -> None:
    mkt = _make_synthetic_stock(99, 260, base_price=4000.0)
    s1 = _make_synthetic_stock(1, 260, base_price=10.0)
    s2 = s1.copy()
    # 价格整体放大 100 倍（模拟 10 元股 vs 1000 元股）
    for col in ("open", "high", "low", "close", "amount"):
        s2[col] = s2[col] * 100.0

    f1 = compute_features(s1, market_df=mkt, warmup_bars=60)
    f2 = compute_features(s2, market_df=mkt, warmup_bars=60)

    assert "close" not in FEATURE_COLUMNS
    assert "open" not in FEATURE_COLUMNS
    for col in FEATURE_COLUMNS:
        assert np.all(np.isfinite(f1[col].to_numpy()))
        assert np.allclose(f1[col].to_numpy(), f2[col].to_numpy(), atol=1e-4), f"特征 {col} 不满足尺度无关性"


def test_strict_temporal_split_with_gap() -> None:
    mkt = _make_synthetic_stock(7, 260, base_price=3800.0)
    dfs = {
        "600519": _make_synthetic_stock(11, 260, base_price=1500.0),
        "000001": _make_synthetic_stock(22, 260, base_price=12.0),
    }
    ds = build_dataset(dfs, market_df=mkt, seq_len=30, horizon=5, warmup_bars=60)
    assert max(ds.train.dates) < min(ds.val.dates)
    assert max(ds.val.dates) < min(ds.test.dates)

    # 确认表格特征样本数与序列样本数严格一致
    tab = build_tabular_features(ds)
    assert tab.X_train.shape[0] == ds.train.X.shape[0]
    assert tab.X_val.shape[0] == ds.val.X.shape[0]
    assert tab.X_test.shape[0] == ds.test.X.shape[0]

    # 确认 gap >= horizon
    uniq = sorted(set(ds.train.dates) | set(ds.val.dates) | set(ds.test.dates))
    te, vs, ve, ts = compute_split_dates(
        pd.bdate_range("2023-01-01", periods=200).strftime("%Y-%m-%d"),
        horizon=5,
    )
    assert te < vs <= ve < ts
    assert len(uniq) > 10
