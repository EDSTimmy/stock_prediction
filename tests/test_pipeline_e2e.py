"""端到端多周期数据管理、6+1 训练、模型管理与精确交易时段预测测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab.config import load_config
from quant_lab.data import MarketDataFetcher
from quant_lab.inference import QuantPredictor, next_trading_dates
from quant_lab.training import QuantTrainer, delete_model_run, list_model_runs


def _synthetic_ohlcv(seed: int, n_days: int = 240, base: float = 50.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days).strftime("%Y-%m-%d")
    rets = rng.normal(0.0004, 0.018, size=n_days)
    close = base * np.exp(np.cumsum(rets))
    open_p = close * (1.0 + rng.normal(0, 0.004, size=n_days))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0, 0.006, size=n_days)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0, 0.006, size=n_days)))
    vol = rng.uniform(1e6, 4e6, size=n_days)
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
            "turn": rng.uniform(0.5, 2.5, size=n_days),
            "pe_ttm": rng.uniform(10, 35, size=n_days),
            "pb_mrq": rng.uniform(1, 5, size=n_days),
        }
    )


def test_next_trading_dates_daily_and_intraday() -> None:
    # 日线跳过周末（2026-12-25 周五）
    assert next_trading_dates("2026-12-25", 3, timeframe="1d") == ["2026-12-28", "2026-12-29", "2026-12-30"]
    # 60m 跳过午休与周末
    assert next_trading_dates("2026-12-25 11:30", 4, timeframe="60m") == [
        "2026-12-25 14:00",
        "2026-12-25 15:00",
        "2026-12-28 10:30",
        "2026-12-28 11:30",
    ]
    # 30m 跨午休
    assert next_trading_dates("2026-12-25 11:00", 3, timeframe="30m") == [
        "2026-12-25 11:30",
        "2026-12-25 13:30",
        "2026-12-25 14:00",
    ]


def test_e2e_train_predict_and_cleanup(tmp_path: Path) -> None:
    import torch

    torch.set_num_threads(2)
    cfg = load_config(root_dir=tmp_path)
    fetcher = MarketDataFetcher(cfg)
    fetcher.catalog.bulk_update(
        [
            {"code": "600519", "name": "贵州茅台", "market": "sh"},
            {"code": "000001", "name": "平安银行", "market": "sz"},
        ]
    )
    assert fetcher.catalog.search("平安")[0]["code"] == "000001"

    _synthetic_ohlcv(1, 240, 3800.0).to_csv(fetcher.index_csv_path, index=False)
    _synthetic_ohlcv(11, 240, 1500.0).to_csv(fetcher.stock_csv_path("600519", "1d"), index=False)
    _synthetic_ohlcv(22, 240, 12.0).to_csv(fetcher.stock_csv_path("000001", "1d"), index=False)

    assert len(fetcher.list_local_stocks("1d")) == 2
    kline = fetcher.get_kline_with_ma("600519", limit=60, timeframe="1d")
    assert len(kline["bars"]) == 60

    cfg.features.warmup_bars = 40
    cfg.models["lightgbm"] = {"n_estimators": 20, "learning_rate": 0.05, "max_depth": 4, "num_leaves": 15, "min_child_samples": 10, "early_stopping_rounds": 10}
    cfg.models["xgboost"] = {"n_estimators": 20, "learning_rate": 0.05, "max_depth": 4, "min_child_weight": 5, "early_stopping_rounds": 10}
    cfg.models["catboost"] = {"iterations": 25, "learning_rate": 0.06, "depth": 4, "early_stopping_rounds": 10}
    cfg.models["patchtst"] = {"d_model": 32, "nhead": 4, "num_layers": 1, "dropout": 0.1}
    cfg.models["itransformer"] = {"d_model": 32, "nhead": 4, "num_layers": 1, "dropout": 0.1}
    cfg.models["bigru_attn"] = {"hidden_size": 32, "num_layers": 1, "nhead": 4, "dropout": 0.1}

    trainer = QuantTrainer(cfg)
    manifests = trainer.run_training(
        model_types=["patchtst", "itransformer", "bigru_attn", "lightgbm", "xgboost", "catboost", "ensemble"],
        timeframe="1d",
        scope="multi",
        seq_len=24,
        horizon=2,
        epochs=2,
        batch_size=32,
        lr=0.002,
        use_gpu=False,
    )
    assert len(manifests) == 7
    listed = list_model_runs(cfg.paths.models_dir, timeframe="1d")
    assert len(listed) == 7

    predictor = QuantPredictor(cfg)
    res = predictor.predict_stock("600519", history_days=40, timeframe="1d")
    assert res["symbol"] == "600519"
    assert len(res["models"]) == 7
    assert len(res["models"][0]["future"]) == 2

    for m in listed:
        assert delete_model_run(cfg.paths.models_dir, m["run_id"])
    assert fetcher.delete_stock("000001", "1d") is True
