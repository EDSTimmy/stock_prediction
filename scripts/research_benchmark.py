#!/usr/bin/env python3
"""科学多周期基准对照实验脚本（零泄露严格时间切分）。

在 `1d / 60m / 30m / 15m` 四个周期上分别评估：
- `MAPE (%)` 与同测试集 `Naive MAPE (%)` 及 `MAPE Skill (%)`
- 全样本方向准确率 `DA (%)`
- 高置信度 `Top-30% DA (%)` / `Top-20% DA (%)`
- `Pearson IC` / `RankIC` / `多股预测相关度`
输出结果写入 `docs/research_benchmark.json`。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quant_lab.config import load_config  # noqa: E402
from quant_lab.data import MarketDataFetcher  # noqa: E402
from quant_lab.features import build_dataset, build_tabular_features  # noqa: E402
from quant_lab.models import LightGBMForecaster, XGBoostForecaster  # noqa: E402
from quant_lab.training.metrics import compute_metrics, compute_prediction_diversity  # noqa: E402


def run_benchmark() -> None:
    cfg = load_config()
    fetcher = MarketDataFetcher(cfg)
    market_df = fetcher.load_market_index_df()
    daily_dfs = fetcher.load_all_local_dfs(timeframe="1d")

    experiments = [
        ("1d", 40, 1),
        ("1d", 40, 3),
        ("1d", 40, 5),
        ("60m", 48, 1),
        ("60m", 48, 2),
        ("60m", 48, 4),
        ("30m", 48, 1),
        ("30m", 48, 2),
        ("30m", 48, 4),
        ("15m", 48, 1),
        ("15m", 48, 2),
        ("15m", 48, 4),
    ]

    results = []
    for tf, seq_len, horizon in experiments:
        stock_dfs = fetcher.load_all_local_dfs(timeframe=tf)
        if len(stock_dfs) < 5:
            print(f"[跳过] {tf} 本地股票数不足 ({len(stock_dfs)})")
            continue

        t0 = time.time()
        ds = build_dataset(
            stock_dfs=stock_dfs,
            market_df=market_df,
            seq_len=seq_len,
            horizon=horizon,
            warmup_bars=60,
            train_ratio=0.72,
            val_ratio=0.14,
            timeframe=tf,
            daily_stock_dfs=daily_dfs if tf != "1d" else None,
        )
        tab = build_tabular_features(ds)

        lgb_m = LightGBMForecaster(
            horizon=horizon,
            n_estimators=500,
            learning_rate=0.03,
            max_depth=6,
            num_leaves=31,
            colsample_bytree=0.55,
            reg_alpha=1.5,
            reg_lambda=5.0,
            min_child_samples=60,
            early_stopping_rounds=40,
            seed=42,
        )
        lgb_m.fit(tab.X_train, ds.train.y_ret, ds.train.y_dir, tab.X_val, ds.val.y_ret, ds.val.y_dir, tab.feature_names)
        lp = lgb_m.predict(tab.X_test)
        lm = compute_metrics(lp["pred_return"], ds.test.y_ret, ds.test.base_close, lp["q10"], lp["q90"], lp["up_prob"])
        ld = compute_prediction_diversity(lp["pred_return"], ds.test.dates, ds.test.symbols)

        xgb_m = XGBoostForecaster(
            horizon=horizon,
            n_estimators=500,
            learning_rate=0.03,
            max_depth=5,
            colsample_bytree=0.55,
            reg_alpha=1.5,
            reg_lambda=5.0,
            min_child_weight=25,
            early_stopping_rounds=40,
            seed=42,
            use_gpu=True,
        )
        xgb_m.fit(tab.X_train, ds.train.y_ret, ds.train.y_dir, tab.X_val, ds.val.y_ret, ds.val.y_dir, tab.feature_names)
        xp = xgb_m.predict(tab.X_test)
        xm = compute_metrics(xp["pred_return"], ds.test.y_ret, ds.test.base_close, xp["q10"], xp["q90"], xp["up_prob"])
        xd = compute_prediction_diversity(xp["pred_return"], ds.test.dates, ds.test.symbols)

        # 简单等权平均参考
        bp_ret = 0.5 * (lp["pred_return"] + xp["pred_return"])
        bp_prob = 0.5 * (lp["up_prob"] + xp["up_prob"])
        bm = compute_metrics(bp_ret, ds.test.y_ret, ds.test.base_close, up_prob=bp_prob)
        bd = compute_prediction_diversity(bp_ret, ds.test.dates, ds.test.symbols)

        elapsed = round(time.time() - t0, 1)
        row = {
            "timeframe": tf,
            "seq_len": seq_len,
            "horizon": horizon,
            "train_n": int(len(ds.train.X)),
            "val_n": int(len(ds.val.X)),
            "test_n": int(len(ds.test.X)),
            "elapsed_sec": elapsed,
            "naive_mape": bm["naive_mape"],
            "lgb": {**lm, "corr": ld["mean_pairwise_corr"]},
            "xgb": {**xm, "corr": xd["mean_pairwise_corr"]},
            "blend": {**bm, "corr": bd["mean_pairwise_corr"]},
        }
        results.append(row)
        print(
            f"[{tf:>3} L={seq_len} H={horizon}] (n_te={len(ds.test.X):>6}, {elapsed:>5.1f}s) | "
            f"Naive={bm['naive_mape']:.3f}% | "
            f"Blend MAPE={bm['mape']:.3f}% (Skill {bm['mape_skill_pct']:+.2f}%) | "
            f"DA={bm['dir_acc_mean']:.2f}% (1d={bm['dir_acc_1d']:.2f}%, Top30={bm['high_conf_da_30']:.2f}%, Top20={bm['high_conf_da_20']:.2f}%) | "
            f"IC={bm['ic']:.4f} RankIC={bm['rank_ic']:.4f} | corr={bd['mean_pairwise_corr']:.3f}",
            flush=True,
        )

    out_path = ROOT / "docs" / "research_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n基准结果已保存: {out_path}")


if __name__ == "__main__":
    run_benchmark()
