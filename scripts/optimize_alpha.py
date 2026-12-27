#!/usr/bin/env python3
"""低内存版科研消融与多折 Walk-Forward 扣费滑点净收益验证脚本（严格零泄露，严控 VmRSS < 2.5GB）。"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quant_lab.config import load_config  # noqa: E402
from quant_lab.data import MarketDataFetcher  # noqa: E402
from quant_lab.features.dataset import (  # noqa: E402
    _build_dataset_from_feat_map,
    build_dataset,
    build_tabular_features,
    prepare_feature_map,
)
from quant_lab.models import CatBoostForecaster, LightGBMForecaster, XGBoostForecaster  # noqa: E402
from quant_lab.training.backtest import (  # noqa: E402
    StrategyParams,
    evaluate_net_return_strategy,
    tune_strategy_params_on_val,
)
from quant_lab.training.metrics import compute_metrics, compute_prediction_diversity  # noqa: E402
from quant_lab.training.trainer import log_memory_usage  # noqa: E402


def _cs_demean(y: np.ndarray, dates: np.ndarray) -> np.ndarray:
    out = y.copy()
    for d in np.unique(dates):
        m = dates == d
        out[m] = y[m] - y[m].mean(axis=0, keepdims=True)
    return out


def _eval_config(
    name: str,
    stock_dfs: dict,
    market_df,
    intraday_dfs: dict | None,
    seq_len: int,
    horizon: int,
    use_alpha_target: bool = False,
) -> dict:
    t0 = time.time()
    ds = build_dataset(
        stock_dfs=stock_dfs, market_df=market_df, seq_len=seq_len, horizon=horizon,
        warmup_bars=60, train_ratio=0.72, val_ratio=0.14, timeframe="1d", intraday_stock_dfs=intraday_dfs,
    )
    tab = build_tabular_features(ds)

    lgb = LightGBMForecaster(
        horizon=horizon, n_estimators=500, learning_rate=0.025, max_depth=6, num_leaves=31,
        colsample_bytree=0.55, reg_alpha=1.5, reg_lambda=5.0, min_child_samples=60, early_stopping_rounds=40, seed=42, n_jobs=8,
    )
    lgb.fit(tab.X_train, ds.train.y_ret, ds.train.y_dir, tab.X_val, ds.val.y_ret, ds.val.y_dir, tab.feature_names)
    lv, lt = lgb.predict(tab.X_val), lgb.predict(tab.X_test)
    del lgb
    gc.collect()

    xgb = XGBoostForecaster(
        horizon=horizon, n_estimators=500, learning_rate=0.025, max_depth=5,
        colsample_bytree=0.55, reg_alpha=1.5, reg_lambda=5.0, min_child_weight=25, early_stopping_rounds=40, seed=42, use_gpu=True, n_jobs=8,
    )
    xgb.fit(tab.X_train, ds.train.y_ret, ds.train.y_dir, tab.X_val, ds.val.y_ret, ds.val.y_dir, tab.feature_names)
    xv, xt = xgb.predict(tab.X_val), xgb.predict(tab.X_test)
    del xgb
    gc.collect()
    torch.cuda.empty_cache()

    cb = CatBoostForecaster(horizon=horizon, iterations=500, learning_rate=0.03, depth=6, early_stopping_rounds=40, seed=42, thread_count=8)
    cb.fit(tab.X_train, ds.train.y_ret, ds.train.y_dir, tab.X_val, ds.val.y_ret, ds.val.y_dir, tab.feature_names)
    cv, ct = cb.predict(tab.X_val), cb.predict(tab.X_test)
    del cb
    gc.collect()

    val_ret = (lv["pred_return"] + xv["pred_return"] + cv["pred_return"]) / 3.0
    test_ret = (lt["pred_return"] + xt["pred_return"] + ct["pred_return"]) / 3.0
    val_prob = (lv["up_prob"] + xv["up_prob"] + cv["up_prob"]) / 3.0
    test_prob = (lt["up_prob"] + xt["up_prob"] + ct["up_prob"]) / 3.0
    val_lo = (lv["q10"] + xv["q10"] + cv["q10"]) / 3.0
    val_hi = (lv["q90"] + xv["q90"] + cv["q90"]) / 3.0
    test_lo = (lt["q10"] + xt["q10"] + ct["q10"]) / 3.0
    test_hi = (lt["q90"] + xt["q90"] + ct["q90"]) / 3.0

    sort_val_sig, sort_test_sig = val_ret, test_ret
    if use_alpha_target:
        ya_tr = _cs_demean(ds.train.y_ret, ds.train.dates)
        ya_va = _cs_demean(ds.val.y_ret, ds.val.dates)
        alpha_m = LightGBMForecaster(
            horizon=horizon, n_estimators=450, learning_rate=0.025, max_depth=5, num_leaves=23,
            colsample_bytree=0.5, reg_alpha=2.0, reg_lambda=8.0, min_child_samples=80, early_stopping_rounds=40, seed=99, n_jobs=8,
        )
        alpha_m.fit(tab.X_train, ya_tr, ds.train.y_dir, tab.X_val, ya_va, ds.val.y_dir, tab.feature_names)
        av = alpha_m.predict(tab.X_val)["pred_return"]
        at = alpha_m.predict(tab.X_test)["pred_return"]
        sort_val_sig = 0.5 * val_ret + 0.5 * av
        sort_test_sig = 0.5 * test_ret + 0.5 * at
        del alpha_m

    del tab
    gc.collect()

    m_test = compute_metrics(test_ret, ds.test.y_ret, ds.test.base_close, test_lo, test_hi, test_prob)
    div = compute_prediction_diversity(test_ret, ds.test.dates, ds.test.symbols)

    sp = tune_strategy_params_on_val(
        ds.val.dates, ds.val.symbols, sort_val_sig, ds.val.y_ret[:, 0], val_prob, val_lo, val_hi, market_df=market_df
    )
    bt_test = evaluate_net_return_strategy(
        ds.test.dates, ds.test.symbols, sort_test_sig, ds.test.y_ret[:, 0], test_prob, test_lo, test_hi, market_df=market_df, params=sp
    )
    rss, avail = log_memory_usage(name)
    elapsed = round(time.time() - t0, 1)
    row = {
        "name": name, "seq_len": seq_len, "horizon": horizon,
        "use_intraday": intraday_dfs is not None, "use_alpha_target": use_alpha_target,
        "symbols": len(ds.symbols), "test_start": ds.test_start_date, "elapsed_sec": elapsed,
        "rss_gb": round(rss, 2), "metrics": m_test, "diversity": div,
        "net_backtest": {k: v for k, v in bt_test.items() if k != "equity_curve"},
    }
    print(
        f"[{name:<26}] MAPE={m_test['mape']:.3f}% (Skill {m_test['mape_skill_pct']:+.2f}%) | "
        f"DA={m_test['dir_acc_mean']:.2f}% (Top30={m_test['high_conf_da_30']:.2f}%, Top20={m_test['high_conf_da_20']:.2f}%) | "
        f"IC={m_test['ic']:.4f} RankIC={m_test['rank_ic']:.4f} | "
        f"Net={bt_test['net_return_pct']:+.2f}% (Ann {bt_test['annualized_net_return_pct']:+.1f}%, Bench {bt_test['benchmark_return_pct']:+.2f}%, "
        f"Alpha {bt_test['excess_net_return_pct']:+.2f}%, Sharpe={bt_test['net_sharpe']:.2f}, MDD={bt_test['max_drawdown_pct']:.1f}%, "
        f"Cost={bt_test['total_cost_pct']:.2f}%) | RSS={rss:.2f}GB {elapsed}s",
        flush=True,
    )
    del ds
    gc.collect()
    return row


def run_walk_forward(stock_dfs: dict, market_df, intraday_dfs: dict | None, horizon: int = 5, seq_len: int = 40) -> list[dict]:
    """低内存 3 折时间滚动 Walk-Forward（复用 feat_map，绝不预拼 X_all/Xt_all）。"""
    feat_map = prepare_feature_map(
        stock_dfs=stock_dfs, market_df=market_df, seq_len=seq_len, horizon=horizon,
        warmup_bars=60, timeframe="1d", intraday_stock_dfs=intraday_dfs,
    )
    uniq_d = sorted({str(d) for fdf in feat_map.values() for d in fdf["date"]})
    n_d = len(uniq_d)
    folds = [(0.50, 0.62, 0.74), (0.62, 0.74, 0.87), (0.74, 0.87, 1.00)]
    out = []

    for fi, (tr_f, va_f, te_f) in enumerate(folds, 1):
        tr_end = uniq_d[int(n_d * tr_f) - horizon]
        va_start = uniq_d[int(n_d * tr_f)]
        va_end = uniq_d[int(n_d * va_f) - horizon]
        te_start = uniq_d[int(n_d * va_f)]
        te_end = uniq_d[min(n_d - 1, int(n_d * te_f) - 1)]

        ds = _build_dataset_from_feat_map(
            feat_map, seq_len=seq_len, horizon=horizon, train_ratio=0.7, val_ratio=0.15, clip_value=8.0,
            explicit_splits=(tr_end, va_start, va_end, te_start, te_end),
        )
        tab = build_tabular_features(ds)

        lgb = LightGBMForecaster(
            horizon=horizon, n_estimators=450, learning_rate=0.025, max_depth=6, num_leaves=31,
            colsample_bytree=0.55, reg_alpha=1.5, reg_lambda=5.0, min_child_samples=60, early_stopping_rounds=40, seed=42 + fi, n_jobs=8,
        )
        lgb.fit(tab.X_train, ds.train.y_ret, ds.train.y_dir, tab.X_val, ds.val.y_ret, ds.val.y_dir, tab.feature_names)
        lp = lgb.predict(tab.X_test)
        del lgb
        gc.collect()

        xgb = XGBoostForecaster(
            horizon=horizon, n_estimators=450, learning_rate=0.025, max_depth=5,
            colsample_bytree=0.55, reg_alpha=1.5, reg_lambda=5.0, min_child_weight=25, early_stopping_rounds=40, seed=42 + fi, use_gpu=True, n_jobs=8,
        )
        xgb.fit(tab.X_train, ds.train.y_ret, ds.train.y_dir, tab.X_val, ds.val.y_ret, ds.val.y_dir, tab.feature_names)
        xp = xgb.predict(tab.X_test)
        del xgb, tab
        gc.collect()
        torch.cuda.empty_cache()

        pr = 0.5 * (lp["pred_return"] + xp["pred_return"])
        pb = 0.5 * (lp["up_prob"] + xp["up_prob"])
        lo = 0.5 * (lp["q10"] + xp["q10"])
        hi = 0.5 * (lp["q90"] + xp["q90"])

        sp = StrategyParams(top_k=6, exit_rank=16, min_hold=4, min_entry_ret=0.002, use_regime_filter=True)
        bt = evaluate_net_return_strategy(ds.test.dates, ds.test.symbols, pr, ds.test.y_ret[:, 0], pb, lo, hi, market_df=market_df, params=sp)
        m = compute_metrics(pr, ds.test.y_ret, ds.test.base_close, lo, hi, pb)
        rss, _ = log_memory_usage(f"WF_fold_{fi}")
        rec = {
            "fold": fi, "period": f"{te_start} ~ {te_end}",
            "mape": m["mape"], "skill": m["mape_skill_pct"],
            "da": m["dir_acc_mean"], "top30_da": m["high_conf_da_30"],
            "ic": m["ic"], "rank_ic": m["rank_ic"],
            "net_ret_pct": bt["net_return_pct"], "bench_ret_pct": bt["benchmark_return_pct"],
            "excess_pct": bt["excess_net_return_pct"], "sharpe": bt["net_sharpe"],
            "mdd_pct": bt["max_drawdown_pct"], "cost_pct": bt["total_cost_pct"], "rss_gb": round(rss, 2),
        }
        out.append(rec)
        print(
            f"[WF Fold {fi}: {rec['period']}] MAPE={rec['mape']:.3f}% (Skill {rec['skill']:+.2f}%) | "
            f"DA={rec['da']:.2f}% Top30={rec['top30_da']:.2f}% IC={rec['ic']:.3f} | "
            f"Net={rec['net_ret_pct']:+.2f}% Bench={rec['bench_ret_pct']:+.2f}% Excess={rec['excess_pct']:+.2f}% "
            f"Sharpe={rec['sharpe']:.2f} MDD={rec['mdd_pct']:.1f}% Cost={rec['cost_pct']:.2f}% | RSS={rss:.2f}GB",
            flush=True,
        )
        del ds
        gc.collect()

    del feat_map
    gc.collect()
    return out


def main() -> None:
    cfg = load_config()
    fetcher = MarketDataFetcher(cfg)
    market_df = fetcher.load_market_index_df()
    stock_dfs = fetcher.load_all_local_dfs(timeframe="1d")
    id30 = fetcher.load_all_local_dfs(timeframe="30m")
    rss, avail = log_memory_usage("loaded_data")
    print(f"加载完成：{len(stock_dfs)} 只日线 + {len(id30)} 只 30m 日内微结构 | VmRSS={rss:.2f}GB Avail={avail:.2f}GB", flush=True)

    ablation = []
    ablation.append(_eval_config("1d_no_id_L40_H5", stock_dfs, market_df, None, seq_len=40, horizon=5, use_alpha_target=False))
    ablation.append(_eval_config("1d_with_30m_L40_H5", stock_dfs, market_df, id30, seq_len=40, horizon=5, use_alpha_target=False))
    ablation.append(_eval_config("1d_with_30m_L40_H5_alpha", stock_dfs, market_df, id30, seq_len=40, horizon=5, use_alpha_target=True))
    ablation.append(_eval_config("1d_with_30m_L40_H3_alpha", stock_dfs, market_df, id30, seq_len=40, horizon=3, use_alpha_target=True))
    ablation.append(_eval_config("1d_with_30m_L60_H5_alpha", stock_dfs, market_df, id30, seq_len=60, horizon=5, use_alpha_target=True))

    print("\n=== 3 折 Walk-Forward 跨行情稳健性检验（双边 0.20% 真实成本）===", flush=True)
    wf = run_walk_forward(stock_dfs, market_df, id30, horizon=5, seq_len=40)

    out_path = ROOT / "docs" / "alpha_optimization.json"
    out_path.write_text(json.dumps({"ablation": ablation, "walk_forward": wf}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n消融与 Walk-Forward 结果已保存: {out_path}", flush=True)


if __name__ == "__main__":
    main()
