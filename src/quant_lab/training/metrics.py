"""量化模型核心评估指标（含 MAPE Skill vs Naive、高置信度 DA、IC/RankIC、PICP 与多股差异度）。"""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr


def _safe_corr(a: np.ndarray, b: np.ndarray, method: str = "pearson") -> float:
    if len(a) < 3 or np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return 0.0
    try:
        val = pearsonr(a, b)[0] if method == "pearson" else spearmanr(a, b)[0]
        return float(val) if np.isfinite(val) else 0.0
    except Exception:
        return 0.0


def _high_conf_accuracy(
    probs: np.ndarray,
    true_ret: np.ndarray,
    threshold: float = 0.5,
    top_frac: float = 0.30,
) -> float:
    """计算按 `|prob - threshold|` 排序后前 `top_frac` 高置信度样本的真实方向准确率（%）。"""
    nz = np.abs(true_ret) > 1e-6
    if nz.sum() < 10:
        return 50.0
    p = probs[nz]
    t = true_ret[nz] > 0.0
    conf = np.abs(p - threshold)
    k = max(5, int(len(conf) * top_frac))
    idx = np.argpartition(conf, -k)[-k:]
    pred_dir = p[idx] >= threshold
    return float(np.mean(pred_dir == t[idx]) * 100.0)


def compute_metrics(
    pred_ret: np.ndarray,
    true_ret: np.ndarray,
    base_close: np.ndarray,
    q10: np.ndarray | None = None,
    q90: np.ndarray | None = None,
    up_prob: np.ndarray | None = None,
    thresholds: list[float] | None = None,
) -> dict[str, float]:
    """计算完整的收益层面、价格层面、MAPE Skill 与高置信度方向准确率指标。"""
    pred_ret = np.asarray(pred_ret, dtype=np.float64)
    true_ret = np.asarray(true_ret, dtype=np.float64)
    base_close = np.asarray(base_close, dtype=np.float64).reshape(-1, 1)

    horizon = pred_ret.shape[1]
    pred_price = base_close * np.exp(pred_ret)
    true_price = base_close * np.exp(true_ret)

    err = pred_price - true_price
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mape = float(np.mean(np.abs(err) / np.clip(true_price, 1e-6, None)) * 100.0)

    # 朴素随机游走 MAPE（用于直接计算相对改善技能分）
    naive_err = base_close - true_price
    naive_mape = float(np.mean(np.abs(naive_err) / np.clip(true_price, 1e-6, None)) * 100.0)
    mape_skill_pct = ((naive_mape - mape) / max(naive_mape, 1e-9)) * 100.0

    ss_res_r = float(np.sum((pred_ret - true_ret) ** 2))
    ss_tot_r = float(np.sum((true_ret - np.mean(true_ret)) ** 2)) + 1e-12
    ret_r2 = 1.0 - ss_res_r / ss_tot_r

    ss_res_p = float(np.sum(err ** 2))
    ss_tot_p = float(np.sum((true_price - np.mean(true_price)) ** 2)) + 1e-12
    price_r2 = 1.0 - ss_res_p / ss_tot_p

    err_1d = pred_price[:, 0] - true_price[:, 0]
    rmse_1d = float(np.sqrt(np.mean(err_1d ** 2)))
    mape_1d = float(np.mean(np.abs(err_1d) / np.clip(true_price[:, 0], 1e-6, None)) * 100.0)

    err_h = pred_price[:, -1] - true_price[:, -1]
    rmse_h = float(np.sqrt(np.mean(err_h ** 2)))
    mape_h = float(np.mean(np.abs(err_h) / np.clip(true_price[:, -1], 1e-6, None)) * 100.0)

    true_dir = true_ret > 0.0
    th_arr = np.full(horizon, 0.5, dtype=np.float64)
    if thresholds and len(thresholds) == horizon:
        th_arr = np.asarray(thresholds, dtype=np.float64)

    if up_prob is not None:
        prob_arr = np.asarray(up_prob, dtype=np.float64)
        pred_dir = prob_arr >= th_arr.reshape(1, -1)
        hc30_list = [_high_conf_accuracy(prob_arr[:, h], true_ret[:, h], float(th_arr[h]), 0.30) for h in range(horizon)]
        hc20_list = [_high_conf_accuracy(prob_arr[:, h], true_ret[:, h], float(th_arr[h]), 0.20) for h in range(horizon)]
        hc_da_30 = float(np.mean(hc30_list))
        hc_da_20 = float(np.mean(hc20_list))
        hc_1d_30 = float(hc30_list[0])
        # 保存 T+1 Top-30% 的置信度切点（用于推理端高亮）
        conf_1d = np.abs(prob_arr[:, 0] - float(th_arr[0]))
        hc_cutoff_1d = float(np.quantile(conf_1d, 0.70)) if len(conf_1d) >= 10 else 0.05
    else:
        pred_dir = pred_ret >= 0.0
        hc_da_30 = 50.0
        hc_da_20 = 50.0
        hc_1d_30 = 50.0
        hc_cutoff_1d = 0.05

    nonzero_mask = np.abs(true_ret) > 1e-6
    dir_acc_mean = float(np.mean(pred_dir[nonzero_mask] == true_dir[nonzero_mask]) * 100.0) if nonzero_mask.any() else 50.0

    nz_1d = np.abs(true_ret[:, 0]) > 1e-6
    dir_acc_1d = float(np.mean(pred_dir[nz_1d, 0] == true_dir[nz_1d, 0]) * 100.0) if nz_1d.any() else 50.0

    nz_h = np.abs(true_ret[:, -1]) > 1e-6
    dir_acc_h = float(np.mean(pred_dir[nz_h, -1] == true_dir[nz_h, -1]) * 100.0) if nz_h.any() else 50.0

    ics = [_safe_corr(pred_ret[:, h], true_ret[:, h], "pearson") for h in range(horizon)]
    rank_ics = [_safe_corr(pred_ret[:, h], true_ret[:, h], "spearman") for h in range(horizon)]

    picp = 0.0
    if q10 is not None and q90 is not None:
        lo = np.asarray(q10, dtype=np.float64)
        hi = np.asarray(q90, dtype=np.float64)
        picp = float(np.mean((true_ret >= lo) & (true_ret <= hi)) * 100.0)

    pred_std_pct = float(np.std(pred_ret[:, -1]) * 100.0)
    true_std_pct = float(np.std(true_ret[:, -1]) * 100.0)

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mape": round(mape, 4),
        "naive_mape": round(naive_mape, 4),
        "mape_skill_pct": round(mape_skill_pct, 3),
        "rmse_1d": round(rmse_1d, 4),
        "mape_1d": round(mape_1d, 4),
        "rmse_horizon": round(rmse_h, 4),
        "mape_horizon": round(mape_h, 4),
        "price_r2": round(price_r2, 4),
        "ret_r2": round(ret_r2, 4),
        "dir_acc_1d": round(dir_acc_1d, 2),
        "dir_acc_horizon": round(dir_acc_h, 2),
        "dir_acc_mean": round(dir_acc_mean, 2),
        "high_conf_da_30": round(hc_da_30, 2),
        "high_conf_da_20": round(hc_da_20, 2),
        "high_conf_1d_30": round(hc_1d_30, 2),
        "hc_cutoff_1d": round(hc_cutoff_1d, 4),
        "ic": round(float(np.mean(ics)), 4),
        "rank_ic": round(float(np.mean(rank_ics)), 4),
        "ic_1d": round(ics[0], 4),
        "ic_horizon": round(ics[-1], 4),
        "picp": round(picp, 2),
        "pred_std_pct": round(pred_std_pct, 4),
        "true_std_pct": round(true_std_pct, 4),
        "samples": int(len(pred_ret)),
    }


def compute_naive_baseline(true_ret: np.ndarray, base_close: np.ndarray) -> dict[str, float]:
    zero_pred = np.zeros_like(true_ret, dtype=np.float64)
    return compute_metrics(zero_pred, true_ret, base_close)


def compute_prediction_diversity(
    pred_ret: np.ndarray,
    dates: np.ndarray,
    symbols: np.ndarray,
    step: int = -1,
) -> dict[str, float | int]:
    import pandas as pd

    uniq_syms = sorted(set(str(s) for s in symbols))
    if len(uniq_syms) < 2:
        return {
            "num_symbols": len(uniq_syms),
            "mean_pairwise_corr": 0.0,
            "max_pairwise_corr": 0.0,
            "cross_section_std_pct": 0.0,
            "is_diverse": True,
        }

    vals = np.asarray(pred_ret[:, step], dtype=np.float64)
    df = pd.DataFrame({"date": dates, "symbol": symbols, "pred": vals})
    pivot = df.pivot_table(index="date", columns="symbol", values="pred", aggfunc="mean")
    valid_cols = [c for c in pivot.columns if pivot[c].std() > 1e-10]
    if len(valid_cols) < 2:
        return {
            "num_symbols": len(uniq_syms),
            "mean_pairwise_corr": 1.0,
            "max_pairwise_corr": 1.0,
            "cross_section_std_pct": 0.0,
            "is_diverse": False,
        }

    corr = pivot[valid_cols].corr().to_numpy()
    iu = np.triu_indices(len(valid_cols), k=1)
    pair_vals = corr[iu]
    pair_vals = pair_vals[np.isfinite(pair_vals)]

    mean_corr = float(np.mean(pair_vals)) if len(pair_vals) else 0.0
    max_corr = float(np.max(pair_vals)) if len(pair_vals) else 0.0
    cs_std_pct = float(pivot.std(axis=1).mean() * 100.0)
    return {
        "num_symbols": len(uniq_syms),
        "mean_pairwise_corr": round(mean_corr, 4),
        "max_pairwise_corr": round(max_corr, 4),
        "cross_section_std_pct": round(cs_std_pct, 4),
        "is_diverse": bool(mean_corr < 0.75 and cs_std_pct > 0.02),
    }
