"""二阶段 Stacking 融合与概率校准器（直接优化 MAE/MAPE + IC + 方向准确率）。"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression


def _mean_ic(pred: np.ndarray, target: np.ndarray) -> float:
    ics = []
    for h in range(pred.shape[1]):
        a = pred[:, h]
        b = target[:, h]
        if float(np.std(a)) > 1e-10 and float(np.std(b)) > 1e-10:
            c = float(np.corrcoef(a, b)[0, 1])
            if np.isfinite(c):
                ics.append(c)
    return float(np.mean(ics)) if ics else 0.0


def fit_ensemble_weights(
    val_predictions: dict[str, dict[str, np.ndarray]],
    y_ret_val: np.ndarray,
    y_dir_val: np.ndarray,
) -> dict[str, float]:
    """在验证集上求解最优非负权重（和为 1），直接优化收益 MAE(≈MAPE) + IC。"""
    names = sorted(val_predictions.keys())
    if not names:
        raise ValueError("无可用于融合的子模型预测结果")
    if len(names) == 1:
        return {names[0]: 1.0}

    preds = [val_predictions[k]["pred_return"] * 100.0 for k in names]
    probs = [val_predictions[k]["up_prob"] for k in names]
    y_pct = y_ret_val * 100.0
    k = len(names)

    def _objective(w: np.ndarray) -> float:
        w = np.clip(w, 0.0, 1.0)
        s = w.sum()
        if s <= 0:
            return 1e6
        w = w / s
        blend_r = sum(w[i] * preds[i] for i in range(k))
        blend_p = sum(w[i] * probs[i] for i in range(k))

        mae_r = float(np.mean(np.abs(blend_r - y_pct)))
        p_clip = np.clip(blend_p, 1e-5, 1.0 - 1e-5)
        bce = -float(np.mean(y_dir_val * np.log(p_clip) + (1.0 - y_dir_val) * np.log(1.0 - p_clip)))
        mean_ic = _mean_ic(blend_r, y_pct)
        reg = 0.02 * float(np.sum((w - 1.0 / k) ** 2))
        return mae_r + 0.30 * bce - 0.85 * mean_ic + reg

    w0 = np.full(k, 1.0 / k, dtype=np.float64)
    min_w = 0.03 if k >= 4 else 0.05
    bounds = [(min_w, 0.85) for _ in range(k)]
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    res = minimize(_objective, w0, method="SLSQP", bounds=bounds, constraints=constraints)

    w_opt = np.clip(res.x if res.success else w0, 0.0, 1.0)
    w_opt = w_opt / (w_opt.sum() or 1.0)
    return {name: round(float(val), 4) for name, val in zip(names, w_opt)}


def fit_stacking_calibrator(
    val_predictions: dict[str, dict[str, np.ndarray]],
    y_ret_val: np.ndarray,
    y_dir_val: np.ndarray,
) -> dict:
    """在验证集上拟合二阶段融合参数：非负权重 + 最优收缩系数（压低 MAPE）+ Logistic 方向校准。"""
    names = sorted(val_predictions.keys())
    weights = fit_ensemble_weights(val_predictions, y_ret_val, y_dir_val)
    blended = predict_with_ensemble(val_predictions, weights)

    # 1. 对每个步长求解收益幅度收缩系数 alpha ∈ [0.1, 1.2]，确保样本外 MAE/MAPE 不因过拟合放大方差
    horizon = y_ret_val.shape[1]
    shrinkage: list[float] = []
    for h in range(horizon):
        p = blended["pred_return"][:, h]
        y = y_ret_val[:, h]
        best_a, best_mae = 1.0, float(np.mean(np.abs(p - y)))
        for a in np.linspace(0.05, 1.25, 49):
            mae = float(np.mean(np.abs(a * p - y)))
            if mae < best_mae:
                best_mae = mae
                best_a = float(a)
        shrinkage.append(round(best_a, 4))

    # 2. 方向 Stacking 元学习器（L2 正则 LogisticRegression），融合各模型概率与预测收益
    calibrators: list[dict] = []
    thresholds: list[float] = []
    for h in range(horizon):
        feats = np.column_stack(
            [
                *[np.clip(val_predictions[k]["up_prob"][:, h], 1e-4, 1 - 1e-4) for k in names],
                *[val_predictions[k]["pred_return"][:, h] * 100.0 for k in names],
            ]
        )
        y_bin = (y_dir_val[:, h] > 0.5).astype(int)
        if len(np.unique(y_bin)) < 2 or len(y_bin) < 40:
            calibrators.append({"coef": [0.0] * feats.shape[1], "intercept": 0.0, "active": False})
            thresholds.append(0.5)
            continue

        # 简单时序切分 65% fit / 35% 阈值校验，防止元模型过拟合
        cut = max(20, int(len(y_bin) * 0.65))
        clf = LogisticRegression(C=0.25, max_iter=500)
        clf.fit(feats[:cut], y_bin[:cut])
        p_cal = clf.predict_proba(feats[cut:])[:, 1]
        best_th, best_score = 0.5, -1.0
        for th in np.linspace(0.45, 0.55, 21):
            acc = float(np.mean((p_cal >= th) == (y_bin[cut:] > 0)))
            # 向 0.5 轻度正则，避免极端阈值漂移
            score = acc - 0.15 * abs(th - 0.5)
            if score > best_score:
                best_score = score
                best_th = float(th)

        calibrators.append(
            {
                "coef": [round(float(v), 6) for v in clf.coef_[0]],
                "intercept": round(float(clf.intercept_[0]), 6),
                "active": True,
            }
        )
        thresholds.append(round(best_th, 4))

    return {
        "member_names": names,
        "weights": weights,
        "shrinkage": shrinkage,
        "calibrators": calibrators,
        "thresholds": thresholds,
    }


def predict_with_ensemble(
    predictions: dict[str, dict[str, np.ndarray]],
    weights: dict[str, float],
    stacking_meta: dict | None = None,
) -> dict[str, np.ndarray]:
    """按权重（及可选的二阶段 Stacking 收缩与概率校准）执行融合推理。"""
    active = [(k, float(weights.get(k, 0.0))) for k in predictions if weights.get(k, 0.0) > 0]
    if not active:
        eq = 1.0 / max(1, len(predictions))
        active = [(k, eq) for k in predictions]
    total_w = sum(w for _, w in active) or 1.0

    pred_ret = sum((w / total_w) * predictions[k]["pred_return"] for k, w in active).astype(np.float32)
    q10 = sum((w / total_w) * predictions[k]["q10"] for k, w in active).astype(np.float32)
    q90 = sum((w / total_w) * predictions[k]["q90"] for k, w in active).astype(np.float32)
    up_prob = sum((w / total_w) * predictions[k]["up_prob"] for k, w in active).astype(np.float32)

    if stacking_meta:
        shrinkage = stacking_meta.get("shrinkage") or []
        for h in range(min(len(shrinkage), pred_ret.shape[1])):
            pred_ret[:, h] = pred_ret[:, h] * float(shrinkage[h])

        names = stacking_meta.get("member_names") or []
        cals = stacking_meta.get("calibrators") or []
        if names and all(k in predictions for k in names) and len(cals) == pred_ret.shape[1]:
            for h in range(pred_ret.shape[1]):
                cal = cals[h]
                if not cal.get("active"):
                    continue
                feats = np.column_stack(
                    [
                        *[np.clip(predictions[k]["up_prob"][:, h], 1e-4, 1 - 1e-4) for k in names],
                        *[predictions[k]["pred_return"][:, h] * 100.0 for k in names],
                    ]
                )
                coef = np.asarray(cal["coef"], dtype=np.float64)
                intercept = float(cal["intercept"])
                logits = np.clip(feats @ coef + intercept, -10.0, 10.0)
                p_meta = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
                # 50% 元校准 + 50% 加权概率，兼顾校准度与稳定性
                up_prob[:, h] = 0.55 * p_meta + 0.45 * up_prob[:, h]

    q10 = np.minimum(q10, pred_ret)
    q90 = np.maximum(q90, pred_ret)
    up_prob = np.clip(up_prob, 1e-5, 1.0 - 1e-5)
    return {"pred_return": pred_ret, "q10": q10, "q90": q90, "up_prob": up_prob}
