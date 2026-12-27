"""RevIN / PatchTST v2 / iTransformer / BiGRU-TCN-Attn / LightGBM / XGBoost / CatBoost / Stacking 验证。"""

from __future__ import annotations

import numpy as np
import torch

from quant_lab.features import FEATURE_COLUMNS
from quant_lab.models import (
    BiGRUAttentionForecaster,
    CatBoostForecaster,
    ITransformerForecaster,
    LightGBMForecaster,
    PatchTSTForecaster,
    RevIN,
    XGBoostForecaster,
    fit_ensemble_weights,
    fit_stacking_calibrator,
    predict_with_ensemble,
)
from quant_lab.training.metrics import compute_metrics, compute_prediction_diversity


def test_revin_zero_mean_unit_var() -> None:
    revin = RevIN(num_features=8, affine=False)
    x = torch.randn(4, 30, 8) * 10.0 + 50.0
    y = revin(x)
    assert torch.allclose(y.mean(dim=1), torch.zeros(4, 8), atol=1e-4)
    assert torch.allclose(y.std(dim=1, unbiased=False), torch.ones(4, 8), atol=1e-3)


def test_all_deep_models_non_crossing_quantiles() -> None:
    nf = len(FEATURE_COLUMNS)
    x = torch.randn(6, 48, nf)
    for model in (
        PatchTSTForecaster(num_features=nf, seq_len=48, horizon=3),
        ITransformerForecaster(num_features=nf, seq_len=48, horizon=3),
        BiGRUAttentionForecaster(num_features=nf, seq_len=48, horizon=3),
    ):
        out = model(x)
        assert out["pred_return"].shape == (6, 3)
        assert torch.all(out["q10"] <= out["pred_return"] + 1e-6)
        assert torch.all(out["q90"] >= out["pred_return"] - 1e-6)


def test_tree_models_and_stacking_flow() -> None:
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(180, 18)).astype(np.float32)
    X_va = rng.normal(size=(70, 18)).astype(np.float32)
    y_ret_tr = (0.02 * X_tr[:, [0]] + rng.normal(scale=0.01, size=(180, 2))).astype(np.float32)
    y_ret_va = (0.02 * X_va[:, [0]] + rng.normal(scale=0.01, size=(70, 2))).astype(np.float32)
    y_dir_tr = (y_ret_tr > 0).astype(np.float32)
    y_dir_va = (y_ret_va > 0).astype(np.float32)
    fnames = [f"last__f{i}" for i in range(18)]

    lgbm = LightGBMForecaster(horizon=2, n_estimators=30, min_child_samples=10, early_stopping_rounds=10, n_jobs=2)
    lgbm.fit(X_tr, y_ret_tr, y_dir_tr, X_va, y_ret_va, y_dir_va, fnames)
    p_lgb = lgbm.predict(X_va)

    xgbm = XGBoostForecaster(
        horizon=2, n_estimators=30, min_child_weight=5, early_stopping_rounds=10, use_gpu=False, n_jobs=2
    )
    xgbm.fit(X_tr, y_ret_tr, y_dir_tr, X_va, y_ret_va, y_dir_va, fnames)
    p_xgb = xgbm.predict(X_va)

    cbm = CatBoostForecaster(horizon=2, iterations=40, depth=4, early_stopping_rounds=10, thread_count=2)
    cbm.fit(X_tr, y_ret_tr, y_dir_tr, X_va, y_ret_va, y_dir_va, fnames)
    p_cb = cbm.predict(X_va)

    for p in (p_lgb, p_xgb, p_cb):
        assert np.all(p["q10"] <= p["pred_return"] + 1e-6)
        assert np.all(p["q90"] >= p["pred_return"] - 1e-6)

    preds = {"lgb": p_lgb, "xgb": p_xgb, "cb": p_cb}
    w = fit_ensemble_weights(preds, y_ret_va, y_dir_va)
    assert abs(sum(w.values()) - 1.0) < 1e-3

    stack_meta = fit_stacking_calibrator(preds, y_ret_va, y_dir_va)
    blended = predict_with_ensemble(preds, stack_meta["weights"], stacking_meta=stack_meta)
    m = compute_metrics(
        blended["pred_return"],
        y_ret_va,
        np.full(70, 100.0),
        blended["q10"],
        blended["q90"],
        blended["up_prob"],
        thresholds=stack_meta["thresholds"],
    )
    assert "mape_skill_pct" in m and "high_conf_da_30" in m
    assert 0.0 <= m["dir_acc_mean"] <= 100.0

    dates = np.repeat(np.array([f"2025-01-{i:02d}" for i in range(1, 21)]), 3)
    syms = np.tile(np.array(["600519", "000001", "300750"]), 20)
    div = compute_prediction_diversity(rng.normal(scale=0.02, size=(60, 2)), dates, syms)
    assert div["is_diverse"] is True
