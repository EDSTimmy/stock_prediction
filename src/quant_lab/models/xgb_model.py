"""XGBoost GPU 多步量化预测模型（`reg:absoluteerror` 直接对齐 MAPE + 分位数 + 分类）。"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import xgboost as xgb

from quant_lab.features.indicators import FEATURE_LABELS_ZH


class XGBoostForecaster:
    """优先在 CUDA GPU 上运行 hist 直方图加速的 XGBoost 多步预测器。"""

    def __init__(
        self,
        horizon: int = 3,
        n_estimators: int = 900,
        learning_rate: float = 0.025,
        max_depth: int = 5,
        subsample: float = 0.8,
        colsample_bytree: float = 0.55,
        reg_alpha: float = 1.5,
        reg_lambda: float = 5.0,
        min_child_weight: float = 20.0,
        early_stopping_rounds: int = 50,
        seed: int = 42,
        use_gpu: bool = True,
        n_jobs: int = 8,
    ) -> None:
        self.horizon = horizon
        device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
        self.device = device
        self.params = dict(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            min_child_weight=min_child_weight,
            tree_method="hist",
            device=device,
            early_stopping_rounds=early_stopping_rounds,
            random_state=seed,
            n_jobs=n_jobs,
            verbosity=0,
        )
        self.reg_models: list[xgb.XGBRegressor] = []
        self.q10_models: list[xgb.XGBRegressor] = []
        self.q90_models: list[xgb.XGBRegressor] = []
        self.cls_models: list[xgb.XGBClassifier] = []
        self.feature_names: list[str] = []
        self.feature_importance: list[dict] = []

    def fit(
        self,
        X_train: np.ndarray,
        y_ret_train: np.ndarray,
        y_dir_train: np.ndarray,
        X_val: np.ndarray,
        y_ret_val: np.ndarray,
        y_dir_val: np.ndarray,
        feature_names: list[str],
        progress_callback: Callable[[dict], None] | None = None,
    ) -> dict[str, list]:
        self.feature_names = list(feature_names)
        self.reg_models, self.q10_models, self.q90_models, self.cls_models = [], [], [], []
        gain_acc = np.zeros(len(feature_names), dtype=np.float64)
        history: dict[str, list] = {"step": [], "val_rmse": [], "val_da": []}

        eff_mcw = min(self.params["min_child_weight"], max(2.0, len(X_train) / 100.0))
        bp = {**self.params, "min_child_weight": eff_mcw}

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Falling back to prediction using DMatrix.*")
            for h in range(self.horizon):
                yr_tr = np.ascontiguousarray(y_ret_train[:, h], dtype=np.float32)
                yr_va = np.ascontiguousarray(y_ret_val[:, h], dtype=np.float32)
                yd_tr = np.ascontiguousarray(y_dir_train[:, h].astype(int))
                yd_va = np.ascontiguousarray(y_dir_val[:, h].astype(int))

                reg = xgb.XGBRegressor(objective="reg:absoluteerror", eval_metric="mae", **bp)
                reg.fit(X_train, yr_tr, eval_set=[(X_val, yr_va)], verbose=False)
                self.reg_models.append(reg)

                q10 = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.10, **bp)
                q10.fit(X_train, yr_tr, eval_set=[(X_val, yr_va)], verbose=False)
                self.q10_models.append(q10)

                q90 = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.90, **bp)
                q90.fit(X_train, yr_tr, eval_set=[(X_val, yr_va)], verbose=False)
                self.q90_models.append(q90)

                cls = xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **bp)
                cls.fit(X_train, yd_tr, eval_set=[(X_val, yd_va)], verbose=False)
                self.cls_models.append(cls)

                imp = np.asarray(reg.feature_importances_, dtype=np.float64)
                total_imp = imp.sum()
                if total_imp > 0:
                    gain_acc += imp / total_imp

                val_pred = reg.predict(X_val)
                val_mae = float(np.mean(np.abs(val_pred - yr_va)) * 100.0)
                val_prob = cls.predict_proba(X_val)[:, 1]
                val_da = float(np.mean((val_prob >= 0.5) == (yd_va > 0)) * 100.0)
                history["step"].append(h + 1)
                history["val_rmse"].append(round(val_mae, 5))
                history["val_da"].append(round(val_da, 2))

                if progress_callback:
                    progress_callback(
                        {
                            "type": "epoch",
                            "model": "xgboost",
                            "epoch": h + 1,
                            "total_epochs": self.horizon,
                            "train_loss": 0.0,
                            "val_loss": round(val_mae, 5),
                            "val_da": round(val_da, 2),
                            "val_ic": 0.0,
                            "message": f"XGBoost({self.device}) T+{h + 1} 完成 | val_MAE={val_mae:.3f}% | val_DA={val_da:.2f}%",
                        }
                    )

        base_imp: dict[str, float] = {}
        for full_name, score in zip(self.feature_names, gain_acc / max(1, self.horizon)):
            base_name = full_name.split("__", 1)[-1]
            base_imp[base_name] = base_imp.get(base_name, 0.0) + float(score)
        sorted_imp = sorted(base_imp.items(), key=lambda kv: kv[1], reverse=True)[:20]
        total_top = sum(v for _, v in sorted_imp) or 1.0
        self.feature_importance = [
            {
                "feature": k,
                "label": FEATURE_LABELS_ZH.get(k, k),
                "importance": round(v, 5),
                "share_pct": round(v / total_top * 100.0, 2),
            }
            for k, v in sorted_imp
        ]
        return history

    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        n = X.shape[0]
        pred_ret = np.zeros((n, self.horizon), dtype=np.float32)
        q10 = np.zeros((n, self.horizon), dtype=np.float32)
        q90 = np.zeros((n, self.horizon), dtype=np.float32)
        up_prob = np.zeros((n, self.horizon), dtype=np.float32)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Falling back to prediction using DMatrix.*")
            for h in range(self.horizon):
                p = self.reg_models[h].predict(X).astype(np.float32)
                lo = self.q10_models[h].predict(X).astype(np.float32)
                hi = self.q90_models[h].predict(X).astype(np.float32)
                prob = self.cls_models[h].predict_proba(X)[:, 1].astype(np.float32)
                pred_ret[:, h] = p
                q10[:, h] = np.minimum(lo, p)
                q90[:, h] = np.maximum(hi, p)
                up_prob[:, h] = np.clip(prob, 1e-5, 1.0 - 1e-5)

        return {"pred_return": pred_ret, "q10": q10, "q90": q90, "up_prob": up_prob}

    def save(self, path: str | Path) -> None:
        payload = {
            "horizon": self.horizon,
            "device": self.device,
            "params": self.params,
            "feature_names": self.feature_names,
            "feature_importance": self.feature_importance,
            "reg_models": self.reg_models,
            "q10_models": self.q10_models,
            "q90_models": self.q90_models,
            "cls_models": self.cls_models,
        }
        with Path(path).open("wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: str | Path) -> XGBoostForecaster:
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        obj = cls(horizon=int(payload["horizon"]), use_gpu=False)
        obj.device = payload.get("device", "cpu")
        obj.params = payload.get("params", obj.params)
        obj.feature_names = payload["feature_names"]
        obj.feature_importance = payload.get("feature_importance", [])
        obj.reg_models = payload["reg_models"]
        obj.q10_models = payload["q10_models"]
        obj.q90_models = payload["q90_models"]
        obj.cls_models = payload["cls_models"]
        return obj
