"""LightGBM 多步量化预测模型（L1/MAE 目标直接对齐 MAPE + 分位数 + 涨跌概率分类）。"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Callable

import lightgbm as lgb
import numpy as np

from quant_lab.features.indicators import FEATURE_LABELS_ZH


class LightGBMForecaster:
    """为每个预测步长 `h=1..H` 训练 L1(MAE) 回归、分位数(10%/90%)与涨跌分类器。"""

    def __init__(
        self,
        horizon: int = 3,
        n_estimators: int = 900,
        learning_rate: float = 0.025,
        max_depth: int = 6,
        num_leaves: int = 31,
        subsample: float = 0.8,
        colsample_bytree: float = 0.55,
        reg_alpha: float = 1.5,
        reg_lambda: float = 5.0,
        min_child_samples: int = 60,
        early_stopping_rounds: int = 50,
        seed: int = 42,
        n_jobs: int = 8,
    ) -> None:
        self.horizon = horizon
        self.params = dict(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=num_leaves,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            min_child_samples=min_child_samples,
            subsample_freq=1,
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
        self.early_stopping_rounds = early_stopping_rounds
        self.reg_models: list[lgb.LGBMRegressor] = []
        self.q10_models: list[lgb.LGBMRegressor] = []
        self.q90_models: list[lgb.LGBMRegressor] = []
        self.cls_models: list[lgb.LGBMClassifier] = []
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

        eff_min_child = min(self.params["min_child_samples"], max(5, len(X_train) // 25))
        base_params = {**self.params, "min_child_samples": eff_min_child}

        for h in range(self.horizon):
            cb = [lgb.early_stopping(self.early_stopping_rounds, verbose=False)]
            yr_tr = np.ascontiguousarray(y_ret_train[:, h])
            yr_va = np.ascontiguousarray(y_ret_val[:, h])
            yd_tr = np.ascontiguousarray(y_dir_train[:, h].astype(int))
            yd_va = np.ascontiguousarray(y_dir_val[:, h].astype(int))

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
                warnings.filterwarnings("ignore", message=".*np.ndarray subset.*")

                # regression_l1 直接最小化收益 MAE，高度对齐价格 MAPE！
                reg = lgb.LGBMRegressor(objective="regression_l1", **base_params)
                reg.fit(X_train, yr_tr, eval_set=[(X_val, yr_va)], callbacks=cb)
                self.reg_models.append(reg)

                q10 = lgb.LGBMRegressor(objective="quantile", alpha=0.10, **base_params)
                q10.fit(X_train, yr_tr, eval_set=[(X_val, yr_va)], callbacks=cb)
                self.q10_models.append(q10)

                q90 = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **base_params)
                q90.fit(X_train, yr_tr, eval_set=[(X_val, yr_va)], callbacks=cb)
                self.q90_models.append(q90)

                cls = lgb.LGBMClassifier(objective="binary", **base_params)
                cls.fit(X_train, yd_tr, eval_set=[(X_val, yd_va)], callbacks=cb)
                self.cls_models.append(cls)

            imp = reg.booster_.feature_importance(importance_type="gain")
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
                        "model": "lightgbm",
                        "epoch": h + 1,
                        "total_epochs": self.horizon,
                        "train_loss": 0.0,
                        "val_loss": round(val_mae, 5),
                        "val_da": round(val_da, 2),
                        "val_ic": 0.0,
                        "message": f"LightGBM T+{h + 1} 完成 | val_MAE={val_mae:.3f}% | val_DA={val_da:.2f}%",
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
    def load(cls, path: str | Path) -> LightGBMForecaster:
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        obj = cls(horizon=int(payload["horizon"]))
        obj.params = payload.get("params", obj.params)
        obj.feature_names = payload["feature_names"]
        obj.feature_importance = payload.get("feature_importance", [])
        obj.reg_models = payload["reg_models"]
        obj.q10_models = payload["q10_models"]
        obj.q90_models = payload["q90_models"]
        obj.cls_models = payload["cls_models"]
        return obj
