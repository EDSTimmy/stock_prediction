"""CatBoost 对称树多步量化预测模型（MAE 目标 + MultiQuantile + Logloss 分类）。"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Callable

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor

from quant_lab.features.indicators import FEATURE_LABELS_ZH


class CatBoostForecaster:
    """利用 CatBoost 对称决策树强抗过拟合特性建模金融收益率与方向概率。"""

    def __init__(
        self,
        horizon: int = 3,
        iterations: int = 900,
        learning_rate: float = 0.03,
        depth: int = 6,
        l2_leaf_reg: float = 5.0,
        early_stopping_rounds: int = 50,
        seed: int = 42,
        thread_count: int = 8,
    ) -> None:
        self.horizon = horizon
        self.params = dict(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            early_stopping_rounds=early_stopping_rounds,
            random_seed=seed,
            thread_count=thread_count,
            verbose=0,
            allow_writing_files=False,
        )
        self.reg_models: list[CatBoostRegressor] = []
        self.q_models: list[CatBoostRegressor] = []
        self.cls_models: list[CatBoostClassifier] = []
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
        self.reg_models, self.q_models, self.cls_models = [], [], []
        gain_acc = np.zeros(len(feature_names), dtype=np.float64)
        history: dict[str, list] = {"step": [], "val_rmse": [], "val_da": []}

        for h in range(self.horizon):
            yr_tr = np.ascontiguousarray(y_ret_train[:, h], dtype=np.float32)
            yr_va = np.ascontiguousarray(y_ret_val[:, h], dtype=np.float32)
            yd_tr = np.ascontiguousarray(y_dir_train[:, h].astype(int))
            yd_va = np.ascontiguousarray(y_dir_val[:, h].astype(int))

            reg = CatBoostRegressor(loss_function="MAE", eval_metric="MAE", **self.params)
            reg.fit(X_train, yr_tr, eval_set=(X_val, yr_va), use_best_model=True)
            self.reg_models.append(reg)

            qm = CatBoostRegressor(loss_function="MultiQuantile:alpha=0.1,0.9", **self.params)
            qm.fit(X_train, yr_tr, eval_set=(X_val, yr_va), use_best_model=True)
            self.q_models.append(qm)

            cls = CatBoostClassifier(loss_function="Logloss", eval_metric="Logloss", **self.params)
            cls.fit(X_train, yd_tr, eval_set=(X_val, yd_va), use_best_model=True)
            self.cls_models.append(cls)

            imp = np.asarray(reg.get_feature_importance(), dtype=np.float64)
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
                        "model": "catboost",
                        "epoch": h + 1,
                        "total_epochs": self.horizon,
                        "train_loss": 0.0,
                        "val_loss": round(val_mae, 5),
                        "val_da": round(val_da, 2),
                        "val_ic": 0.0,
                        "message": f"CatBoost T+{h + 1} 完成 | val_MAE={val_mae:.3f}% | val_DA={val_da:.2f}%",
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
            p = np.asarray(self.reg_models[h].predict(X), dtype=np.float32)
            qs = np.asarray(self.q_models[h].predict(X), dtype=np.float32)
            prob = np.asarray(self.cls_models[h].predict_proba(X)[:, 1], dtype=np.float32)
            pred_ret[:, h] = p
            q10[:, h] = np.minimum(qs[:, 0], p)
            q90[:, h] = np.maximum(qs[:, 1], p)
            up_prob[:, h] = np.clip(prob, 1e-5, 1.0 - 1e-5)

        return {"pred_return": pred_ret, "q10": q10, "q90": q90, "up_prob": up_prob}

    def save(self, path: str | Path) -> None:
        payload = {
            "horizon": self.horizon,
            "params": self.params,
            "feature_names": self.feature_names,
            "feature_importance": self.feature_importance,
            "reg_models": self.reg_models,
            "q_models": self.q_models,
            "cls_models": self.cls_models,
        }
        with Path(path).open("wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: str | Path) -> CatBoostForecaster:
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        obj = cls(horizon=int(payload["horizon"]))
        obj.params = payload.get("params", obj.params)
        obj.feature_names = payload["feature_names"]
        obj.feature_importance = payload.get("feature_importance", [])
        obj.reg_models = payload["reg_models"]
        obj.q_models = payload["q_models"]
        obj.cls_models = payload["cls_models"]
        return obj
