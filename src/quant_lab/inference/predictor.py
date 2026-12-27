"""多周期端到端推理引擎（支持 6 大异构模型 + Stacking 校准 + 精确 A 股未来交易时段）。"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import torch

from quant_lab.config import AppConfig
from quant_lab.data import MarketDataFetcher, normalize_symbol, normalize_timeframe
from quant_lab.features import (
    FEATURE_COLUMNS,
    RobustFeatureScaler,
    add_cross_sectional_features,
    compute_features,
)
from quant_lab.features.dataset import extract_tabular_from_windows
from quant_lab.models import (
    BiGRUAttentionForecaster,
    CatBoostForecaster,
    ITransformerForecaster,
    LightGBMForecaster,
    PatchTSTForecaster,
    XGBoostForecaster,
    predict_with_ensemble,
)
from quant_lab.training.metrics import compute_metrics, compute_naive_baseline
from quant_lab.training.trainer import list_model_runs, load_run_manifest

_INTRADAY_SLOTS: dict[str, list[str]] = {
    "60m": ["10:30", "11:30", "14:00", "15:00"],
    "30m": ["10:00", "10:30", "11:00", "11:30", "13:30", "14:00", "14:30", "15:00"],
    "15m": [
        "09:45", "10:00", "10:15", "10:30", "10:45", "11:00", "11:15", "11:30",
        "13:15", "13:30", "13:45", "14:00", "14:15", "14:30", "14:45", "15:00",
    ],
}


def next_trading_dates(last_date_str: str, steps: int, timeframe: str = "1d") -> list[str]:
    """根据周期生成未来 N 个精确交易日或 A 股交易时段时间戳（跳过周末与午休）。"""
    tf = normalize_timeframe(timeframe)
    if tf == "1d":
        d = dt.datetime.strptime(last_date_str[:10], "%Y-%m-%d").date()
        out: list[str] = []
        cur = d
        while len(out) < steps:
            cur += dt.timedelta(days=1)
            if cur.weekday() < 5:
                out.append(cur.strftime("%Y-%m-%d"))
        return out

    slots = _INTRADAY_SLOTS[tf]
    cur_date = dt.datetime.strptime(last_date_str[:10], "%Y-%m-%d").date()
    cur_hhmm = last_date_str[11:16] if len(last_date_str) >= 16 else slots[-1]
    idx = slots.index(cur_hhmm) if cur_hhmm in slots else len(slots) - 1

    out_ts: list[str] = []
    while len(out_ts) < steps:
        idx += 1
        if idx >= len(slots):
            idx = 0
            cur_date += dt.timedelta(days=1)
            while cur_date.weekday() >= 5:
                cur_date += dt.timedelta(days=1)
        out_ts.append(f"{cur_date.strftime('%Y-%m-%d')} {slots[idx]}")
    return out_ts


class QuantPredictor:
    """加载已保存的多周期 6+1 模型快照并执行样本外回测与未来预测。"""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.fetcher = MarketDataFetcher(cfg)
        self.models_dir: Path = cfg.paths.models_dir
        self.device = torch.device("cuda:0" if (cfg.training.use_gpu and torch.cuda.is_available()) else "cpu")

    def _load_scaler(self, run_dir: Path) -> RobustFeatureScaler:
        payload = json.loads((run_dir / "scaler.json").read_text(encoding="utf-8"))
        return RobustFeatureScaler.from_dict(payload)

    def _predict_single_run(self, run_id: str, X_scaled: np.ndarray) -> dict[str, np.ndarray]:
        run_dir = self.models_dir / run_id
        manifest = load_run_manifest(self.models_dir, run_id)
        mtype = manifest["model_type"]

        if mtype == "ensemble":
            ens = json.loads((run_dir / "ensemble.json").read_text(encoding="utf-8"))
            weights: dict[str, float] = ens["weights"]
            members: dict[str, str] = ens["members"]
            stack_meta = ens.get("stacking_meta")
            member_preds = {name: self._predict_single_run(m_rid, X_scaled) for name, m_rid in members.items()}
            return predict_with_ensemble(member_preds, weights, stacking_meta=stack_meta)

        if mtype == "lightgbm":
            model = LightGBMForecaster.load(run_dir / "lgbm_models.pkl")
            X_tab, _ = extract_tabular_from_windows(X_scaled, manifest.get("feature_names", FEATURE_COLUMNS))
            return model.predict(X_tab)

        if mtype == "xgboost":
            model = XGBoostForecaster.load(run_dir / "xgb_models.pkl")
            X_tab, _ = extract_tabular_from_windows(X_scaled, manifest.get("feature_names", FEATURE_COLUMNS))
            return model.predict(X_tab)

        if mtype == "catboost":
            model = CatBoostForecaster.load(run_dir / "catboost_models.pkl")
            X_tab, _ = extract_tabular_from_windows(X_scaled, manifest.get("feature_names", FEATURE_COLUMNS))
            return model.predict(X_tab)

        m_cfg = manifest.get("hyperparams", {})
        nf = int(manifest["num_features"])
        sl = int(manifest["seq_len"])
        hor = int(manifest["horizon"])
        if mtype == "patchtst":
            net: torch.nn.Module = PatchTSTForecaster(
                num_features=nf,
                seq_len=sl,
                horizon=hor,
                patch_len=int(m_cfg.get("patch_len", 8)),
                stride=int(m_cfg.get("stride", 4)),
                d_model=int(m_cfg.get("d_model", 128)),
                nhead=int(m_cfg.get("nhead", 4)),
                num_layers=int(m_cfg.get("num_layers", 3)),
                dropout=float(m_cfg.get("dropout", 0.25)),
            )
        elif mtype == "itransformer":
            net = ITransformerForecaster(
                num_features=nf,
                seq_len=sl,
                horizon=hor,
                d_model=int(m_cfg.get("d_model", 96)),
                nhead=int(m_cfg.get("nhead", 4)),
                num_layers=int(m_cfg.get("num_layers", 2)),
                dropout=float(m_cfg.get("dropout", 0.25)),
            )
        elif mtype == "bigru_attn":
            net = BiGRUAttentionForecaster(
                num_features=nf,
                seq_len=sl,
                horizon=hor,
                hidden_size=int(m_cfg.get("hidden_size", 112)),
                num_layers=int(m_cfg.get("num_layers", 2)),
                nhead=int(m_cfg.get("nhead", 4)),
                dropout=float(m_cfg.get("dropout", 0.25)),
            )
        else:
            raise ValueError(f"不支持的模型类型: {mtype}")

        state = torch.load(run_dir / "model.pt", map_location=self.device, weights_only=True)
        net.load_state_dict(state)
        net.to(self.device)
        net.eval()

        preds, q10s, q90s, probs = [], [], [], []
        with torch.no_grad():
            for start in range(0, len(X_scaled), 256):
                xb = torch.from_numpy(X_scaled[start : start + 256]).to(self.device)
                out = net(xb)
                preds.append(out["pred_return"].float().cpu().numpy())
                q10s.append(out["q10"].float().cpu().numpy())
                q90s.append(out["q90"].float().cpu().numpy())
                probs.append(torch.sigmoid(out["dir_logit"]).float().cpu().numpy())

        return {
            "pred_return": np.concatenate(preds, axis=0),
            "q10": np.concatenate(q10s, axis=0),
            "q90": np.concatenate(q90s, axis=0),
            "up_prob": np.concatenate(probs, axis=0),
        }

    def _build_symbol_features(self, code6: str, timeframe: str, symbols_hint: list[str] | None) -> object:
        """构造与训练分布一致的特征表（优先加载股票池同刻横截面排名）。"""
        market_df = self.fetcher.load_market_index_df()
        pool_syms = list(dict.fromkeys([code6] + (symbols_hint or [])))
        daily_dfs = self.fetcher.load_all_local_dfs(timeframe="1d", symbols=pool_syms) if timeframe != "1d" else None
        intraday_dfs = None
        if timeframe == "1d":
            c30 = self.fetcher.load_all_local_dfs(timeframe="30m", symbols=pool_syms)
            intraday_dfs = c30 if c30 else (self.fetcher.load_all_local_dfs(timeframe="60m", symbols=pool_syms) or None)

        feat_map = {}
        for s in pool_syms:
            try:
                sdf = self.fetcher.load_stock_df(s, timeframe=timeframe)
                if len(sdf) < 65:
                    continue
                if len(sdf) > 650:
                    sdf = sdf.tail(650).reset_index(drop=True)
                ddf = daily_dfs.get(s) if daily_dfs else None
                idf = intraday_dfs.get(s) if intraday_dfs else None
                feat_map[s] = compute_features(
                    sdf,
                    market_df=market_df,
                    warmup_bars=min(self.cfg.features.warmup_bars, 40),
                    timeframe=timeframe,
                    daily_stock_df=ddf,
                    intraday_stock_df=idf,
                )
            except Exception:
                continue

        if code6 not in feat_map:
            sdf = self.fetcher.load_stock_df(code6, timeframe=timeframe)
            ddf = daily_dfs.get(code6) if daily_dfs else None
            idf = intraday_dfs.get(code6) if intraday_dfs else None
            feat_map[code6] = compute_features(
                sdf,
                market_df=market_df,
                warmup_bars=min(self.cfg.features.warmup_bars, 40),
                timeframe=timeframe,
                daily_stock_df=ddf,
                intraday_stock_df=idf,
            )

        if len(feat_map) >= 2:
            feat_map = add_cross_sectional_features(feat_map, timeframe=timeframe)
        return feat_map[code6]

    def predict_stock(
        self,
        symbol: str,
        run_ids: list[str] | None = None,
        history_days: int = 90,
        timeframe: str | None = None,
    ) -> dict:
        code6, market = normalize_symbol(symbol)
        tf = normalize_timeframe(timeframe or self.cfg.data.default_timeframe)

        # 若显式传入 run_ids，则以第一个 run 的周期为准
        if run_ids:
            first_man = load_run_manifest(self.models_dir, run_ids[0])
            tf = normalize_timeframe(first_man.get("timeframe", tf))

        all_runs = list_model_runs(self.models_dir, timeframe=tf)
        if not all_runs and timeframe is None:
            all_runs = list_model_runs(self.models_dir)
            if all_runs:
                tf = normalize_timeframe(all_runs[0].get("timeframe", "1d"))
        if not all_runs:
            raise RuntimeError(f"当前周期 [{tf}] 尚无已训练模型，请先在「GPU 训练」页完成训练")

        stock_df = self.fetcher.load_stock_df(code6, timeframe=tf)
        name = self.fetcher.catalog.get_name(code6)

        if not run_ids:
            picked: dict[str, str] = {}
            for r in all_runs:
                if r["scope"] == "multi" and r["model_type"] not in picked:
                    picked[r["model_type"]] = r["run_id"]
            if not picked:
                picked[all_runs[0]["model_type"]] = all_runs[0]["run_id"]
            selected_ids = list(picked.values())
        else:
            selected_ids = list(dict.fromkeys(run_ids))

        hist_sub = stock_df.tail(max(30, min(history_days, len(stock_df)))).reset_index(drop=True)
        history_bars = [
            {
                "date": str(r["date"]),
                "open": round(float(r["open"]), 3),
                "high": round(float(r["high"]), 3),
                "low": round(float(r["low"]), 3),
                "close": round(float(r["close"]), 3),
                "volume": round(float(r["volume"]), 2),
                "pct_chg": round(float(r["pct_chg"]), 3),
            }
            for _, r in hist_sub.iterrows()
        ]
        last_date = str(stock_df["date"].iloc[-1])
        last_close = float(stock_df["close"].iloc[-1])

        # 收集参考符号列表以计算同刻横截面排名（仅算一次特征表，多模型共享）
        first_manifest = load_run_manifest(self.models_dir, selected_ids[0])
        feat_df = self._build_symbol_features(code6, tf, first_manifest.get("symbols"))
        raw_vals = feat_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        closes = feat_df["close"].to_numpy(dtype=np.float64)
        dates = feat_df["date"].to_numpy(dtype=str)

        model_results: list[dict] = []
        feature_importance: list[dict] = []

        for rid in selected_ids:
            manifest = load_run_manifest(self.models_dir, rid)
            run_dir = self.models_dir / rid
            scaler = self._load_scaler(run_dir)
            seq_len = int(manifest["seq_len"])
            horizon = int(manifest["horizon"])
            if len(feat_df) < seq_len + horizon + 5:
                continue

            windows = [raw_vals[t - seq_len + 1 : t + 1] for t in range(seq_len - 1, len(feat_df))]
            win_idx = list(range(seq_len - 1, len(feat_df)))
            X_all = scaler.transform(np.stack(windows, axis=0))
            preds = self._predict_single_run(rid, X_all)

            thresholds = manifest.get("hyperparams", {}).get("thresholds") or [0.5] * horizon
            hc_cutoff = float(manifest.get("val_metrics", {}).get("hc_cutoff_1d", 0.05))

            fut_dates = next_trading_dates(last_date, horizon, timeframe=tf)
            f_ret = preds["pred_return"][-1]
            f_lo = preds["q10"][-1]
            f_hi = preds["q90"][-1]
            f_prob = preds["up_prob"][-1]
            future_points = []
            for h in range(horizon):
                p_close = float(last_close * np.exp(f_ret[h]))
                p_lo = float(last_close * np.exp(f_lo[h]))
                p_hi = float(last_close * np.exp(f_hi[h]))
                th = float(thresholds[h]) if h < len(thresholds) else 0.5
                conf = abs(float(f_prob[h]) - th)
                future_points.append(
                    {
                        "step": h + 1,
                        "date": fut_dates[h],
                        "pred_close": round(p_close, 3),
                        "pred_ret_pct": round(float((np.exp(f_ret[h]) - 1.0) * 100.0), 3),
                        "q10_price": round(min(p_lo, p_close), 3),
                        "q90_price": round(max(p_hi, p_close), 3),
                        "up_prob_pct": round(float(f_prob[h] * 100.0), 2),
                        "high_confidence": bool(conf >= hc_cutoff),
                    }
                )

            test_start = str(manifest.get("split_dates", {}).get("test_start", "1900-01-01"))
            bt_i, bt_tr, bt_bc, bt_d1, bt_bd = [], [], [], [], []
            for local_i, t in enumerate(win_idx):
                if t + horizon >= len(feat_df) or str(dates[t]) < test_start:
                    continue
                bc = closes[t]
                fc = closes[t + 1 : t + 1 + horizon]
                if bc <= 0 or np.any(fc <= 0):
                    continue
                bt_i.append(local_i)
                bt_tr.append(np.log(fc / bc))
                bt_bc.append(bc)
                bt_d1.append(str(dates[t + 1]))
                bt_bd.append(str(dates[t]))

            stock_test_metrics: dict = {}
            stock_baseline: dict = {}
            backtest_series: list[dict] = []
            if bt_i:
                bi = np.asarray(bt_i, dtype=int)
                tr = np.stack(bt_tr, axis=0)
                bc_arr = np.asarray(bt_bc, dtype=np.float64)
                pr = preds["pred_return"][bi]
                lo = preds["q10"][bi]
                hi = preds["q90"][bi]
                pb = preds["up_prob"][bi]
                stock_test_metrics = compute_metrics(pr, tr, bc_arr, lo, hi, pb, thresholds=thresholds)
                stock_baseline = compute_naive_baseline(tr, bc_arr)
                keep = min(len(bi), max(30, history_days))
                for j in range(len(bi) - keep, len(bi)):
                    backtest_series.append(
                        {
                            "base_date": bt_bd[j],
                            "date": bt_d1[j],
                            "actual_close": round(float(bc_arr[j] * np.exp(tr[j, 0])), 3),
                            "pred_close_1d": round(float(bc_arr[j] * np.exp(pr[j, 0])), 3),
                            "pred_ret_1d_pct": round(float((np.exp(pr[j, 0]) - 1.0) * 100.0), 3),
                            "actual_ret_1d_pct": round(float((np.exp(tr[j, 0]) - 1.0) * 100.0), 3),
                            "up_prob_1d_pct": round(float(pb[j, 0] * 100.0), 2),
                        }
                    )

            if manifest.get("feature_importance") and (not feature_importance or manifest["model_type"] == "lightgbm"):
                feature_importance = manifest["feature_importance"]

            model_results.append(
                {
                    "run_id": rid,
                    "model_type": manifest["model_type"],
                    "display_name": manifest["display_name"],
                    "timeframe": tf,
                    "scope": manifest["scope"],
                    "horizon": horizon,
                    "seq_len": seq_len,
                    "weights": manifest.get("weights"),
                    "global_test_metrics": manifest.get("test_metrics", {}),
                    "stock_test_metrics": stock_test_metrics,
                    "stock_baseline_metrics": stock_baseline,
                    "future": future_points,
                    "backtest": backtest_series,
                }
            )

        return {
            "symbol": code6,
            "market": market,
            "timeframe": tf,
            "name": name,
            "last_date": last_date,
            "last_close": round(last_close, 3),
            "history": history_bars,
            "models": model_results,
            "feature_importance": feature_importance,
        }
