"""PyTorch GPU (EMA+Warmup) / LightGBM / XGBoost(GPU) / CatBoost / Stacking 统一训练引擎。"""

from __future__ import annotations

import copy
import datetime as dt
import gc
import json
import logging
import random
import shutil
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from quant_lab.config import AppConfig, ensure_directories
from quant_lab.data import MarketDataFetcher, normalize_symbol, normalize_timeframe
from quant_lab.features import PreparedDataset, build_dataset, build_tabular_features
from quant_lab.models import (
    BiGRUAttentionForecaster,
    CatBoostForecaster,
    ITransformerForecaster,
    LightGBMForecaster,
    PatchTSTForecaster,
    XGBoostForecaster,
    fit_stacking_calibrator,
    predict_with_ensemble,
)

from .backtest import StrategyParams, evaluate_net_return_strategy
from .metrics import compute_metrics, compute_naive_baseline, compute_prediction_diversity

logger = logging.getLogger("quant_lab.training.trainer")

SUPPORTED_MODELS = (
    "patchtst",
    "itransformer",
    "bigru_attn",
    "lightgbm",
    "xgboost",
    "catboost",
    "ensemble",
)
TORCH_MODELS = ("patchtst", "itransformer", "bigru_attn")
TREE_MODELS = ("lightgbm", "xgboost", "catboost")

MODEL_DISPLAY_NAMES = {
    "patchtst": "PatchTST v2",
    "itransformer": "iTransformer",
    "bigru_attn": "BiGRU-TCN-Attn",
    "lightgbm": "LightGBM (L1)",
    "xgboost": "XGBoost (GPU)",
    "catboost": "CatBoost (MAE)",
    "ensemble": "Stacking 校准融合",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _pinball_loss(pred: torch.Tensor, target: torch.Tensor, quantile: float) -> torch.Tensor:
    diff = target - pred
    return torch.maximum(quantile * diff, (quantile - 1.0) * diff).mean()


def _batch_ic_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """沿 Batch 维计算负 Pearson 相关系数（直接优化收益 IC 与横截面排序能力）。"""
    if pred.size(0) < 8:
        return pred.new_tensor(0.0)
    p = pred - pred.mean(dim=0, keepdim=True)
    t = target - target.mean(dim=0, keepdim=True)
    num = (p * t).sum(dim=0)
    den = torch.sqrt((p.pow(2).sum(dim=0) + 1e-6) * (t.pow(2).sum(dim=0) + 1e-6))
    corr = (num / den).clamp(-1.0, 1.0)
    return (1.0 - corr).mean()


def _pairwise_rank_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Batch 内成对排序损失（Logistic Pairwise Ranking），直接提升 Top-K 选股 RankIC。"""
    n = pred.size(0)
    if n < 16:
        return pred.new_tensor(0.0)
    # 采样最多 64 行防止 O(N^2) 显存浪费
    if n > 64:
        idx = torch.randperm(n, device=pred.device)[:64]
        p = pred[idx]
        t = target[idx]
    else:
        p = pred
        t = target
    # 对末步与首步分别计算排序
    losses = []
    for h in (0, p.size(1) - 1):
        dp = p[:, h].unsqueeze(1) - p[:, h].unsqueeze(0)
        dt = t[:, h].unsqueeze(1) - t[:, h].unsqueeze(0)
        mask = dt > 0.25  # 仅对真实收益差异 > 0.25% 的样本对施加强约束
        if mask.any():
            losses.append(F.softplus(-dp[mask]).mean())
    if not losses:
        return pred.new_tensor(0.0)
    return torch.stack(losses).mean()


def _composite_loss(
    out: dict[str, torch.Tensor],
    y_ret: torch.Tensor,
    y_dir: torch.Tensor,
    weights: dict[str, float],
) -> torch.Tensor:
    """L1/MAPE + IC + 排序协同复合损失（百分比收益尺度 × 100）。"""
    pred_pct = out["pred_return"] * 100.0
    y_pct = y_ret * 100.0
    q10_pct = out["q10"] * 100.0
    q90_pct = out["q90"] * 100.0

    loss_l1 = F.smooth_l1_loss(pred_pct, y_pct, beta=0.25)
    loss_ic = _batch_ic_loss(pred_pct, y_pct)
    loss_rank = _pairwise_rank_loss(pred_pct, y_pct)
    loss_q = 0.5 * (_pinball_loss(q10_pct, y_pct, 0.10) + _pinball_loss(q90_pct, y_pct, 0.90))

    y_dir_smooth = y_dir * 0.94 + 0.03
    loss_dir = F.binary_cross_entropy_with_logits(out["dir_logit"], y_dir_smooth)

    if pred_pct.size(1) > 1:
        loss_diff = F.smooth_l1_loss(pred_pct[:, 1:] - pred_pct[:, :-1], y_pct[:, 1:] - y_pct[:, :-1], beta=0.25)
    else:
        loss_diff = pred_pct.new_tensor(0.0)

    return (
        weights.get("smooth_l1", weights.get("huber", 1.0)) * loss_l1
        + weights.get("ic", 0.45) * loss_ic
        + weights.get("rank", 0.25) * loss_rank
        + weights.get("quantile", 0.35) * loss_q
        + weights.get("direction", 0.30) * loss_dir
        + weights.get("diff", 0.15) * loss_diff
    )


def _build_torch_model(model_type: str, num_features: int, seq_len: int, horizon: int, cfg: AppConfig) -> nn.Module:
    m_cfg = cfg.models.get(model_type, {})
    if model_type == "patchtst":
        return PatchTSTForecaster(
            num_features=num_features,
            seq_len=seq_len,
            horizon=horizon,
            patch_len=int(m_cfg.get("patch_len", 8)),
            stride=int(m_cfg.get("stride", 4)),
            d_model=int(m_cfg.get("d_model", 128)),
            nhead=int(m_cfg.get("nhead", 4)),
            num_layers=int(m_cfg.get("num_layers", 3)),
            dropout=float(m_cfg.get("dropout", 0.25)),
        )
    if model_type == "itransformer":
        return ITransformerForecaster(
            num_features=num_features,
            seq_len=seq_len,
            horizon=horizon,
            d_model=int(m_cfg.get("d_model", 96)),
            nhead=int(m_cfg.get("nhead", 4)),
            num_layers=int(m_cfg.get("num_layers", 2)),
            dropout=float(m_cfg.get("dropout", 0.25)),
        )
    if model_type == "bigru_attn":
        return BiGRUAttentionForecaster(
            num_features=num_features,
            seq_len=seq_len,
            horizon=horizon,
            hidden_size=int(m_cfg.get("hidden_size", 112)),
            num_layers=int(m_cfg.get("num_layers", 2)),
            nhead=int(m_cfg.get("nhead", 4)),
            dropout=float(m_cfg.get("dropout", 0.25)),
        )
    raise ValueError(f"不支持的 PyTorch 模型类型: {model_type}")


def log_memory_usage(tag: str) -> tuple[float, float]:
    """读取当前进程 RSS 与系统可用物理内存（GB），防 OOM 监控。"""
    rss_gb, avail_gb = 0.0, 0.0
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss_gb = int(line.split()[1]) / (1024 * 1024)
                break
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                avail_gb = int(line.split()[1]) / (1024 * 1024)
                break
    except Exception:
        pass
    logger.info("[MEM] %s | VmRSS=%.2fGB | MemAvail=%.2fGB", tag, rss_gb, avail_gb)
    return rss_gb, avail_gb


@torch.no_grad()
def _predict_torch(
    model: nn.Module,
    split,
    device: torch.device,
    batch_size: int = 512,
) -> dict[str, np.ndarray]:
    """按批低内存推理（绝不一次性展开全量 3D 张量）。"""
    model.eval()
    preds, q10s, q90s, probs = [], [], [], []
    for xb_np in split.iter_x_batches(batch_size=batch_size):
        xb = torch.from_numpy(xb_np).to(device, non_blocking=False)
        out = model(xb)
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


def _gpu_mem_mb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return round(float(torch.cuda.memory_allocated(device) / (1024 * 1024)), 1)
    return 0.0


def _make_run_id(model_type: str, timeframe: str, scope: str, target_symbol: str | None) -> str:
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = target_symbol if (scope == "single" and target_symbol) else "multi"
    return f"{model_type}_{timeframe}_{tag}_{ts}"


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


class QuantTrainer:
    """统一执行多周期数据加载、特征切分、6 大异构模型训练与 Stacking 校准融合。"""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        ensure_directories(cfg)
        self.fetcher = MarketDataFetcher(cfg)
        self.models_dir = cfg.paths.models_dir

    def _resolve_device(self, use_gpu: bool) -> torch.device:
        if use_gpu and torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")

    def _prepare_dataset(
        self,
        timeframe: str,
        scope: str,
        target_symbol: str | None,
        symbols: list[str] | None,
        seq_len: int,
        horizon: int,
    ) -> PreparedDataset:
        tf = normalize_timeframe(timeframe)
        market_df = self.fetcher.load_market_index_df()
        stock_dfs: dict = {}

        if scope == "single":
            if not target_symbol:
                raise ValueError("单股训练模式必须指定 target_symbol")
            code6, _ = normalize_symbol(target_symbol)
            stock_dfs[code6] = self.fetcher.load_stock_df(code6, timeframe=tf)
        else:
            stock_dfs = self.fetcher.load_all_local_dfs(timeframe=tf, symbols=symbols)

        if not stock_dfs:
            raise ValueError(f"本地没有可用的 {tf} 行情数据，请先在数据页面抓取")

        daily_stock_dfs = None
        if tf != "1d":
            daily_stock_dfs = self.fetcher.load_all_local_dfs(timeframe="1d", symbols=list(stock_dfs.keys()))

        # 实证结论：日线采用 5 年全量同分布 63 维纯净特征（避免仅 2 年覆盖的 30m 聚合列造成前 3 年补 0 协变量偏移）
        return build_dataset(
            stock_dfs=stock_dfs,
            market_df=market_df,
            seq_len=seq_len,
            horizon=horizon,
            warmup_bars=self.cfg.features.warmup_bars,
            train_ratio=self.cfg.split.train_ratio,
            val_ratio=self.cfg.split.val_ratio,
            clip_value=self.cfg.features.clip_value,
            timeframe=tf,
            daily_stock_dfs=daily_stock_dfs,
            intraday_stock_dfs=None,
        )

    def _train_torch_model(
        self,
        model_type: str,
        ds: PreparedDataset,
        timeframe: str,
        scope: str,
        target_symbol: str | None,
        epochs: int,
        batch_size: int,
        lr: float,
        use_gpu: bool,
        progress_callback: Callable[[dict], None] | None,
        cancel_event: threading.Event | None,
    ) -> tuple[dict, dict[str, np.ndarray], dict[str, np.ndarray]]:
        set_seed(self.cfg.training.seed + (0 if model_type == "patchtst" else 17 if model_type == "itransformer" else 31))
        device = self._resolve_device(use_gpu)
        use_amp = device.type == "cuda" and self.cfg.training.use_amp

        num_features = ds.scaled_matrices[0].shape[1]
        model = _build_torch_model(model_type, num_features, ds.seq_len, ds.horizon, self.cfg).to(device)
        ema_model = copy.deepcopy(model).to(device)
        ema_decay = float(self.cfg.training.ema_decay)

        eff_batch = max(16, min(batch_size, len(ds.train)))
        train_ds = ds.train.make_torch_dataset(noise_std=0.02)
        train_loader = DataLoader(
            train_ds,
            batch_size=eff_batch,
            shuffle=True,
            num_workers=0,
            pin_memory=False,
            drop_last=False,
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=self.cfg.training.weight_decay)
        warmup_ep = min(max(1, self.cfg.training.warmup_epochs), max(1, epochs // 4))

        def _lr_lambda(ep_idx: int) -> float:
            if ep_idx < warmup_ep:
                return float(ep_idx + 1) / float(warmup_ep)
            prog = float(ep_idx - warmup_ep) / max(1.0, float(epochs - warmup_ep))
            return 0.03 + 0.97 * 0.5 * (1.0 + float(np.cos(np.pi * prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        loss_weights = self.cfg.training.loss_weights
        patience = self.cfg.training.early_stopping_patience
        best_val_loss = float("inf")
        best_state = None
        no_improve = 0
        history: list[dict] = []

        t0 = time.time()
        device_label = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        if progress_callback:
            rss, avail = log_memory_usage(f"start_{model_type}")
            progress_callback(
                {
                    "type": "log",
                    "level": "info",
                    "message": (
                        f"[{timeframe}] 开始训练 {MODEL_DISPLAY_NAMES[model_type]} | 设备={device_label} | "
                        f"train={len(ds.train)}, val={len(ds.val)}, test={len(ds.test)} | "
                        f"VmRSS={rss:.2f}GB Avail={avail:.2f}GB"
                    ),
                }
            )

        for epoch in range(1, epochs + 1):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("训练任务已被用户取消")

            model.train()
            batch_losses: list[float] = []
            for xb, yb_ret, yb_dir in train_loader:
                xb = xb.to(device, non_blocking=False)
                yb_ret = yb_ret.to(device, non_blocking=False)
                yb_dir = yb_dir.to(device, non_blocking=False)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out = model(xb)
                    loss = _composite_loss(out, yb_ret, yb_dir, loss_weights)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg.training.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()

                # 更新 EMA 权重
                with torch.no_grad():
                    for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                        p_ema.data.mul_(ema_decay).add_(p_cur.data, alpha=1.0 - ema_decay)

                batch_losses.append(float(loss.detach().cpu().item()))

            scheduler.step()
            train_loss = float(np.mean(batch_losses)) if batch_losses else 0.0

            # 前期用原始权重，中后期评估 EMA 权重取更稳泛化
            eval_net = ema_model if epoch >= 3 else model
            val_preds = _predict_torch(eval_net, ds.val, device=device)
            with torch.no_grad():
                v_out = {
                    "pred_return": torch.from_numpy(val_preds["pred_return"]),
                    "q10": torch.from_numpy(val_preds["q10"]),
                    "q90": torch.from_numpy(val_preds["q90"]),
                    "dir_logit": torch.logit(torch.from_numpy(np.clip(val_preds["up_prob"], 1e-5, 1.0 - 1e-5))),
                }
                val_loss = float(
                    _composite_loss(
                        v_out, torch.from_numpy(ds.val.y_ret), torch.from_numpy(ds.val.y_dir), loss_weights
                    ).item()
                )
            val_m = compute_metrics(
                val_preds["pred_return"],
                ds.val.y_ret,
                ds.val.base_close,
                q10=val_preds["q10"],
                q90=val_preds["q90"],
                up_prob=val_preds["up_prob"],
            )

            improved = val_loss < best_val_loss - 1e-5
            if improved:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            elapsed = round(time.time() - t0, 1)
            mem_mb = _gpu_mem_mb(device)
            point = {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_da": val_m["dir_acc_mean"],
                "val_ic": val_m["ic"],
                "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
                "gpu_mem_mb": mem_mb,
                "elapsed_sec": elapsed,
            }
            history.append(point)

            if progress_callback:
                progress_callback(
                    {
                        "type": "epoch",
                        "model": model_type,
                        "epoch": epoch,
                        "total_epochs": epochs,
                        "message": (
                            f"[{model_type}/{timeframe}] Ep {epoch}/{epochs} | "
                            f"tr={train_loss:.3f} va={val_loss:.3f} | "
                            f"MAPE={val_m['mape']:.3f}% DA={val_m['dir_acc_mean']:.2f}% IC={val_m['ic']:.3f}"
                        ),
                        **point,
                    }
                )

            if no_improve >= patience and epoch >= max(8, patience):
                if progress_callback:
                    progress_callback(
                        {
                            "type": "log",
                            "level": "info",
                            "message": f"[{model_type}] 连续 {patience} 轮未提升，触发早停（最佳轮次 {epoch - patience}）",
                        }
                    )
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.to(device)

        val_out = _predict_torch(model, ds.val, device=device)
        test_out = _predict_torch(model, ds.test, device=device)

        val_metrics = compute_metrics(
            val_out["pred_return"], ds.val.y_ret, ds.val.base_close, val_out["q10"], val_out["q90"], val_out["up_prob"]
        )
        test_metrics = compute_metrics(
            test_out["pred_return"], ds.test.y_ret, ds.test.base_close, test_out["q10"], test_out["q90"], test_out["up_prob"]
        )
        baseline_metrics = compute_naive_baseline(ds.test.y_ret, ds.test.base_close)
        diversity = compute_prediction_diversity(test_out["pred_return"], ds.test.dates, ds.test.symbols)

        net_bt: dict = {}
        if scope == "multi" and len(ds.symbols) >= 5 and timeframe == "1d":
            market_df = self.fetcher.load_market_index_df()
            rv_idx = ds.feature_names.index("rvol_20")
            test_vols = np.array([ds.scaled_matrices[int(si)][int(et), rv_idx] for si, et in zip(ds.test.sym_idx, ds.test.end_t)])
            test_vols = np.exp(np.clip(test_vols, -2.0, 2.0)) * 0.02
            sp = StrategyParams(top_k=8, rebal_every=5, w_ret=0.7, w_prob=0.3, inv_vol_weight=True, use_regime_filter=False)
            net_bt = evaluate_net_return_strategy(
                ds.test.dates, ds.test.symbols, test_out["pred_return"], ds.test.y_ret[:, 0],
                test_out["up_prob"], test_out["q10"], test_out["q90"], market_df=market_df, vols=test_vols, params=sp,
            )

        run_id = _make_run_id(model_type, timeframe, scope, target_symbol)
        run_dir = self.models_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), run_dir / "model.pt")
        _write_json(run_dir / "scaler.json", ds.scaler.to_dict())

        m_cfg = self.cfg.models.get(model_type, {})
        manifest = {
            "run_id": run_id,
            "created_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model_type": model_type,
            "display_name": MODEL_DISPLAY_NAMES[model_type],
            "timeframe": timeframe,
            "scope": scope,
            "target_symbol": target_symbol if scope == "single" else None,
            "symbols": ds.symbols,
            "num_features": int(num_features),
            "feature_names": ds.feature_names,
            "seq_len": int(ds.seq_len),
            "horizon": int(ds.horizon),
            "hyperparams": {
                "epochs": int(epochs),
                "batch_size": int(eff_batch),
                "lr": float(lr),
                "weight_decay": float(self.cfg.training.weight_decay),
                **m_cfg,
            },
            "device": device_label,
            "duration_sec": round(time.time() - t0, 1),
            "split_dates": {
                "train_end": ds.train_end_date,
                "val_start": ds.val_start_date,
                "val_end": ds.val_end_date,
                "test_start": ds.test_start_date,
            },
            "train_history": history,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "baseline_metrics": baseline_metrics,
            "diversity": diversity,
            "net_backtest": net_bt,
            "feature_importance": [],
        }
        _write_json(run_dir / "manifest.json", manifest)

        del model, ema_model, optimizer, scheduler, train_loader, train_ds, best_state
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        return manifest, val_out, test_out

    def _train_tree_model(
        self,
        model_type: str,
        ds: PreparedDataset,
        tab,
        timeframe: str,
        scope: str,
        target_symbol: str | None,
        use_gpu: bool,
        progress_callback: Callable[[dict], None] | None,
    ) -> tuple[dict, dict[str, np.ndarray], dict[str, np.ndarray]]:
        t0 = time.time()
        m_cfg = self.cfg.models.get(model_type, {})
        seed = self.cfg.training.seed

        if progress_callback:
            progress_callback(
                {
                    "type": "log",
                    "level": "info",
                    "message": (
                        f"[{timeframe}] 开始训练 {MODEL_DISPLAY_NAMES[model_type]} | "
                        f"表格维度={tab.X_train.shape[1]} | train={len(tab.X_train)}"
                    ),
                }
            )

        if model_type == "lightgbm":
            forecaster = LightGBMForecaster(
                horizon=ds.horizon,
                n_estimators=int(m_cfg.get("n_estimators", 900)),
                learning_rate=float(m_cfg.get("learning_rate", 0.025)),
                max_depth=int(m_cfg.get("max_depth", 6)),
                num_leaves=int(m_cfg.get("num_leaves", 31)),
                subsample=float(m_cfg.get("subsample", 0.8)),
                colsample_bytree=float(m_cfg.get("colsample_bytree", 0.55)),
                reg_alpha=float(m_cfg.get("reg_alpha", 1.5)),
                reg_lambda=float(m_cfg.get("reg_lambda", 5.0)),
                min_child_samples=int(m_cfg.get("min_child_samples", 60)),
                early_stopping_rounds=int(m_cfg.get("early_stopping_rounds", 50)),
                seed=seed,
            )
            pkl_name = "lgbm_models.pkl"
            dev_label = "CPU (multi-thread)"
        elif model_type == "xgboost":
            forecaster = XGBoostForecaster(
                horizon=ds.horizon,
                n_estimators=int(m_cfg.get("n_estimators", 900)),
                learning_rate=float(m_cfg.get("learning_rate", 0.025)),
                max_depth=int(m_cfg.get("max_depth", 5)),
                subsample=float(m_cfg.get("subsample", 0.8)),
                colsample_bytree=float(m_cfg.get("colsample_bytree", 0.55)),
                reg_alpha=float(m_cfg.get("reg_alpha", 1.5)),
                reg_lambda=float(m_cfg.get("reg_lambda", 5.0)),
                min_child_weight=float(m_cfg.get("min_child_weight", 20.0)),
                early_stopping_rounds=int(m_cfg.get("early_stopping_rounds", 50)),
                seed=seed,
                use_gpu=use_gpu,
            )
            pkl_name = "xgb_models.pkl"
            dev_label = (
                f"{torch.cuda.get_device_name(0)} (CUDA)"
                if forecaster.device == "cuda" and torch.cuda.is_available()
                else "CPU (hist)"
            )
        elif model_type == "catboost":
            forecaster = CatBoostForecaster(
                horizon=ds.horizon,
                iterations=int(m_cfg.get("iterations", 900)),
                learning_rate=float(m_cfg.get("learning_rate", 0.03)),
                depth=int(m_cfg.get("depth", 6)),
                l2_leaf_reg=float(m_cfg.get("l2_leaf_reg", 5.0)),
                early_stopping_rounds=int(m_cfg.get("early_stopping_rounds", 50)),
                seed=seed,
            )
            pkl_name = "catboost_models.pkl"
            dev_label = "CPU (symmetric trees)"
        else:
            raise ValueError(f"不支持的树模型: {model_type}")

        raw_hist = forecaster.fit(
            tab.X_train,
            ds.train.y_ret,
            ds.train.y_dir,
            tab.X_val,
            ds.val.y_ret,
            ds.val.y_dir,
            feature_names=tab.feature_names,
            progress_callback=progress_callback,
        )

        val_out = forecaster.predict(tab.X_val)
        test_out = forecaster.predict(tab.X_test)
        val_metrics = compute_metrics(
            val_out["pred_return"], ds.val.y_ret, ds.val.base_close, val_out["q10"], val_out["q90"], val_out["up_prob"]
        )
        test_metrics = compute_metrics(
            test_out["pred_return"], ds.test.y_ret, ds.test.base_close, test_out["q10"], test_out["q90"], test_out["up_prob"]
        )
        baseline_metrics = compute_naive_baseline(ds.test.y_ret, ds.test.base_close)
        diversity = compute_prediction_diversity(test_out["pred_return"], ds.test.dates, ds.test.symbols)

        net_bt: dict = {}
        if scope == "multi" and len(ds.symbols) >= 5 and timeframe == "1d":
            market_df = self.fetcher.load_market_index_df()
            rv_idx = ds.feature_names.index("rvol_20")
            test_vols = np.array([ds.scaled_matrices[int(si)][int(et), rv_idx] for si, et in zip(ds.test.sym_idx, ds.test.end_t)])
            test_vols = np.exp(np.clip(test_vols, -2.0, 2.0)) * 0.02
            sp = StrategyParams(top_k=8, rebal_every=5, w_ret=0.7, w_prob=0.3, inv_vol_weight=True, use_regime_filter=False)
            net_bt = evaluate_net_return_strategy(
                ds.test.dates, ds.test.symbols, test_out["pred_return"], ds.test.y_ret[:, 0],
                test_out["up_prob"], test_out["q10"], test_out["q90"], market_df=market_df, vols=test_vols, params=sp,
            )

        run_id = _make_run_id(model_type, timeframe, scope, target_symbol)
        run_dir = self.models_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        forecaster.save(run_dir / pkl_name)
        _write_json(run_dir / "scaler.json", ds.scaler.to_dict())

        history = [
            {"epoch": s, "train_loss": 0.0, "val_loss": r, "val_da": da, "val_ic": 0.0}
            for s, r, da in zip(raw_hist["step"], raw_hist["val_rmse"], raw_hist["val_da"])
        ]
        manifest = {
            "run_id": run_id,
            "created_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model_type": model_type,
            "display_name": MODEL_DISPLAY_NAMES[model_type],
            "timeframe": timeframe,
            "scope": scope,
            "target_symbol": target_symbol if scope == "single" else None,
            "symbols": ds.symbols,
            "num_features": int(ds.scaled_matrices[0].shape[1]),
            "feature_names": ds.feature_names,
            "seq_len": int(ds.seq_len),
            "horizon": int(ds.horizon),
            "hyperparams": dict(m_cfg),
            "device": dev_label,
            "duration_sec": round(time.time() - t0, 1),
            "split_dates": {
                "train_end": ds.train_end_date,
                "val_start": ds.val_start_date,
                "val_end": ds.val_end_date,
                "test_start": ds.test_start_date,
            },
            "train_history": history,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "baseline_metrics": baseline_metrics,
            "diversity": diversity,
            "net_backtest": net_bt,
            "feature_importance": forecaster.feature_importance,
        }
        _write_json(run_dir / "manifest.json", manifest)
        del forecaster
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return manifest, val_out, test_out

    def run_training(
        self,
        model_types: list[str] | None = None,
        timeframe: str | None = None,
        scope: str = "multi",
        target_symbol: str | None = None,
        symbols: list[str] | None = None,
        seq_len: int | None = None,
        horizon: int | None = None,
        epochs: int | None = None,
        batch_size: int | None = None,
        lr: float | None = None,
        use_gpu: bool | None = None,
        progress_callback: Callable[[dict], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[dict]:
        tf = normalize_timeframe(timeframe or self.cfg.data.default_timeframe)
        req_models = [m.lower() for m in (model_types or list(SUPPORTED_MODELS))]
        want_ensemble = "ensemble" in req_models
        base_models = [m for m in req_models if m in (*TORCH_MODELS, *TREE_MODELS)]
        if want_ensemble and not base_models:
            base_models = list(TORCH_MODELS) + list(TREE_MODELS)
        if not base_models:
            raise ValueError(f"未指定有效模型类型，可选: {SUPPORTED_MODELS}")

        seq_l = int(seq_len or self.cfg.features.seq_len)
        hor = int(horizon or self.cfg.features.horizon)
        ep = int(epochs or self.cfg.training.epochs)
        bs = int(batch_size or self.cfg.training.batch_size)
        learning_rate = float(lr or self.cfg.training.lr)
        gpu_flag = self.cfg.training.use_gpu if use_gpu is None else bool(use_gpu)

        if progress_callback:
            progress_callback(
                {
                    "type": "log",
                    "level": "info",
                    "message": f"正在构建 [{tf}] 严格因果数据集（scope={scope}, seq_len={seq_l}, horizon={hor}）...",
                }
            )
        ds = self._prepare_dataset(
            timeframe=tf, scope=scope, target_symbol=target_symbol, symbols=symbols, seq_len=seq_l, horizon=hor
        )
        if progress_callback:
            rss, avail = log_memory_usage("dataset_ready")
            progress_callback(
                {
                    "type": "log",
                    "level": "info",
                    "message": (
                        f"数据集就绪 [{tf}]：{len(ds.symbols)} 股 | {len(ds.feature_names)} 维因果特征 | "
                        f"Train≤{ds.train_end_date} ({len(ds.train)}) | "
                        f"Val ({len(ds.val)}) | Test≥{ds.test_start_date} ({len(ds.test)}) | "
                        f"VmRSS={rss:.2f}GB Avail={avail:.2f}GB"
                    ),
                }
            )

        manifests: list[dict] = []
        val_preds: dict[str, dict[str, np.ndarray]] = {}
        test_preds: dict[str, dict[str, np.ndarray]] = {}
        member_run_ids: dict[str, str] = {}
        feature_imp: list[dict] = []

        # 树模型先集中训练并立即释放 tab 矩阵，再跑深度模型，最大化降低内存峰值
        ordered_models = [m for m in base_models if m in TREE_MODELS] + [m for m in base_models if m in TORCH_MODELS]
        tab = build_tabular_features(ds) if any(m in TREE_MODELS for m in ordered_models) else None

        for mtype in ordered_models:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("训练任务已被用户取消")

            if mtype in TREE_MODELS:
                man, vp, tp = self._train_tree_model(
                    mtype, ds, tab, tf, scope, target_symbol, gpu_flag, progress_callback
                )
                if not feature_imp or mtype == "lightgbm":
                    feature_imp = man.get("feature_importance", [])
            else:
                if tab is not None:
                    del tab
                    tab = None
                    gc.collect()
                man, vp, tp = self._train_torch_model(
                    mtype, ds, tf, scope, target_symbol, ep, bs, learning_rate, gpu_flag, progress_callback, cancel_event
                )
            manifests.append(man)
            val_preds[mtype] = vp
            test_preds[mtype] = tp
            member_run_ids[mtype] = man["run_id"]

            if progress_callback:
                tm = man["test_metrics"]
                div = man["diversity"]
                progress_callback(
                    {
                        "type": "model_done",
                        "model": mtype,
                        "run_id": man["run_id"],
                        "message": (
                            f"✔ [{tf}] {man['display_name']} 完成 | "
                            f"MAPE={tm['mape']:.3f}% (Skill {tm['mape_skill_pct']:+.2f}%) | "
                            f"DA={tm['dir_acc_mean']:.2f}% (Top30={tm['high_conf_da_30']:.2f}%) | "
                            f"IC={tm['ic']:.3f} | 相关={div['mean_pairwise_corr']:.3f}"
                        ),
                        "manifest": man,
                    }
                )

        if want_ensemble and len(val_preds) >= 2:
            stack_meta = fit_stacking_calibrator(val_preds, ds.val.y_ret, ds.val.y_dir)
            weights = stack_meta["weights"]
            thresholds = stack_meta["thresholds"]
            ens_val = predict_with_ensemble(val_preds, weights, stacking_meta=stack_meta)
            ens_test = predict_with_ensemble(test_preds, weights, stacking_meta=stack_meta)

            val_metrics = compute_metrics(
                ens_val["pred_return"],
                ds.val.y_ret,
                ds.val.base_close,
                ens_val["q10"],
                ens_val["q90"],
                ens_val["up_prob"],
                thresholds=thresholds,
            )
            test_metrics = compute_metrics(
                ens_test["pred_return"],
                ds.test.y_ret,
                ds.test.base_close,
                ens_test["q10"],
                ens_test["q90"],
                ens_test["up_prob"],
                thresholds=thresholds,
            )
            baseline_metrics = compute_naive_baseline(ds.test.y_ret, ds.test.base_close)
            diversity = compute_prediction_diversity(ens_test["pred_return"], ds.test.dates, ds.test.symbols)

            ens_bt: dict = {}
            if scope == "multi" and len(ds.symbols) >= 5 and tf == "1d":
                market_df = self.fetcher.load_market_index_df()
                rv_idx = ds.feature_names.index("rvol_20")
                test_vols = np.array([ds.scaled_matrices[int(si)][int(et), rv_idx] for si, et in zip(ds.test.sym_idx, ds.test.end_t)])
                test_vols = np.exp(np.clip(test_vols, -2.0, 2.0)) * 0.02
                sp = StrategyParams(top_k=8, rebal_every=5, w_ret=0.7, w_prob=0.3, inv_vol_weight=True, use_regime_filter=False)
                ens_bt = evaluate_net_return_strategy(
                    ds.test.dates, ds.test.symbols, ens_test["pred_return"], ds.test.y_ret[:, 0],
                    ens_test["up_prob"], ens_test["q10"], ens_test["q90"], market_df=market_df, vols=test_vols, params=sp,
                )

            run_id = _make_run_id("ensemble", tf, scope, target_symbol)
            run_dir = self.models_dir / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            _write_json(
                run_dir / "ensemble.json",
                {"weights": weights, "members": member_run_ids, "stacking_meta": stack_meta},
            )
            _write_json(run_dir / "scaler.json", ds.scaler.to_dict())

            manifest = {
                "run_id": run_id,
                "created_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "model_type": "ensemble",
                "display_name": MODEL_DISPLAY_NAMES["ensemble"],
                "timeframe": tf,
                "scope": scope,
                "target_symbol": target_symbol if scope == "single" else None,
                "symbols": ds.symbols,
                "num_features": int(len(ds.feature_names)),
                "feature_names": ds.feature_names,
                "seq_len": int(ds.seq_len),
                "horizon": int(ds.horizon),
                "hyperparams": {
                    "weights": weights,
                    "shrinkage": stack_meta["shrinkage"],
                    "thresholds": thresholds,
                    "members": member_run_ids,
                },
                "members": member_run_ids,
                "weights": weights,
                "device": "Hybrid (Stacking)",
                "duration_sec": round(sum(m["duration_sec"] for m in manifests), 1),
                "split_dates": {
                    "train_end": ds.train_end_date,
                    "val_start": ds.val_start_date,
                    "val_end": ds.val_end_date,
                    "test_start": ds.test_start_date,
                },
                "train_history": [],
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "baseline_metrics": baseline_metrics,
                "diversity": diversity,
                "net_backtest": ens_bt,
                "feature_importance": feature_imp,
            }
            _write_json(run_dir / "manifest.json", manifest)
            manifests.append(manifest)
            if progress_callback:
                progress_callback(
                    {
                        "type": "model_done",
                        "model": "ensemble",
                        "run_id": run_id,
                        "message": (
                            f"✔ [{tf}] Stacking 融合完成 | 权重={weights} | 收缩={stack_meta['shrinkage']} | "
                            f"MAPE={test_metrics['mape']:.3f}% (Skill {test_metrics['mape_skill_pct']:+.2f}%) | "
                            f"DA={test_metrics['dir_acc_mean']:.2f}% (Top30={test_metrics['high_conf_da_30']:.2f}%) | "
                            f"IC={test_metrics['ic']:.3f}"
                        ),
                        "manifest": manifest,
                    }
                )

        return manifests


def list_model_runs(models_dir: Path, timeframe: str | None = None) -> list[dict]:
    if not models_dir.exists():
        return []
    tf_filter = normalize_timeframe(timeframe) if timeframe else None
    runs: list[dict] = []
    for p in models_dir.glob("*/manifest.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("run_id"):
                data.setdefault("timeframe", "1d")
                if tf_filter and normalize_timeframe(data["timeframe"]) != tf_filter:
                    continue
                runs.append(data)
        except Exception as exc:
            logger.warning("读取模型清单失败 %s: %s", p, exc)
    runs.sort(key=lambda x: str(x.get("created_at", "")), reverse=True)
    return runs


def load_run_manifest(models_dir: Path, run_id: str) -> dict:
    p = models_dir / run_id / "manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"未找到模型记录: {run_id}")
    data = json.loads(p.read_text(encoding="utf-8"))
    data.setdefault("timeframe", "1d")
    return data


def delete_model_run(models_dir: Path, run_id: str) -> bool:
    p = models_dir / run_id
    if not p.exists() or not p.is_dir():
        return False
    if p.resolve().parent != models_dir.resolve():
        raise ValueError("非法的模型 run_id")
    shutil.rmtree(p)
    return True
