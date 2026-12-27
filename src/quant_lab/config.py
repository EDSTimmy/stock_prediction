"""统一配置加载模块。

从 `config/config.yaml` 读取参数，并支持环境变量覆盖，禁止在代码中硬编码绝对路径。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# 默认项目根目录（基于本文件位置相对推导）
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_path(raw: str | Path, root: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (root / p).resolve()


@dataclass
class PathsConfig:
    data_dir: Path
    raw_dir: Path
    models_dir: Path
    stock_list: Path
    stock_catalog: Path
    metadata: Path
    logs_dir: Path


@dataclass
class DataConfig:
    market_index: str = "000300.SH"
    default_timeframe: str = "60m"
    supported_timeframes: list[str] = field(default_factory=lambda: ["15m", "30m", "60m", "1d"])
    timeframe_lookback_years: dict[str, float] = field(
        default_factory=lambda: {"1d": 5.0, "60m": 3.0, "30m": 2.0, "15m": 1.5}
    )
    lookback_years: int = 5
    min_bars: int = 200
    source_priority: list[str] = field(default_factory=lambda: ["baostock", "tencent", "akshare"])
    request_timeout: int = 20
    request_retries: int = 2
    continuity_tol: float = 0.01


@dataclass
class FeaturesConfig:
    seq_len: int = 60
    horizon: int = 5
    warmup_bars: int = 60
    clip_value: float = 8.0


@dataclass
class SplitConfig:
    train_ratio: float = 0.75
    val_ratio: float = 0.125


@dataclass
class TrainingConfig:
    seed: int = 42
    epochs: int = 40
    batch_size: int = 256
    lr: float = 0.0005
    weight_decay: float = 0.01
    early_stopping_patience: int = 10
    grad_clip_norm: float = 1.0
    ema_decay: float = 0.995
    warmup_epochs: int = 3
    use_gpu: bool = True
    use_amp: bool = True
    loss_weights: dict[str, float] = field(
        default_factory=lambda: {
            "smooth_l1": 1.0,
            "ic": 0.45,
            "quantile": 0.35,
            "direction": 0.30,
            "diff": 0.15,
        }
    )


@dataclass
class AppConfig:
    root_dir: Path
    paths: PathsConfig
    data: DataConfig
    features: FeaturesConfig
    split: SplitConfig
    training: TrainingConfig
    models: dict[str, dict[str, Any]] = field(default_factory=dict)


def load_config(config_path: str | Path | None = None, root_dir: Path | None = None) -> AppConfig:
    """加载 YAML 配置并应用环境变量覆盖。

    示例:
        >>> cfg = load_config()
        >>> cfg.data.lookback_years
        5
    """
    root = Path(root_dir).resolve() if root_dir else Path(os.getenv("QUANTLAB_ROOT", PROJECT_ROOT)).resolve()
    cfg_file = Path(config_path) if config_path else root / "config" / "config.yaml"

    raw: dict[str, Any] = {}
    if cfg_file.exists():
        with cfg_file.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    p_raw = raw.get("paths", {})
    paths = PathsConfig(
        data_dir=_resolve_path(os.getenv("QUANTLAB_DATA_DIR", p_raw.get("data_dir", "./data")), root),
        raw_dir=_resolve_path(os.getenv("QUANTLAB_RAW_DIR", p_raw.get("raw_dir", "./data/raw")), root),
        models_dir=_resolve_path(os.getenv("QUANTLAB_MODELS_DIR", p_raw.get("models_dir", "./models")), root),
        stock_list=_resolve_path(p_raw.get("stock_list", "./config/stock_list.txt"), root),
        stock_catalog=_resolve_path(p_raw.get("stock_catalog", "./data/stock_catalog.json"), root),
        metadata=_resolve_path(p_raw.get("metadata", "./data/metadata.json"), root),
        logs_dir=_resolve_path(p_raw.get("logs_dir", "./logs"), root),
    )

    d_raw = raw.get("data", {})
    tf_years_raw = d_raw.get("timeframe_lookback_years", {}) or {}
    tf_years = {str(k): float(v) for k, v in ({"1d": 5.0, "60m": 3.0, "30m": 2.0, "15m": 1.5} | tf_years_raw).items()}
    data_cfg = DataConfig(
        market_index=str(d_raw.get("market_index", "000300.SH")),
        default_timeframe=str(d_raw.get("default_timeframe", "60m")),
        supported_timeframes=list(d_raw.get("supported_timeframes", ["15m", "30m", "60m", "1d"])),
        timeframe_lookback_years=tf_years,
        lookback_years=int(os.getenv("QUANTLAB_LOOKBACK_YEARS", d_raw.get("lookback_years", 5))),
        min_bars=int(d_raw.get("min_bars", 200)),
        source_priority=list(d_raw.get("source_priority", ["baostock", "tencent", "akshare"])),
        request_timeout=int(d_raw.get("request_timeout", 20)),
        request_retries=int(d_raw.get("request_retries", 2)),
        continuity_tol=float(d_raw.get("continuity_tol", 0.01)),
    )

    f_raw = raw.get("features", {})
    features_cfg = FeaturesConfig(
        seq_len=int(f_raw.get("seq_len", 60)),
        horizon=int(f_raw.get("horizon", 5)),
        warmup_bars=int(f_raw.get("warmup_bars", 60)),
        clip_value=float(f_raw.get("clip_value", 8.0)),
    )

    s_raw = raw.get("split", {})
    split_cfg = SplitConfig(
        train_ratio=float(s_raw.get("train_ratio", 0.75)),
        val_ratio=float(s_raw.get("val_ratio", 0.125)),
    )

    t_raw = raw.get("training", {})
    lw_raw = t_raw.get("loss_weights", {})
    use_gpu_env = os.getenv("QUANTLAB_USE_GPU")
    use_gpu = bool(t_raw.get("use_gpu", True)) if use_gpu_env is None else use_gpu_env.lower() not in {"0", "false", "no"}

    training_cfg = TrainingConfig(
        seed=int(t_raw.get("seed", 42)),
        epochs=int(t_raw.get("epochs", 40)),
        batch_size=int(t_raw.get("batch_size", 256)),
        lr=float(t_raw.get("lr", 0.0005)),
        weight_decay=float(t_raw.get("weight_decay", 0.01)),
        early_stopping_patience=int(t_raw.get("early_stopping_patience", 10)),
        grad_clip_norm=float(t_raw.get("grad_clip_norm", 1.0)),
        ema_decay=float(t_raw.get("ema_decay", 0.995)),
        warmup_epochs=int(t_raw.get("warmup_epochs", 3)),
        use_gpu=use_gpu,
        use_amp=bool(t_raw.get("use_amp", True)),
        loss_weights={
            "smooth_l1": float(lw_raw.get("smooth_l1", lw_raw.get("huber", 1.0))),
            "ic": float(lw_raw.get("ic", 0.45)),
            "quantile": float(lw_raw.get("quantile", 0.35)),
            "direction": float(lw_raw.get("direction", 0.30)),
            "diff": float(lw_raw.get("diff", 0.15)),
        },
    )

    models_cfg = raw.get("models", {}) or {}
    return AppConfig(
        root_dir=root,
        paths=paths,
        data=data_cfg,
        features=features_cfg,
        split=split_cfg,
        training=training_cfg,
        models=models_cfg,
    )


def ensure_directories(cfg: AppConfig) -> None:
    """确保运行所需的目录均已创建。"""
    for d in (cfg.paths.data_dir, cfg.paths.raw_dir, cfg.paths.models_dir, cfg.paths.logs_dir):
        d.mkdir(parents=True, exist_ok=True)
