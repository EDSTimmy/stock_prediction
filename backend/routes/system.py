"""系统状态、多周期概览与 GPU 监控路由。"""

from __future__ import annotations

import torch
from fastapi import APIRouter

from quant_lab.config import load_config
from quant_lab.data import MarketDataFetcher
from quant_lab.training import list_model_runs

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/status")
def get_system_status() -> dict:
    cfg = load_config()
    fetcher = MarketDataFetcher(cfg)
    tfs = list(cfg.data.supported_timeframes)
    default_tf = cfg.data.default_timeframe

    tf_stats = {}
    for tf in tfs:
        stks = fetcher.list_local_stocks(timeframe=tf)
        runs = list_model_runs(cfg.paths.models_dir, timeframe=tf)
        tf_stats[tf] = {
            "stock_count": len(stks),
            "model_count": len(runs),
            "latest_date": fetcher.get_latest_date(timeframe=tf),
        }

    default_stocks = fetcher.list_local_stocks(timeframe=default_tf)
    all_runs = list_model_runs(cfg.paths.models_dir)

    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    mem_used_mb = 0.0
    mem_total_mb = 0.0
    if cuda_ok:
        try:
            free_b, total_b = torch.cuda.mem_get_info(0)
            mem_total_mb = round(total_b / (1024 * 1024), 1)
            mem_used_mb = round((total_b - free_b) / (1024 * 1024), 1)
        except Exception:
            mem_used_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
            mem_total_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)

    return {
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "gpu_mem_used_mb": mem_used_mb,
        "gpu_mem_total_mb": mem_total_mb,
        "default_timeframe": default_tf,
        "supported_timeframes": tfs,
        "timeframe_stats": tf_stats,
        "stock_count": len(default_stocks),
        "catalog_size": fetcher.catalog.size(),
        "has_market_index": fetcher.index_csv_path.exists(),
        "latest_date": fetcher.get_latest_date(timeframe=default_tf),
        "model_count": len(all_runs),
        "lookback_years": cfg.data.lookback_years,
    }
