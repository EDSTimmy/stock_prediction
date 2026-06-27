#!/usr/bin/env python
# coding: utf-8
"""
高效批量预测：一次加载模型，逐只预测并汇总统计
"""
import sys
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import torch
from stock_prediction.predict import (
    _init_models, predict, parser, DefaultArgs, args as predict_args,
    device as predict_device,
)

# 获取所有股票
STOCK_DAILY = ROOT / "stock_daily"
OUTPUT = ROOT / "output"
codes = sorted([p.stem for p in STOCK_DAILY.glob("*.csv")])

MODEL = "hybrid"

# 全局参数设置
global_args = parser.parse_args([])
global_args.model = MODEL
global_args.cpu = 1  # CPU 模式，避免 GPU 阻塞
global_args.test_gpu = 0
global_args.plot_days = 0

# 注入参数
for attr in vars(global_args):
    setattr(predict_args, attr, getattr(global_args, attr))

print(f"📊 共 {len(codes)} 只股票: {codes}\n")

all_metrics = []

for idx, code in enumerate(codes, 1):
    print(f"{'='*50}")
    print(f"[{idx}/{len(codes)}] 预测 {code} ...")
    
    try:
        # 重新初始化参数
        for attr in vars(global_args):
            setattr(predict_args, attr, getattr(global_args, attr))
        predict_args.test_code = code
        
        # 初始化模型
        _init_models(code)
        
        # 预测
        result = predict([code])
        
        # 找最新 metrics
        metrics_files = sorted(
            OUTPUT.glob(f"metrics_{code}_{MODEL.upper()}*.json"),
            key=lambda p: p.stat().st_mtime, reverse=True
        )
        if metrics_files:
            with open(metrics_files[0], "r", encoding="utf-8") as f:
                m = json.load(f)
            all_metrics.append(m)
            close = m.get("regression", {}).get("Close", {})
            rmse = close.get("rmse", float("nan"))
            mape = close.get("mape", float("nan"))
            print(f"  ✅ Close RMSE={rmse:.4f}  MAPE={mape:.4%}")
        else:
            print(f"  ⚠ 无 metrics")
            all_metrics.append({"code": code, "error": "no_metrics"})
    except Exception as e:
        print(f"  ❌ 失败: {e}")
        all_metrics.append({"code": code, "error": str(e)})

# ========== 汇总 ==========
print(f"\n{'='*60}")
print("📊 全量预测准确度汇总")
print(f"{'='*60}")

valid = [m for m in all_metrics if "error" not in m]

# 按指标汇总
summary = defaultdict(list)
for m in valid:
    reg = m.get("regression", {})
    for col in ["Open", "High", "Low", "Close"]:
        c = reg.get(col, {})
        for metric in ["rmse", "mape", "mae"]:
            v = c.get(metric)
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                summary[f"{col}_{metric}"].append(v)

if summary:
    print(f"\n{'指标':<25} {'均值':>12} {'中位数':>10} {'最小':>12} {'最大':>12} {'样本':>6}")
    print("-"*72)
    for k in sorted(summary.keys()):
        vals = summary[k]
        mean_v = np.mean(vals)
        med_v = np.median(vals)
        min_v = np.min(vals)
        max_v = np.max(vals)
        print(f"{k:<25} {mean_v:>12.4f} {med_v:>10.4f} {min_v:>12.4f} {max_v:>12.4f} {len(vals):>6}")

# 逐股明细
print(f"\n{'代码':<10} {'Close RMSE':>12} {'Close MAPE':>12} {'Close MAE':>12}")
print("-"*48)
for m in valid:
    code = m.get("meta", {}).get("symbol", "?")
    close = m.get("regression", {}).get("Close", {})
    rmse = close.get("rmse", float("nan"))
    mape = close.get("mape", float("nan"))
    mae = close.get("mae", float("nan"))
    print(f"{code:<10} {rmse:>12.4f} {mape:>11.4%} {mae:>12.4f}")

# 保存汇总
summary_path = OUTPUT / f"batch_summary_{MODEL}.json"
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump({
        "model": MODEL,
        "total": len(codes),
        "valid": len(valid),
        "summary": {k: {"mean": float(np.mean(v)), "median": float(np.median(v)),
                         "min": float(np.min(v)), "max": float(np.max(v)), "count": len(v)}
                     for k, v in summary.items()},
        "per_stock": {c: {"close_rmse": m.get("regression",{}).get("Close",{}).get("rmse"),
                          "close_mape": m.get("regression",{}).get("Close",{}).get("mape")}
                       for c, m in zip([x.get("meta",{}).get("symbol","?") for x in valid], valid)}
    }, f, ensure_ascii=False, indent=2)

print(f"\n✅ 汇总已保存: {summary_path}")
