#!/usr/bin/env python
# coding: utf-8
"""
批量预测 + 准确度汇总脚本
遍历 stock_daily 目录下所有 CSV，调用 predict 并汇总指标
"""
import json
import subprocess
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STOCK_DAILY = ROOT / "stock_daily"
OUTPUT = ROOT / "output"
OUTPUT.mkdir(parents=True, exist_ok=True)

MODEL = "hybrid"

# 获取所有股票代码
codes = sorted([p.stem for p in STOCK_DAILY.glob("*.csv")])
print(f"📊 共 {len(codes)} 只股票: {codes}\n")

results = {}
all_metrics = []

for idx, code in enumerate(codes, 1):
    print(f"{'='*50}")
    print(f"[{idx}/{len(codes)}] 预测 {code} ...")
    
    # 调用 predict.py
    ret = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "predict.py"),
         "--model", MODEL, "--test_code", code, "--plot_days", "0"],
        capture_output=True, text=True, timeout=180,
        cwd=str(ROOT)
    )
    
    # 找最新 metrics 文件
    metrics_files = sorted(
        OUTPUT.glob(f"metrics_{code}_{MODEL.upper()}*.json"),
        key=lambda p: p.stat().st_mtime, reverse=True
    )
    
    if metrics_files:
        with open(metrics_files[0], "r", encoding="utf-8") as f:
            m = json.load(f)
        results[code] = m
        all_metrics.append(m)
        
        # 提取关键指标
        reg = m.get("regression", {})
        close = reg.get("Close", {})
        rmse = close.get("rmse", float("nan"))
        mape = close.get("mape", float("nan"))
        print(f"  ✅ {code}  Close RMSE={rmse:.4f}  MAPE={mape:.4%}")
    else:
        print(f"  ⚠ {code} 未生成 metrics")
        results[code] = {"error": "no_metrics"}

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
    print(f"\n{'指标':<25} {'均值':>12} {'中位数':>10} {'最小':>12} {'最大':>12} {'样本数':>8}")
    print("-"*72)
    for k in sorted(summary.keys()):
        vals = summary[k]
        mean_v = np.mean(vals)
        med_v = np.median(vals)
        min_v = np.min(vals)
        max_v = np.max(vals)
        print(f"{k:<25} {mean_v:>12.4f} {med_v:>10.4f} {min_v:>12.4f} {max_v:>12.4f} {len(vals):>8}")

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

# 保存
summary_path = OUTPUT / f"batch_summary_{MODEL}.json"
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump({
        "model": MODEL,
        "total": len(codes),
        "valid": len(valid),
        "summary": {k: {"mean": float(np.mean(v)), "median": float(np.median(v)), 
                         "min": float(np.min(v)), "max": float(np.max(v)), "count": len(v)}
                     for k, v in summary.items()},
        "per_stock": {c: {"close_rmse": results[c].get("regression",{}).get("Close",{}).get("rmse"),
                          "close_mape": results[c].get("regression",{}).get("Close",{}).get("mape")}
                       for c in codes if c in results}
    }, f, ensure_ascii=False, indent=2)

print(f"\n✅ 汇总已保存: {summary_path}")
