#!/usr/bin/env python
# coding: utf-8
"""
批量预测脚本：对 stock_daily 下所有股票逐一预测，汇总准确度统计
"""
import json
import os
import sys
from pathlib import Path
from collections import defaultdict

# 添加 src 路径
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
from stock_prediction.predict import main as predict_main
from stock_prediction.predict import parser as predict_parser

# ========== 配置 ==========
MODEL_NAME = "hybrid"
STOCK_DAILY = ROOT / "stock_daily"
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 获取所有股票代码
stock_codes = sorted([
    p.stem for p in STOCK_DAILY.glob("*.csv")
])

print(f"共 {len(stock_codes)} 只股票待预测: {stock_codes}")

# ========== 逐只预测 ==========
all_metrics = []
all_results = {}

for idx, code in enumerate(stock_codes, 1):
    print(f"\n{'='*50}")
    print(f"[{idx}/{len(stock_codes)}] 预测 {code} ...")
    print(f"{'='*50}")
    
    # 调用 predict（命令行方式）
    cmd = f'python "{ROOT / "scripts" / "predict.py"}" --model {MODEL_NAME} --test_code {code} --plot_days 0'
    exit_code = os.system(cmd)
    
    # 查找最新生成的 metrics 文件
    metrics_files = sorted(
        OUTPUT_DIR.glob(f"metrics_{code}_{MODEL_NAME.upper()}*.json"),
        key=lambda p: p.stat().st_mtime, reverse=True
    )
    train_metrics_files = sorted(
        OUTPUT_DIR.glob(f"metrics_train_{code}_{MODEL_NAME.upper()}*.json"),
        key=lambda p: p.stat().st_mtime, reverse=True
    )

    if metrics_files:
        with open(metrics_files[0], "r", encoding="utf-8") as f:
            metrics = json.load(f)
        all_metrics.append({"code": code, **metrics})
        all_results[code] = metrics
        print(f"  {code} metrics: {json.dumps(metrics, ensure_ascii=False, indent=2)[:300]}")
    else:
        print(f"  ⚠ {code} 未生成 metrics 文件")
        all_metrics.append({"code": code, "error": "no_metrics"})

# ========== 汇总统计 ==========
print("\n\n" + "="*60)
print("📊 预测准确度汇总统计")
print("="*60)

valid_metrics = [m for m in all_metrics if "error" not in m]

if valid_metrics:
    # 提取关键指标
    keys = ["rmse", "mape", "mae", "accuracy", "test_accuracy", "direction_accuracy"]
    
    stats = defaultdict(list)
    for m in valid_metrics:
        for k in keys:
            if k in m:
                val = m[k]
                if isinstance(val, (int, float)) and not np.isnan(val) and not np.isinf(val):
                    stats[k].append(val)
            # 也检查嵌套key
            for top_k in m:
                if isinstance(m[top_k], dict):
                    for k2 in keys:
                        full_k = f"{top_k}.{k2}"
                        if k2 in m[top_k]:
                            val = m[top_k][k2]
                            if isinstance(val, (int, float)) and not np.isnan(val) and not np.isinf(val):
                                stats[full_k].append(val)

    # 打印所有可用指标
    all_keys_found = set()
    for m in valid_metrics:
        all_keys_found.update(m.keys())
    print(f"\n可用的指标字段: {sorted(all_keys_found)}")
    
    if stats:
        print(f"\n{'指标':<30} {'均值':>12} {'标准差':>10} {'最小':>12} {'最大':>12} {'样本数':>8}")
        print("-"*85)
        for k in sorted(stats.keys()):
            vals = stats[k]
            if len(vals) >= 1:
                mean_v = np.mean(vals)
                std_v = np.std(vals) if len(vals) > 1 else 0
                min_v = np.min(vals)
                max_v = np.max(vals)
                print(f"{k:<30} {mean_v:>12.6f} {std_v:>10.6f} {min_v:>12.6f} {max_v:>12.6f} {len(vals):>8}")
    
    # 也打印每个股票的关键指标
    print(f"\n{'代码':<10}", end="")
    printed_keys = [k for k in keys if k in stats]
    for k in printed_keys[:5]:
        print(f" {k:>15}", end="")
    print()
    print("-"*(10 + 16*len(printed_keys[:5])))
    for m in valid_metrics:
        code = m.get("code", "?")
        print(f"{code:<10}", end="")
        for k in printed_keys[:5]:
            val = m.get(k, "-")
            if isinstance(val, float):
                print(f" {val:>15.6f}", end="")
            else:
                print(f" {str(val):>15}", end="")
        print()
else:
    print("⚠ 没有有效的 metrics 数据，直接打印原始 metrics 内容供分析：")
    for m in all_metrics:
        print(f"\n{m.get('code', '?')}:")
        print(json.dumps(m, ensure_ascii=False, indent=2)[:500])

# 保存完整结果
summary_path = OUTPUT_DIR / f"batch_summary_{MODEL_NAME}.json"
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump({
        "model": MODEL_NAME,
        "total_stocks": len(stock_codes),
        "valid_predictions": len(valid_metrics),
        "per_stock": all_results,
        "aggregated_stats": {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "min": float(np.min(v)), "max": float(np.max(v)), "count": len(v)} for k, v in stats.items()}
    }, f, ensure_ascii=False, indent=2)

print(f"\n✅ 汇总结果已保存至: {summary_path}")
