#!/usr/bin/env python
"""快速汇总已有 metrics 文件"""
import json, glob
import numpy as np
from collections import defaultdict

files = [f for f in glob.glob('output/metrics_*_HYBRID_*.json') if 'train' not in f]

summary = defaultdict(list)
per_stock = []

for f in sorted(files):
    with open(f) as fh:
        m = json.load(fh)
    code = m.get('meta', {}).get('symbol', '?')
    reg = m.get('regression', {})
    for col in ['Open', 'High', 'Low', 'Close']:
        c = reg.get(col, {})
        for metric in ['rmse', 'mape', 'mae']:
            v = c.get(metric)
            if v is not None and not np.isnan(v):
                summary[f'{col}_{metric}'].append(v)
    close = reg.get('Close', {})
    per_stock.append((code, close.get('rmse'), close.get('mape')))

print(f'\n已完成 {len(files)} 只股票:')
print(f'{"代码":<10} {"Close RMSE":>12} {"Close MAPE":>12}')
print('-' * 36)
for code, rmse, mape in per_stock:
    if rmse is not None:
        print(f'{code:<10} {rmse:>12.4f} {mape:>11.4%}')
    else:
        print(f'{code:<10} {"N/A":>12}')

if summary:
    print(f'\n{"指标":<25} {"均值":>12} {"中位数":>10} {"最小":>12} {"最大":>12}')
    print('-' * 72)
    for k in sorted(summary.keys()):
        v = summary[k]
        print(f'{k:<25} {np.mean(v):>12.4f} {np.median(v):>10.4f} {np.min(v):>12.4f} {np.max(v):>12.4f}')
