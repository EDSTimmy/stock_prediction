"""重建 per_symbol 归一化参数"""
import sys; sys.path.insert(0, 'src')
import json, dill, numpy as np, queue as _q
from stock_prediction.common import canonical_symbol, normalize_date_column, ensure_queue_compatibility, feature_engineer
from stock_prediction.init import INPUT_DIMENSION, show_list, name_list

train_pkl_path = './pkl_handle/train.pkl'

# 加载PKL
with open(train_pkl_path, 'rb') as f:
    dq = ensure_queue_compatibility(dill.load(f))

items = []
while not dq.empty():
    try: items.append(dq.get_nowait())
    except _q.Empty: break

symbol_data = {}
for item in items:
    try:
        sym = str(item['ts_code'].iloc[0]).zfill(6)
    except:
        continue
    if sym not in symbol_data:
        symbol_data[sym] = []
    symbol_data[sym].append(item.copy())

all_numeric = []
per_symbol_stats = {}

for sym, frames in symbol_data.items():
    merged = frames[0].copy()
    for f in frames[1:]:
        merged = merged._append(f, ignore_index=True) if hasattr(merged, '_append') else merged.append(f, ignore_index=True)
    merged = normalize_date_column(merged)
    try:
        merged = feature_engineer.transform(merged)
    except:
        pass
    numeric = merged.select_dtypes(include=[np.number]).drop(columns=['_symbol_index','ts_code'], errors='ignore')
    if numeric.shape[1] > INPUT_DIMENSION:
        numeric = numeric.iloc[:, :INPUT_DIMENSION]
    arr = np.nan_to_num(numeric.to_numpy(dtype=np.float64), nan=0, posinf=0, neginf=0)
    all_numeric.append(arr)
    means = [float(m) if np.isfinite(m) else 0.0 for m in arr.mean(axis=0)]
    stds = []
    for s in arr.std(axis=0):
        stds.append(1.0 if (not np.isfinite(s) or s < 1e-8) else float(s))
    per_symbol_stats[sym] = {'mean_list': means, 'std_list': stds}

# 全局
all_arr = np.concatenate(all_numeric, axis=0)
global_mean = [float(m) if np.isfinite(m) else 0.0 for m in all_arr.mean(axis=0)]
global_std = []
for s in all_arr.std(axis=0):
    global_std.append(1.0 if (not np.isfinite(s) or s < 1e-8) else float(s))

print(f'Stocks: {list(per_symbol_stats.keys())}')
s600519 = per_symbol_stats.get('600519', {})
print(f'600519 Open mean={s600519.get("mean_list",[0])[0]:.1f} std={s600519.get("std_list",[0])[0]:.1f}')
print(f'600519 Close mean={s600519.get("mean_list",[0,0,0,0])[3]:.1f}')
print(f'Global Open mean={global_mean[0]:.1f} std={global_std[0]:.1f}')

norm = {
    'mean_list': global_mean, 'std_list': global_std,
    'show_list': list(show_list), 'name_list': list(name_list),
    'version': 2, 'per_symbol': per_symbol_stats
}

for suffix in ['_norm_params.json', '_norm_params_best.json']:
    path = f'models/GenericData/LSTM/LSTM_out4_time5{suffix}'
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(norm, f, ensure_ascii=False, indent=2)
    print(f'Saved: {path}')
