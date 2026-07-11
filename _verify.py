import json, sys, torch, pandas as pd, numpy as np
sys.path.insert(0, 'src')
from stock_prediction.init import *
from stock_prediction.predict import _init_models, parser, args, test
args.model = 'lstm'
args.test_gpu = 1
args.predict_days = 0
print('Loading model...')
_init_models('600519')
print('Loading data...')
df = pd.read_csv('stock_daily/600519.csv', dtype={'trade_date': str})
feat = df.drop(columns=['ts_code', 'trade_date']).fillna(0)
print('Predicting...')
loss, plist, _ = test(feat, dataloader_mode=2)
raw = plist[0].to('cpu')
print(f'MSE loss: {loss:.4f}')
print(f'Normalized pred (first 4): {raw[0][:4].numpy()}')
denorm_c = float((raw[0][1] * std_list[1] + mean_list[1]).detach().numpy())
denorm_o = float((raw[0][0] * std_list[0] + mean_list[0]).detach().numpy())
print(f'Denormalized Close: {denorm_c:.2f}')
print(f'Denormalized Open: {denorm_o:.2f}')
print(f'Real last Close: {df["Close"].iloc[0]:.2f}')
print(f'Real last Open: {df["Open"].iloc[0]:.2f}')
