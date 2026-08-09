import multiprocessing
import os
import queue
import torch
import threading
import copy
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import time
import glob
import numpy as np
import dill
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import BertModel,BertPreTrainedModel,BertForSequenceClassification,BertTokenizer,AutoTokenizer,AutoModelForSequenceClassification

TRAIN_WEIGHT=0.9
SEQ_LEN=5  # 5（5分钟线用5根bar覆盖25分钟）
LEARNING_RATE=0.001   # 设定学习率（从1e-5提升到1e-3，修复LSTM训练失败）
WEIGHT_DECAY=0.0001   # 防止过拟合（从0.05降低，1e-5 LR下0.05过大）
BATCH_SIZE=8
EPOCH=10
SAVE_NUM_ITER=10
SAVE_NUM_EPOCH=1
TEST_NUM=25
SAVE_INTERVAL=300   # 自动保存间隔（防止我红温）
TEST_INTERVAL=-1  # 100
OUTPUT_DIMENSION=4   # 输出层大小
INPUT_DIMENSION=30   # 最大输入层大小
TQDM_NCOLS = 100
NUM_WORKERS = 1
PKL = True
BUFFER_SIZE = 10
D_MODEL = 512
NHEAD = 8
WARMUP_STEPS = 1000  # 从60000降至1000，适配LSTM训练
# checkpoint = "bert-base-uncased"
checkpoint = 'bert-base-chinese'
symbol = 'Generic.Data'
# symbol = '000001.SZ'

loss_list=[]
data_list=[]
mean_list=[]
std_list=[]
test_mean_list = []
test_std_list = []
# 用于模型保存的稳定副本（不会被 clear）
saved_mean_list = []
saved_std_list = []
safe_save = True  # 训练期间定期保存模型
# data_queue=multiprocessing.Queue()
data_queue=queue.Queue()
test_queue=queue.Queue()
stock_data_queue=queue.Queue()
stock_list_queue = queue.Queue()
csv_queue=queue.Queue()
df_queue=queue.Queue()

NoneDataFrame = pd.DataFrame(columns=["ts_code"])
NoneDataFrame["ts_code"] = ["None"]

## tushare data list
# name_list = ["open", "high", "low", "close", "change", "pct_chg", "vol", "amount"]
# use_list = [1,1,1,1,0,0,0,0]
# show_list = [1,1,1,1,0,0,0,0]


## akshare data list
name_list = ["open","close","high","low","vol","amount","amplitude","pct_change","change","exchange_rate"]
use_list = [1,1,1,1,0,0,0,0,0,0]
show_list = [1,1,1,1,0,0,0,0,0,0]

## yfinance data list
# name_list = ["open","close","high","low","vol"]
# use_list = [1,1,1,1,0]
# show_list = [1,1,1,1,0]

OUTPUT_DIMENSION = sum(use_list)
# INPUT_DIMENSION = 20+OUTPUT_DIMENSION

assert OUTPUT_DIMENSION > 0

# 缓存按股票维度的归一化统计
symbol_norm_map = {}

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True

# Import configuration module
from .config import (
    config, root_path, train_path, test_path, train_pkl_path, png_path,
    daily_path, handle_path, pkl_path, bert_data_path, data_path,
    lstm_path, transformer_path, cnnlstm_path
)

cnname = ""

# ========== __all__ 显式导出（供 Pyright/Pylance 解析野卡导入） ==========
__all__ = [
    # 常量
    "TRAIN_WEIGHT", "SEQ_LEN", "LEARNING_RATE", "WEIGHT_DECAY",
    "BATCH_SIZE", "EPOCH", "SAVE_NUM_ITER", "SAVE_NUM_EPOCH",
    "TEST_NUM", "SAVE_INTERVAL", "TEST_INTERVAL",
    "OUTPUT_DIMENSION", "INPUT_DIMENSION", "TQDM_NCOLS",
    "NUM_WORKERS", "PKL", "BUFFER_SIZE", "D_MODEL", "NHEAD",
    "WARMUP_STEPS", "checkpoint", "symbol",
    # 列表/字典
    "loss_list", "data_list", "mean_list", "std_list",
    "test_mean_list", "test_std_list", "saved_mean_list", "saved_std_list",
    "name_list", "use_list", "show_list", "symbol_norm_map",
    "safe_save",
    # 队列
    "data_queue", "test_queue", "stock_data_queue",
    "stock_list_queue", "csv_queue", "df_queue",
    # 其他对象
    "NoneDataFrame", "device", "cnname",
    # 路径（从 config 导入）
    "config", "root_path", "train_path", "test_path",
    "train_pkl_path", "png_path", "daily_path", "handle_path",
    "pkl_path", "bert_data_path", "data_path",
    "lstm_path", "transformer_path", "cnnlstm_path",
    # 常用标准库
    "pd", "np", "torch", "nn", "optim", "time", "glob", "dill",
    "tqdm", "threading", "copy", "queue", "os",
    "autocast", "GradScaler", "Dataset", "DataLoader",
]
for item in symbol.split("."):
    cnname += item
save_path = config.get_model_path("LSTM", symbol)
