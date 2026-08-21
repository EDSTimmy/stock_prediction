#!/usr/bin/env python
# coding: utf-8

# 导入必要的库和模块
import argparse  # 命令行参数解析
import copy     # 深拷贝功能
import json     # JSON处理
import os       # 操作系统接口
import random   # 随机数生成
import matplotlib.pyplot as plt  # 绘图库
from datetime import datetime, timedelta  # 日期时间处理
from pathlib import Path  # 路径处理

import sys      # 系统相关
import queue    # 队列数据结构
import dill     # 增强的pickle，用于序列化Python对象
import numpy as np      # 数值计算
import pandas as pd     # 数据分析
import torch            # PyTorch深度学习框架
from torch import nn    # 神经网络模块
from torch.utils.data import DataLoader  # 数据加载器
from tqdm import tqdm   # 进度条显示

# 设置Python路径，添加src目录到系统路径
current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent.parent
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

# 从项目模块导入模型、指标、诊断工具等
from stock_prediction.models import (
    LSTM,
    AttentionLSTM,
    BiLSTM,
    TCN,
    MultiBranchNet,
    TransformerModel,
    CNNLSTM,
    TemporalHybridNet,
    PTFTVSSMEnsemble,
    PTFTVSSMLoss,
    DiffusionForecaster,
    GraphTemporalModel,
)
from stock_prediction.metrics import metrics_report, distribution_report
from stock_prediction.diagnostics import (
    evaluate_feature_metrics,
    STD_RATIO_WARNING,
    BIAS_WARNING,
    load_bias_corrections,
    save_bias_corrections,
    apply_bias_corrections_to_dataframe,
)

# 尝试导入common模块（显式导入，替代野卡导入以支持 Pylance 类型检查）
try:
    from .common import (
        # 函数
        canonical_symbol, record_symbol_norm, deep_copy_queue,
        pad_input, custom_collate, normalize_date_column,
        ensure_queue_compatibility, plot_feature_comparison,
        load_data,
        # 类
        Stock_Data, stock_queue_dataset, DataLoaderX,
        # 常量
        PLOT_FEATURE_COLUMNS, feature_engineer,
    )
    from .init import (
        # 维度/超参常量
        INPUT_DIMENSION, OUTPUT_DIMENSION, SEQ_LEN, BATCH_SIZE,
        NHEAD, D_MODEL, NUM_WORKERS, TQDM_NCOLS, BUFFER_SIZE,
        # 列表
        mean_list, std_list, show_list, name_list, use_list,
        saved_mean_list, saved_std_list, test_mean_list, test_std_list,
        # 其他
        symbol_norm_map, symbol, device, data_queue, pd, np,
        torch, nn, tqdm, dill, time, copy, queue, os,
    )
except ImportError:
    from stock_prediction.common import (
        canonical_symbol, record_symbol_norm, deep_copy_queue,
        pad_input, custom_collate, normalize_date_column,
        ensure_queue_compatibility, plot_feature_comparison,
        load_data,
        Stock_Data, stock_queue_dataset, DataLoaderX,
        PLOT_FEATURE_COLUMNS, feature_engineer,
    )
    from stock_prediction.init import (
        INPUT_DIMENSION, OUTPUT_DIMENSION, SEQ_LEN, BATCH_SIZE,
        NHEAD, D_MODEL, NUM_WORKERS, TQDM_NCOLS, BUFFER_SIZE,
        mean_list, std_list, show_list, name_list, use_list,
        saved_mean_list, saved_std_list, test_mean_list, test_std_list,
        symbol_norm_map, symbol, device, data_queue, pd, np,
        torch, nn, tqdm, dill, time, copy, queue, os,
    )

# 加载应用程序配置
from stock_prediction.app_config import AppConfig

config = AppConfig.from_env_and_yaml(str(root_dir / 'config' / 'config.yaml'))

# 从配置中获取各种参数
stock_code = str(config.stock_code)
time_interval = str(config.time_interval)
train_pkl_path = config.train_pkl_path  # 训练数据的pickle文件路径
png_path = config.png_path              # 图片保存路径
model_path = config.model_path          # 模型保存路径

# 获取特征设置
feature_settings = getattr(config, "features", None)
SYMBOL_EMBED_ENABLED = bool(getattr(feature_settings, "use_symbol_embedding", False))  # 是否启用股票代码嵌入
SYMBOL_EMBED_DIM = int(getattr(feature_settings, "symbol_embedding_dim", 16))  # 嵌入维度
SYMBOL_EMBED_MAX = int(os.getenv("SYMBOL_EMBED_MAX", "4096"))  # 最大嵌入词汇量

# 计算符号词汇表大小
_symbol_vocab = len(feature_engineer.get_symbol_indices()) if SYMBOL_EMBED_ENABLED else 0
if SYMBOL_EMBED_ENABLED:
    SYMBOL_VOCAB_SIZE = _symbol_vocab if _symbol_vocab > 0 else SYMBOL_EMBED_MAX
    SYMBOL_VOCAB_SIZE = min(max(SYMBOL_VOCAB_SIZE, 1), SYMBOL_EMBED_MAX)
else:
    SYMBOL_VOCAB_SIZE = max(_symbol_vocab, 1)

# 默认参数类
class DefaultArgs:
    model = "hybrid"
    test_code = ""
    cpu = 0
    pkl = 1
    pkl_queue = 1
    predict_days = 0
    plot_days = 30
    api = "akshare"
    trend = 0
    test_gpu = 1


# 全局变量初始化
model_mode: str = "HYBRID"
model: nn.Module | None = None
test_model: nn.Module | None = None
save_path: str = ""
current_norm_symbol: str | None = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PKL = True
drop_last = False
output_norm_stats: dict | None = None  # per_symbol 输出反归一化参数

# 定义命令行参数解析器
parser = argparse.ArgumentParser(description="Stock price inference CLI")
parser.add_argument('--model', default="hybrid", type=str, help="model name, e.g. lstm / transformer / hybrid / ptft_vssm / diffusion / graph")
parser.add_argument('--test_code', default="", type=str, help="stock code to predict")
parser.add_argument('--cpu', default=0, type=int, help="set 1 to run on CPU only")
parser.add_argument('--pkl', default=1, type=int, help="whether to use preprocessed pkl data (1 means use)")
parser.add_argument('--pkl_queue', default=1, type=int, help="whether to use pkl queue data")
parser.add_argument('--predict_days', default=0, type=int, help=">0 for interval prediction, <=0 for day-by-day prediction")
parser.add_argument('--plot_days', default=30, type=int, help="history days to display in test/predict plots; 0 uses full history")
parser.add_argument('--api', default="akshare", type=str, help="data source: tushare / akshare / yfinance")
parser.add_argument('--trend', default=0, type=int, help="set 1 to predict trend instead of price")
parser.add_argument('--test_gpu', default=1, type=int, help="set 1 to run inference on GPU")
parser.add_argument('--no_plot', default=0, type=int, help="set 1 to skip plotting feature comparison charts (faster batch bias generation)")
parser.add_argument('--pkl_path', default="./pkl_handle/train.pkl", type=str, help="path to the pkl file") 
#添加按照指令中给定的pkl文件进行训练的功能，不再依赖config.yaml

def parse_pklpath(argv=None):
    """先把路径解析出来，不然在打印训练pkl时会返回config.yaml中指定的默认值，就很猎奇。
    代码改得有点面目全非，将就一下"""
    global args
    args = parser.parse_args(argv)

parse_pklpath()

# 加载训练数据并构建股票代码到ID的映射
import dill
train_pkl_path = args.pkl_path
train_data = dill.load(open(train_pkl_path, 'rb'))
print("train_pkl_path : "+train_pkl_path)

# 如果训练数据是队列格式
if isinstance(train_data, queue.Queue):
    temp_queue = deep_copy_queue(train_data)  # 深拷贝队列
    all_data = []
    print("train_data : "+str(temp_queue.empty()))
    
    # 从队列中提取所有数据
    while not temp_queue.empty():
        item = temp_queue.get()
        all_data.append(item) 
    
    # 如果有数据，合并DataFrame并构建符号映射
    if all_data:
        train_df = pd.concat(all_data, ignore_index=True)
        unique_symbols = train_df['ts_code'].unique()
    else:
        unique_symbols = []
else:
    # 如果训练数据是DataFrame格式
    print("in else")
    unique_symbols = train_data['ts_code'].unique()
symbol_to_id = {symbol: i for i, symbol in enumerate(unique_symbols)}


def _apply_norm_from_params(norm_params, symbol=None):
    """应用保存的归一化参数并刷新symbol_norm_map。
    mean_list/std_list 始终使用全局统计量（用于输入归一化，匹配训练分布）。
    per_symbol 统计量存入 symbol_norm_map，预测反归一化时按股查找。
    """
    global output_norm_stats
    symbol_key = canonical_symbol(symbol)
    per_symbol = norm_params.get("per_symbol") or norm_params.get("per_symbol_stats")

    # 1) 记录所有 per_symbol 统计量到 symbol_norm_map
    if isinstance(per_symbol, dict):
        for sym, stats in per_symbol.items():
            means = stats.get("mean_list")
            stds = stats.get("std_list")
            if means and stds:
                record_symbol_norm(sym, means, stds)

    # 2) 查找当前 symbol 的 per_symbol 统计量，存入 output_norm_stats
    found_symbol_stats = None
    if symbol_key and isinstance(per_symbol, dict):
        found_symbol_stats = per_symbol.get(symbol_key)

    if found_symbol_stats:
        output_norm_stats = dict(found_symbol_stats)  # {'mean_list': [...], 'std_list': [...]}
        print(f"[LOG] output_norm_stats set for {symbol_key}: Open mean={found_symbol_stats.get('mean_list',[0])[0]:.1f}, std={found_symbol_stats.get('std_list',[0])[0]:.1f}")
        # 也存入 symbol_norm_map
        record_symbol_norm(symbol_key, found_symbol_stats.get("mean_list"), found_symbol_stats.get("std_list"))
    else:
        output_norm_stats = None
        if symbol_key:
            print(f"[WARN] No symbol-specific normalization stats found for {symbol_key}; using global statistics for output.")

    # 3) mean_list/std_list 始终使用全局统计量（输入归一化匹配训练分布）
    means = norm_params.get("mean_list")
    stds = norm_params.get("std_list")
    shows = norm_params.get("show_list")
    names = norm_params.get("name_list")

    if means:
        mean_list.clear()
        mean_list.extend(means)
        saved_mean_list.clear()
        saved_mean_list.extend(means)
    if stds:
        std_list.clear()
        std_list.extend(stds)
        saved_std_list.clear()
        saved_std_list.extend(stds)
    if shows:
        show_list.clear()
        show_list.extend(shows)
    if names:
        name_list.clear()
        name_list.extend(names)


def _warn_if_norm_mismatch(symbol_key, observed_means, observed_stds, context):
    """如果归一化参数不匹配则发出警告"""
    if not symbol_key:
        return
    expected = symbol_norm_map.get(symbol_key)
    if not expected:
        return
    try:
        obs_mean = np.asarray(observed_means, dtype=float)
        obs_std = np.asarray(observed_stds, dtype=float)
        exp_mean = np.asarray(expected.get("mean_list", []), dtype=float)
        exp_std = np.asarray(expected.get("std_list", []), dtype=float)
        threshold = 1e-3
        mean_diff = std_diff = None
        if exp_mean.size and obs_mean.size and exp_mean.shape == obs_mean.shape:
            mean_diff = float(np.max(np.abs(exp_mean - obs_mean)))
        if exp_std.size and obs_std.size and exp_std.shape == obs_std.shape:
            std_diff = float(np.max(np.abs(exp_std - obs_std)))
        if (mean_diff is not None and mean_diff > threshold) or (std_diff is not None and std_diff > threshold):
            print(f"[WARN] Normalization mismatch detected for {symbol_key} during {context}: "
                  f"mean diff={mean_diff if mean_diff is not None else 'n/a'}, "
                  f"std diff={std_diff if std_diff is not None else 'n/a'}")
    except Exception:
        pass

# 全局测试句柄
total_test_length = 0

def resolve_plot_window(total_length: int) -> int:
    """返回绘图窗口长度；plot_days==0表示使用完整历史"""
    plot_days_value = int(getattr(args, "plot_days", 30))
    if plot_days_value == 0:
        return max(total_length, 0)
    if total_length <= 0:
        return max(plot_days_value, 1)
    return max(1, min(plot_days_value, total_length))


def _init_models(target_symbol: str | None) -> None:
    """根据参数初始化模型"""
    global model_mode, model, test_model, save_path, current_norm_symbol
    
    # 标准化目标符号
    current_norm_symbol = canonical_symbol(target_symbol)
    
    # 模型路径使用 init.py 中的 symbol（与训练一致，models/GenericData/）
    model_path_symbol = symbol  # from init.py, 'Generic.Data'
    
    # 获取模型模式
    model_mode = args.model.upper()
    
    # 根据模型类型初始化不同的模型架构
    if model_mode == "LSTM":
        model = LSTM(input_dim=INPUT_DIMENSION)
        test_model = LSTM(input_dim=INPUT_DIMENSION)
        save_path = str(config.get_model_path("LSTM", model_path_symbol))
    elif model_mode == "ATTENTION_LSTM":
        model = AttentionLSTM(input_dim=INPUT_DIMENSION, hidden_dim=128, num_layers=2, output_dim=OUTPUT_DIMENSION)
        test_model = AttentionLSTM(input_dim=INPUT_DIMENSION, hidden_dim=128, num_layers=2, output_dim=OUTPUT_DIMENSION)
        save_path = "output/attention_lstm"
    elif model_mode == "BILSTM":
        model = BiLSTM(input_dim=INPUT_DIMENSION, hidden_dim=128, num_layers=2, output_dim=OUTPUT_DIMENSION)
        test_model = BiLSTM(input_dim=INPUT_DIMENSION, hidden_dim=128, num_layers=2, output_dim=OUTPUT_DIMENSION)
        save_path = "output/bilstm"
    elif model_mode == "TCN":
        model = TCN(input_dim=INPUT_DIMENSION, output_dim=OUTPUT_DIMENSION, num_channels=[64, 64, 64], kernel_size=3)
        test_model = TCN(input_dim=INPUT_DIMENSION, output_dim=OUTPUT_DIMENSION, num_channels=[64, 64, 64], kernel_size=3)
        save_path = "output/tcn"
    elif model_mode == "MULTIBRANCH":
        price_dim = INPUT_DIMENSION // 2
        tech_dim = INPUT_DIMENSION - price_dim
        model = MultiBranchNet(price_dim=price_dim, tech_dim=tech_dim, hidden_dim=64, output_dim=OUTPUT_DIMENSION)
        test_model = MultiBranchNet(price_dim=price_dim, tech_dim=tech_dim, hidden_dim=64, output_dim=OUTPUT_DIMENSION)
        save_path = "output/multibranch"
    elif model_mode == "TRANSFORMER":
        model = TransformerModel(input_dim=INPUT_DIMENSION, d_model=D_MODEL, nhead=NHEAD, num_layers=6,
                                 dim_feedforward=2048, output_dim=OUTPUT_DIMENSION, max_len=SEQ_LEN, mode=0)
        test_model = TransformerModel(input_dim=INPUT_DIMENSION, d_model=D_MODEL, nhead=NHEAD, num_layers=6,
                                      dim_feedforward=2048, output_dim=OUTPUT_DIMENSION, max_len=SEQ_LEN, mode=1)
        save_path = config.get_model_path("TRANSFORMER", model_path_symbol)
    elif model_mode == "HYBRID":
        hybrid_steps = abs(int(args.predict_days)) if int(args.predict_days) > 0 else 1
        save_path = config.get_model_path("HYBRID", model_path_symbol)

        # 从已保存的模型配置读取真实维度（避免与训练时不一致）
        saved_hidden_dim = None
        saved_branch_config = None
        saved_symbol_dim = None
        args_candidate = f"{save_path}_out{OUTPUT_DIMENSION}_time{SEQ_LEN}_Model_args.json"
        if os.path.exists(args_candidate):
            try:
                with open(args_candidate, 'r', encoding='utf-8') as f:
                    saved = json.load(f)
                saved_hidden_dim = saved.get("hidden_dim")
                saved_branch_config = saved.get("branch_config")
                saved_symbol_dim = saved.get("symbol_embedding_dim")
            except Exception:
                pass

        model_kwargs = dict(
            input_dim=INPUT_DIMENSION,
            output_dim=OUTPUT_DIMENSION,
            predict_steps=hybrid_steps,
            use_symbol_embedding=SYMBOL_EMBED_ENABLED,
            symbol_embedding_dim=saved_symbol_dim if saved_symbol_dim else SYMBOL_EMBED_DIM,
            max_symbols=SYMBOL_VOCAB_SIZE,
        )
        if saved_hidden_dim:
            model_kwargs["hidden_dim"] = saved_hidden_dim
        if saved_branch_config:
            model_kwargs["branch_config"] = saved_branch_config

        model = TemporalHybridNet(**model_kwargs)
        test_model = TemporalHybridNet(**model_kwargs)
    elif model_mode == "PTFT_VSSM":
        ensemble_steps = abs(int(args.predict_days)) if int(args.predict_days) > 0 else 1
        model = PTFTVSSMEnsemble(
            input_dim=INPUT_DIMENSION,
            output_dim=OUTPUT_DIMENSION,
            predict_steps=ensemble_steps,
            use_symbol_embedding=SYMBOL_EMBED_ENABLED,
            symbol_embedding_dim=SYMBOL_EMBED_DIM,
            max_symbols=SYMBOL_VOCAB_SIZE,
        )
        test_model = PTFTVSSMEnsemble(
            input_dim=INPUT_DIMENSION,
            output_dim=OUTPUT_DIMENSION,
            predict_steps=ensemble_steps,
            use_symbol_embedding=SYMBOL_EMBED_ENABLED,
            symbol_embedding_dim=SYMBOL_EMBED_DIM,
            max_symbols=SYMBOL_VOCAB_SIZE,
        )
        save_path = config.get_model_path("PTFT_VSSM", model_path_symbol)
    elif model_mode == "DIFFUSION":
        diffusion_steps = abs(int(args.predict_days)) if int(args.predict_days) > 0 else 1
        model = DiffusionForecaster(
            input_dim=INPUT_DIMENSION,
            output_dim=OUTPUT_DIMENSION,
            predict_steps=diffusion_steps,
            use_symbol_embedding=SYMBOL_EMBED_ENABLED,
            symbol_embedding_dim=SYMBOL_EMBED_DIM,
            max_symbols=SYMBOL_VOCAB_SIZE,
        )
        test_model = DiffusionForecaster(
            input_dim=INPUT_DIMENSION,
            output_dim=OUTPUT_DIMENSION,
            predict_steps=diffusion_steps,
            use_symbol_embedding=SYMBOL_EMBED_ENABLED,
            symbol_embedding_dim=SYMBOL_EMBED_DIM,
            max_symbols=SYMBOL_VOCAB_SIZE,
        )
        save_path = str(config.get_model_path("DIFFUSION", model_path_symbol))
    elif model_mode == "GRAPH":
        graph_steps = abs(int(args.predict_days)) if int(args.predict_days) > 0 else 1
        model = GraphTemporalModel(
            input_dim=INPUT_DIMENSION,
            output_dim=OUTPUT_DIMENSION,
            predict_steps=graph_steps,
            use_symbol_embedding=SYMBOL_EMBED_ENABLED,
            symbol_embedding_dim=SYMBOL_EMBED_DIM,
            max_symbols=SYMBOL_VOCAB_SIZE,
        )
        test_model = GraphTemporalModel(
            input_dim=INPUT_DIMENSION,
            output_dim=OUTPUT_DIMENSION,
            predict_steps=graph_steps,
            use_symbol_embedding=SYMBOL_EMBED_ENABLED,
            symbol_embedding_dim=SYMBOL_EMBED_DIM,
            max_symbols=SYMBOL_VOCAB_SIZE,
        )
        save_path = str(config.get_model_path("GRAPH", model_path_symbol))
    elif model_mode == "CNNLSTM":
        predict_days = max(1, abs(int(args.predict_days)))
        model = CNNLSTM(input_dim=INPUT_DIMENSION, num_classes=OUTPUT_DIMENSION, predict_days=predict_days)
        test_model = CNNLSTM(input_dim=INPUT_DIMENSION, num_classes=OUTPUT_DIMENSION, predict_days=predict_days)
        save_path = config.get_model_path("CNNLSTM", model_path_symbol)
    else:
        raise ValueError(f"Unsupported model: {model_mode}")
    
    model.to(device)
    test_model.to(device if args.test_gpu == 1 else torch.device("cpu"))
    print(f"[LOG] Initialized {model_mode} model for symbol {model_path_symbol}, save_path: {save_path}")


def test(dataset, testmodel=None, dataloader_mode=0, symbol_index=None, norm_symbol=None):
    """测试/推理函数"""
    global test_model
    _tm = testmodel or test_model
    assert _tm is not None, "test_model not initialized"
    predict_list: list[torch.Tensor] = []
    accuracy_list: list[float] = []
    symbol_key = canonical_symbol(norm_symbol or current_norm_symbol or getattr(args, "test_code", ""))
    use_gpu = device.type == "cuda" and getattr(args, "test_gpu", 1) == 1 and torch.cuda.is_available()
    pin_memory = use_gpu

    # 根据数据加载模式创建DataLoader
    if dataloader_mode in [0, 2]:
        stock_predict = Stock_Data(
            mode=dataloader_mode,
            dataFrame=dataset,
            label_num=OUTPUT_DIMENSION,
            predict_days=int(args.predict_days),
            trend=int(args.trend),
            norm_symbol=symbol_key,
        )
        dataloader = DataLoader(dataset=stock_predict, batch_size=BATCH_SIZE, shuffle=False,
                                drop_last=drop_last, num_workers=NUM_WORKERS, pin_memory=pin_memory)
    elif dataloader_mode in [1]:
        _stock_test_data_queue = deep_copy_queue(dataset)
        total_test_length = _stock_test_data_queue.qsize()
        stock_test = stock_queue_dataset(
            mode=1,
            data_queue=_stock_test_data_queue,
            label_num=OUTPUT_DIMENSION,
            buffer_size=BUFFER_SIZE,
            total_length=total_test_length,
            predict_days=int(args.predict_days),
            trend=int(args.trend),
        )
        dataloader = DataLoader(dataset=stock_test, batch_size=BATCH_SIZE, shuffle=False, drop_last=drop_last,
                                num_workers=NUM_WORKERS, pin_memory=pin_memory, collate_fn=custom_collate)
    else:
        raise ValueError("Unsupported dataloader mode")

    # 如果没有传入测试模型，则从磁盘加载权重（仅首次）
    if testmodel is None:
        assert test_model is not None, "test_model must be initialized by _init_models()"
        if getattr(test_model, '_weights_loaded', False):
            pass  # 已加载，跳过
        else:
            ckpt_prefix = f"{save_path}_out{OUTPUT_DIMENSION}_time{SEQ_LEN}"
            candidates = [
                f"{ckpt_prefix}_Model.pkl",
                f"{ckpt_prefix}_Model_best.pkl",
            ]
            # 多步预测模型文件可能有 _preN 后缀，优先查找
            pd_val = abs(int(args.predict_days))
            if pd_val > 0:
                for suffix in [f"_pre{pd_val}_Model.pkl", f"_pre{pd_val}_Model_best.pkl"]:
                    candidates.insert(0, f"{ckpt_prefix}{suffix}")
            # 也扫描所有 _pre* 文件兜底
            import glob as _glob
            for pattern in [f"{ckpt_prefix}_pre*_Model.pkl", f"{ckpt_prefix}_pre*_Model_best.pkl"]:
                for match in _glob.glob(pattern):
                    if match not in candidates:
                        candidates.insert(0, match)
            loaded = False
            for candidate in candidates:
                if os.path.exists(candidate):
                    # 加载归一化参数
                    norm_file = candidate.replace("_Model.pkl", "_norm_params.json").replace("_Model_best.pkl", "_norm_params_best.json")
                    if os.path.exists(norm_file):
                        try:
                            with open(norm_file, 'r', encoding='utf-8') as f:
                                norm_params = json.load(f)
                            _apply_norm_from_params(norm_params, symbol=symbol_key)
                        except Exception as e:
                            print(f"[WARN] Failed to load normalization params: {e}")
                    # 直接往 _init_models 创建好的模型加载权重（不重建）
                    state_dict = torch.load(candidate, map_location=device)
                    test_model.load_state_dict(state_dict, strict=False)
                    test_model.to(device)
                    test_model._weights_loaded = True
                    loaded = True
                    break
            if not loaded:
                raise FileNotFoundError(candidates[0])
    else:
        test_model = testmodel

    # 推理过程（此时 test_model 一定非 None）
    assert test_model is not None, "test_model must be initialized"
    test_model.eval()
    criterion = nn.MSELoss()
    device_target = device if args.test_gpu == 1 else torch.device("cpu")
    pbar = tqdm(total=len(dataloader), leave=False, ncols=TQDM_NCOLS)
    with torch.no_grad():
        for batch in dataloader:
            if batch is None:
                pbar.update(1)
                continue
            # 解析批次数据
            if isinstance(batch, (list, tuple)):
                if len(batch) == 3:
                    data, label, symbol_idx = batch
                else:
                    data, label = batch[0], batch[1]
                    symbol_idx = None
            else:
                data, label = batch
                symbol_idx = None

            data = data.to(device_target, non_blocking=True)
            label = label.to(device_target, non_blocking=True)
            if symbol_idx is not None:
                symbol_idx = symbol_idx.to(device_target, non_blocking=True).long()
            data = pad_input(data)

            # 确保 symbol_index 在正确的设备上（如果从外部传入）
            _sym_idx = symbol_index
            if _sym_idx is not None and _sym_idx.device != device_target:
                _sym_idx = _sym_idx.to(device_target)

            # 根据模型类型进行推理
            if model_mode == "MULTIBRANCH":
                price_dim = INPUT_DIMENSION // 2
                tech_dim = INPUT_DIMENSION - price_dim
                predict = test_model(price_x=data[:, :, :price_dim], tech_x=data[:, :, price_dim:])
            elif model_mode == "TRANSFORMER":
                predict = test_model(data, label, int(args.predict_days))
            else:
                pd_val = abs(int(args.predict_days)) if int(args.predict_days) > 0 else 0
                if _sym_idx is not None:
                    predict = test_model(data, symbol_index=_sym_idx, predict_days=pd_val)
                else:
                    predict = test_model(data, predict_days=pd_val)
            predict_list.append(predict.to('cpu'))
            
            # 计算损失
            if predict.shape == label.shape:
                loss = criterion(predict, label)
                if torch.isfinite(loss):
                    accuracy_list.append(loss.item())
            pbar.update(1)
    pbar.close()
    
    if not accuracy_list:
        accuracy_list = [0]
    
    # 检查归一化参数是否匹配
    if symbol_key and len(test_mean_list) and len(test_std_list):
        _warn_if_norm_mismatch(symbol_key, test_mean_list, test_std_list, "predict-test")
    
    return float(np.mean(accuracy_list)), predict_list, dataloader


def predict(test_codes):
    """主预测函数"""
    print(f"[LOG] predict() called with test_codes={test_codes}")
    if not test_codes:
        print("[LOG] test_codes is empty, abort.")
        raise ValueError("test_codes is empty")
    
    # 数据加载逻辑
    if PKL == 0:
        # 使用CSV数据加载模式
        print("[LOG] Using CSV data loading mode.")
        load_data(test_codes, data_queue=data_queue)
        try:
            data = data_queue.get(timeout=30)
        except queue.Empty:
            print("[LOG] data_queue is empty after load_data.")
            raise RuntimeError("data_queue is empty")
    else:
        # 使用PKL模式（预处理的pickle文件）
        print(f"[LOG] Using PKL mode, loading from {train_pkl_path}")
        with open(train_pkl_path, 'rb') as f:
            _pkl_queue = ensure_queue_compatibility(dill.load(f))
        data = None
        
        # 关键部分：在队列中查找目标股票代码的数据
        while not _pkl_queue.empty():
            item = _pkl_queue.get()
            # 将ts_code格式化为6位字符串进行比较
            print(f"[LOG] Checking ts_code in pkl: {str(item['ts_code'].iloc[0]).zfill(6)}")
            if str(item['ts_code'].iloc[0]).zfill(6) == str(test_codes[0]):
                data = copy.deepcopy(item)
                print(f"[LOG] Found target ts_code: {test_codes[0]}, shape={data.shape}")
                break
        
        # 问题发生在这里：如果循环结束后data仍然是None，抛出RuntimeError
        if data is None:
            print(f"[LOG] Target symbol {test_codes[0]} not found inside pkl queue")
            raise RuntimeError("Target symbol missing from preprocessed queue")  # 错误抛出点

    # 数据验证
    if data.empty or data['ts_code'].iloc[0] == "None":
        print(f"[LOG] Data is empty or ts_code invalid, data.empty={data.empty}, ts_code={data['ts_code'].iloc[0]}")
        raise RuntimeError("Data is empty or ts_code is invalid")

    # 数据预处理
    data = normalize_date_column(data)
    assert data is not None, "normalize_date_column returned None"
    predict_data = normalize_date_column(copy.deepcopy(data))
    assert predict_data is not None, "predict_data is None"
    spliced_data = normalize_date_column(copy.deepcopy(data))
    assert spliced_data is not None, "spliced_data is None"
    _spliced = spliced_data  # 类型收窄辅助变量，避免 Pylance 误报 None
    print(f"[LOG] predict_data.columns: {list(predict_data.columns)}")
    print(f"[LOG] predict_data.shape: {predict_data.shape}")

    # 准备股票代码嵌入索引
    raw_code = str(test_codes[0])
    symbol_code = raw_code.split('.')[0].zfill(6)
    symbol_key = canonical_symbol(raw_code)

    symbol_index = None
    if SYMBOL_EMBED_ENABLED:
        symbol_lookup = raw_code if raw_code in symbol_to_id else (symbol_key or symbol_code)
        symbol_index = torch.tensor([symbol_to_id.get(symbol_lookup, 0)])
    
    # 根据predict_days参数选择预测模式
    if int(args.predict_days) <= 0:
        # 逐日预测模式（滚动）
        print("in if")
        predict_days = abs(int(args.predict_days)) or 1
        print(f"[LOG] predict_days={predict_days}")
        pbar = tqdm(total=predict_days, leave=False, ncols=TQDM_NCOLS)
        predicted_rows: list[dict] = []

        # 模型输出特征顺序 = use_list 中为 1 的特征按 name_list 排列（如 [open, close, high, low]）。
        # 用该映射把模型输出正确填入价格列，避免硬编码顺序导致 High/Low/Close 错位。
        _pred_output_names = [name_list[i] for i in range(len(use_list)) if use_list[i] == 1]
        _pred_name_to_idx = {name: idx for idx, name in enumerate(_pred_output_names)}

        # 用实际数据的日期对齐：预测第 SEQ_LEN 行及之后的数据
        step = 0
        while predict_days > 0:
            predict_days -= 1
            lastdate = pd.to_datetime(predict_data['Date'].iloc[0])
            print(f"[LOG] lastdate={lastdate.strftime('%Y%m%d %H%M%S')}")

            normalized_predict = predict_data
            features_df = normalized_predict.drop(columns=['ts_code', 'Date']).copy()
            features_df = features_df.fillna(features_df.median(numeric_only=True))
            
            # 进行预测
            _, predict_list, _ = test(features_df, dataloader_mode=2, symbol_index=symbol_index, norm_symbol=symbol_code)
            print(f"[LOG] predict_list len: {len(predict_list)}")

            # 处理预测结果
            rows = []
            for items in predict_list:
                items = items.to('cpu')
                for idxs in items:
                    row = []
                    # 输出反归一化：优先使用 per_symbol 统计量
                    out_mean = (output_norm_stats.get('mean_list') if output_norm_stats else None) or mean_list
                    out_std  = (output_norm_stats.get('std_list') if output_norm_stats else None) or std_list
                    if idxs is not None and len(idxs) > 0:
                        raw_vals = [f"{float(v.detach().numpy()):.4f}" for v in idxs[:4]]
                        print(f"[LOG] Raw model output (first 4): {raw_vals}")
                    for index, item in enumerate(idxs):
                        if index < len(use_list) and use_list[index] == 1:
                            if index < len(out_std) and index < len(out_mean):
                                row.append(float((item * out_std[index] + out_mean[index]).detach().numpy()))
                            else:
                                row.append(float(item.detach().numpy()))
                    if row:
                        rows.append(row)

            if not rows:
                print("[LOG] No valid prediction results, ending early.")
                break
            
            # 用实际数据的日期对齐（不用未来日期）
            # predict_data 第 0 行是输入窗口的"最新"行，预测对应 _spliced 中的下一行
            ref_idx = step + SEQ_LEN
            if ref_idx < len(_spliced):
                date_obj = pd.to_datetime(_spliced['Date'].iloc[ref_idx])
            else:
                date_obj = lastdate + timedelta(minutes=int(time_interval))
            step += 1
            
            # 构建新行：复用最近一行真实数据的全部特征，仅替换价格列为预测值
            last_real_row = predict_data.iloc[0].to_dict()
            new_row_dict = {}
            for col in _spliced.columns:
                if col == 'ts_code':
                    new_row_dict[col] = test_codes[0]
                elif col == 'Date':
                    new_row_dict[col] = date_obj
                elif col.lower() in _pred_name_to_idx and rows:
                    pred_idx = _pred_name_to_idx.get(col.lower())
                    if pred_idx is not None and pred_idx < len(rows[0]):
                        new_row_dict[col] = rows[0][pred_idx]
                    else:
                        new_row_dict[col] = last_real_row.get(col, 0.0)
                else:
                    new_row_dict[col] = last_real_row.get(col, 0.0)
            new_row = [new_row_dict[col] for col in _spliced.columns]
            
            new_df = pd.DataFrame([new_row], columns=_spliced.columns)
            predicted_rows.append(new_df.iloc[0].to_dict())
            predict_data = pd.concat([new_df, _spliced], ignore_index=True)
            predict_data['Date'] = pd.to_datetime(predict_data['Date'])
            pbar.update(1)
        pbar.close()

        # 后续的图表渲染、指标计算等代码...
        full_df = _spliced.copy()
        full_df['Date'] = pd.to_datetime(full_df['Date'])
        predicted_df = pd.DataFrame(predicted_rows)
        if not predicted_df.empty:
            predicted_df['Date'] = pd.to_datetime(predicted_df['Date'])

        available_history = max(0, len(full_df) - len(predicted_rows))
        history_window = resolve_plot_window(available_history)
        if history_window <= 0:
            history_df = full_df.iloc[len(predicted_rows):].copy()
        else:
            history_df = full_df.iloc[len(predicted_rows):len(predicted_rows) + history_window].copy()
        history_df['Date'] = pd.to_datetime(history_df['Date'])

        symbol_code = str(test_codes[0]).split('.')[0].zfill(6)
        bias_corrections = load_bias_corrections(symbol_code, model_mode)

        # 先基于"未校正"预测计算偏差用于保存：避免把校正后的残差（≈0）混入 bias，
        # 否则每次保存都会稀释校正量，稳态校正力度只剩真实偏差的一半。
        distribution_out_raw = {}
        metrics_out_raw = {}
        for col in PLOT_FEATURE_COLUMNS:
            if col not in history_df.columns:
                continue
            history_series = history_df.set_index('Date')[col].astype(float).dropna()
            prediction_series = pd.Series(dtype=float)
            if not predicted_df.empty and col in predicted_df.columns:
                prediction_series = predicted_df.set_index('Date')[col].astype(float).dropna()
            evaluate_feature_metrics(col, history_series, prediction_series, metrics_out_raw, distribution_out_raw)

        if bias_corrections and not predicted_df.empty:
            if apply_bias_corrections_to_dataframe(predicted_df, bias_corrections):
                print(f"[LOG] Applied bias corrections for {symbol_code}: {bias_corrections}")

        if not args.no_plot:
            for col in PLOT_FEATURE_COLUMNS:
                if col not in history_df.columns:
                    continue
                history_series = history_df.set_index('Date')[col].astype(float).dropna()
                prediction_series = pd.Series(dtype=float)
                if not predicted_df.empty and col in predicted_df.columns:
                    prediction_series = predicted_df.set_index('Date')[col].astype(float).dropna()
                plot_feature_comparison(
                    symbol_code,
                    model_mode,
                    col,
                    history_series,
                    prediction_series,
                    Path(png_path) / "predict",
                    prefix="predict",
                )

        metrics_out = {}
        distribution_out = {}
        for col in PLOT_FEATURE_COLUMNS:
            if col not in history_df.columns:
                continue
            history_series = history_df.set_index('Date')[col].astype(float).dropna()
            prediction_series = pd.Series(dtype=float)
            if not predicted_df.empty and col in predicted_df.columns:
                prediction_series = predicted_df.set_index('Date')[col].astype(float).dropna()
            evaluate_feature_metrics(col, history_series, prediction_series, metrics_out, distribution_out)

        # 保存"未校正"预测的偏差，供下一次预测时校正使用
        if distribution_out_raw:
            save_bias_corrections(symbol_code, model_mode, distribution_out_raw, smoothing=0.5)
        
        if metrics_out:
            output_dir = Path("output")
            output_dir.mkdir(exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d%H%M%S")
            metrics_path = output_dir / f"metrics_{symbol_code}_{model_mode}_{ts}.json"
            payload = {
                "regression": metrics_out,
                "distribution": distribution_out,
                "meta": {
                    "std_ratio_warning": STD_RATIO_WARNING,
                    "bias_warning": BIAS_WARNING,
                    "generated_at": ts,
                    "symbol": symbol_code,
                    "mode": model_mode,
                },
            }
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            print(f"[LOG] Metrics saved: {metrics_path}")
    else:
        # 区间预测模式：模型直接输出 predict_days 步
        print("in else")
        normalized_predict = normalize_date_column(predict_data)
        assert normalized_predict is not None, "normalized_predict is None"
        feature_frame = normalized_predict.drop(columns=['ts_code', 'Date']).copy()
        feature_frame = feature_frame.fillna(feature_frame.median(numeric_only=True))
        
        # 用最新数据预测：取末尾 (SEQ_LEN+predict_days) 行，前 SEQ_LEN 行作为输入，后 predict_days 行作为对比
        window_size = SEQ_LEN + abs(int(args.predict_days))
        if len(feature_frame) >= window_size:
            feature_frame = feature_frame.tail(window_size).reset_index(drop=True)
            print(f"[LOG] Using last {window_size} rows for prediction (latest data)")
        
        test_loss, predict_list, _ = test(feature_frame, dataloader_mode=2, symbol_index=symbol_index, norm_symbol=symbol_code)
        print("test loss:", test_loss)

        # 处理预测结果：模型输出 (batch, predict_days, 4)
        out_mean = (output_norm_stats.get('mean_list') if output_norm_stats else None) or mean_list
        out_std  = (output_norm_stats.get('std_list') if output_norm_stats else None) or std_list
        predictions = []
        for items in predict_list:
            items = items.to("cpu")
            if items.dim() == 3:
                items = items.squeeze(0)  # (predict_days, 4)
            # items: (predict_days, 4) → 每行是一个 step 的 OHLC
            for step_vec in items:
                row = []
                for index, val in enumerate(step_vec):
                    if index < len(use_list) and use_list[index] == 1:
                        if index < len(out_std) and index < len(out_mean):
                            row.append(float((val * out_std[index] + out_mean[index]).detach().numpy()))
                        else:
                            row.append(float(val.detach().numpy()))
                if row:
                    predictions.append(row)

        predict_days = int(args.predict_days)
        if len(predictions) != predict_days:
            print(f"[LOG] Prediction steps mismatch: got {len(predictions)}, expected {predict_days}")
        
        # 用 _spliced 最后 predict_days 行作为"实际"对比数据（与最新预测对应）
        predict_days = int(args.predict_days)
        start_idx = max(0, len(_spliced) - predict_days)
        actual_df = _spliced.iloc[start_idx:len(_spliced)].copy()
        actual_df['Date'] = pd.to_datetime(actual_df['Date'])
        
        rename_map = {"open": "Open", "high": "High", "low": "Low", "close": "Close"}
        selected_features = [name_list[idx] for idx, flag in enumerate(show_list) if flag == 1]
        pred_columns = [rename_map.get(name, name.title()) for name in selected_features]
        pred_df = pd.DataFrame(predictions[:len(actual_df)], columns=pred_columns)
        pred_df['Date'] = actual_df['Date'].values[:len(pred_df)]

        bias_corrections = load_bias_corrections(symbol_code, model_mode)

        # 先基于"未校正"预测计算偏差用于保存（避免校正量自我衰减减半）
        distribution_out_raw = {}
        metrics_out_raw = {}
        for col in PLOT_FEATURE_COLUMNS:
            if col not in actual_df.columns:
                actual_df[col] = np.nan
            history_series = actual_df.set_index('Date')[col].astype(float).dropna()
            prediction_series = pd.Series(dtype=float)
            if col in pred_df.columns:
                prediction_series = pred_df.set_index('Date')[col].astype(float).dropna()
            evaluate_feature_metrics(col, history_series, prediction_series, metrics_out_raw, distribution_out_raw)

        if bias_corrections and not pred_df.empty:
            if apply_bias_corrections_to_dataframe(pred_df, bias_corrections):
                print(f"[LOG] Applied bias corrections for {symbol_code}: {bias_corrections}")

        metrics_out = {}
        distribution_out = {}
        for col in PLOT_FEATURE_COLUMNS:
            if col not in actual_df.columns:
                actual_df[col] = np.nan
            history_series = actual_df.set_index('Date')[col].astype(float).dropna()
            prediction_series = pd.Series(dtype=float)
            if col in pred_df.columns:
                prediction_series = pred_df.set_index('Date')[col].astype(float).dropna()
            if not args.no_plot:
                plot_feature_comparison(
                    symbol_code,
                    model_mode,
                    col,
                    history_series,
                    prediction_series,
                    Path(png_path) / "predict",
                    prefix="predict",
                )
            evaluate_feature_metrics(col, history_series, prediction_series, metrics_out, distribution_out)
        
        print(f"[LOG] distribution_out keys: {list(distribution_out.keys())} biases: {[distribution_out.get(k,{}).get('bias','?') for k in distribution_out]}")
        if distribution_out_raw:
            save_bias_corrections(symbol_code, model_mode, distribution_out_raw, smoothing=0.5)
            print(f"[LOG] Bias saved")
        
        if metrics_out:
            output_dir = Path("output")
            output_dir.mkdir(exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d%H%M%S")
            metrics_path = output_dir / f"metrics_{symbol_code}_{model_mode}_{ts}.json"
            payload = {
                "regression": metrics_out,
                "distribution": distribution_out,
                "meta": {
                    "std_ratio_warning": STD_RATIO_WARNING,
                    "bias_warning": BIAS_WARNING,
                    "generated_at": ts,
                    "symbol": symbol_code,
                    "mode": model_mode,
                },
            }
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            print(f"[LOG] Metrics saved: {metrics_path}")
        
        return predict_list


def main(argv=None):
    """主函数"""
    global args, PKL, drop_last, device, train_pkl_path
    args = parser.parse_args(argv)
    
    # 设备设置
    if args.cpu == 1:
        device = torch.device('cpu')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 使用命令行指定的 pkl 路径
    train_pkl_path = args.pkl_path
    PKL = args.pkl
    drop_last = False
    
    # 设置测试股票代码（优先使用命令行参数，未指定时才用 config 默认值）
    if not args.test_code:
        args.test_code = stock_code
    print("args.test_code : "+args.test_code)
    
    # 如果未指定测试代码，则尝试从文件读取
    if not args.test_code:
        fallback_path = root_dir / 'test_codes.txt'
        candidate_code = None
        if fallback_path.exists():
            try:
                lines = fallback_path.read_text(encoding='utf-8').splitlines()
            except UnicodeDecodeError:
                lines = fallback_path.read_text(encoding='gbk', errors='ignore').splitlines()
            candidates = [line.strip() for line in lines if line.strip()]
            if candidates:
                candidate_code = random.choice(candidates)
                print(f'[LOG] test_code not provided; randomly selected {candidate_code}')
        if candidate_code is None:
            raise ValueError('test_code is empty and no valid entries found in test_codes.txt')
        args.test_code = candidate_code
    
    # 初始化模型并进行预测
    _init_models(args.test_code)
    predict([args.test_code])


class Predictor:
    """预测器类，提供更友好的API"""
    def __init__(self, model_type='lstm', device_type='cpu'):
        self.args = argparse.Namespace(**vars(DefaultArgs()))
        self.args.model = model_type
        self.args.cpu = 1 if device_type.lower() == 'cpu' else 0

    def predict(self, test_code: str):
        global args
        self.args.test_code = test_code
        args = self.args
        _init_models(test_code)
        return predict([test_code])


def create_predictor(model_type='lstm', device_type='cpu'):
    """创建预测器实例的工厂函数"""
    return Predictor(model_type, device_type)


if __name__ == '__main__':
    main()