import random
import argparse
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import numpy as np
import os
import sys
import json
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent.parent
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import torch
from stock_prediction.trainer import Trainer, EarlyStopping, EarlyStoppingConfig

from stock_prediction.models import (
    LSTM,  # LSTM模型
    AttentionLSTM,  # 注意力LSTM模型
    BiLSTM,  # 双向LSTM
    TCN,  # 时序卷积网络
    MultiBranchNet,  # 多分支网络
    TransformerModel,  # Transformer模型
    CNNLSTM,  # CNN+LSTM混合模型
    TemporalHybridNet,  # 时序混合网络
    PTFTVSSMEnsemble,  # PTFT-VSSM集成模型
    PTFTVSSMLoss,  # PTFT-VSSM损失函数
    DiffusionForecaster,  # 扩散预测模型
    GraphTemporalModel,  # 图时序模型
    HybridLoss,  # 混合损失函数
)
from stock_prediction.hybrid_config import get_adaptive_hybrid_config  # 混合模型配置
from stock_prediction.metrics import metrics_report, distribution_report  # 评估指标
from stock_prediction.diagnostics import (  # 诊断工具
    evaluate_feature_metrics,
    STD_RATIO_WARNING,
    BIAS_WARNING,
    load_bias_corrections,
    save_bias_corrections,
    apply_bias_corrections_to_dataframe,
)

# 导入共享工具模块（显式导入）
try:
    from .common import (
        canonical_symbol, record_symbol_norm, deep_copy_queue,
        pad_input, custom_collate, normalize_date_column,
        ensure_queue_compatibility, plot_feature_comparison,
        load_data, save_model, thread_save_model, cross_entropy,
        Stock_Data, stock_queue_dataset, DataLoaderX,
        CustomSchedule, import_csv, add_target,
        PLOT_FEATURE_COLUMNS, feature_engineer,
    )
    from .init import (
        INPUT_DIMENSION, OUTPUT_DIMENSION, SEQ_LEN, BATCH_SIZE,
        NHEAD, D_MODEL, NUM_WORKERS, TQDM_NCOLS, BUFFER_SIZE,
        LEARNING_RATE, WEIGHT_DECAY, EPOCH, WARMUP_STEPS,
        SAVE_INTERVAL, SAVE_NUM_ITER, SAVE_NUM_EPOCH,
        mean_list, std_list, show_list, name_list, use_list,
        saved_mean_list, saved_std_list, test_mean_list, test_std_list,
        symbol_norm_map, symbol, device, data_queue, pd, np,
        torch, nn, optim, tqdm, dill, time, copy, queue, os, glob,
        NoneDataFrame, checkpoint, safe_save,
        train_path, test_path, daily_path, pkl_path, handle_path,
        stock_data_queue, stock_list_queue, test_queue, csv_queue, df_queue,
        loss_list, data_list, DataLoader, Dataset,
    )
except ImportError:
    from stock_prediction.common import (
        canonical_symbol, record_symbol_norm, deep_copy_queue,
        pad_input, custom_collate, normalize_date_column,
        ensure_queue_compatibility, plot_feature_comparison,
        load_data, save_model, thread_save_model, cross_entropy,
        Stock_Data, stock_queue_dataset, DataLoaderX,
        CustomSchedule, import_csv, add_target,
        PLOT_FEATURE_COLUMNS, feature_engineer,
    )
    from stock_prediction.init import (
        INPUT_DIMENSION, OUTPUT_DIMENSION, SEQ_LEN, BATCH_SIZE,
        NHEAD, D_MODEL, NUM_WORKERS, TQDM_NCOLS, BUFFER_SIZE,
        LEARNING_RATE, WEIGHT_DECAY, EPOCH, WARMUP_STEPS,
        SAVE_INTERVAL, SAVE_NUM_ITER, SAVE_NUM_EPOCH,
        mean_list, std_list, show_list, name_list, use_list,
        saved_mean_list, saved_std_list, test_mean_list, test_std_list,
        symbol_norm_map, symbol, device, data_queue, pd, np,
        torch, nn, optim, tqdm, dill, time, copy, queue, os, glob,
        NoneDataFrame, checkpoint, safe_save,
        train_path, test_path, daily_path, pkl_path, handle_path,
        stock_data_queue, stock_list_queue, test_queue, csv_queue, df_queue,
        loss_list, data_list, DataLoader, Dataset,
    )

# 加载应用程序配置
from stock_prediction.app_config import AppConfig
config = AppConfig.from_env_and_yaml(str(root_dir / 'config' / 'config.yaml'))  # 从环境和YAML文件加载配置

# 从配置中提取关键参数
time_interval = str(config.time_interval)  # 时间间隔（分钟）
train_pkl_path = config.train_pkl_path  # 训练数据pkl文件路径
png_path = config.png_path  # 图像保存路径
model_path = config.model_path  # 模型保存路径
feature_settings = getattr(config, "features", None)  # 特征设置

# 模块级默认值：main() 里会按 args 重新赋值，这里保证各辅助函数访问不报 NameError
PKL = True
cnname = ""  # 当前股票名称（用于图表文件名），无数据时为空串

# 符号嵌入（股票代码嵌入）相关配置
SYMBOL_EMBED_ENABLED = bool(getattr(feature_settings, "use_symbol_embedding", False))  # 是否启用符号嵌入
SYMBOL_EMBED_DIM = int(getattr(feature_settings, "symbol_embedding_dim", 16))  # 嵌入维度
SYMBOL_EMBED_MAX = int(os.getenv("SYMBOL_EMBED_MAX", "4096"))  # 最大符号数，从环境变量读取

# 计算符号词汇表大小
_symbol_vocab = len(feature_engineer.get_symbol_indices()) if SYMBOL_EMBED_ENABLED else 0
if SYMBOL_EMBED_ENABLED:
    SYMBOL_VOCAB_SIZE = _symbol_vocab if _symbol_vocab > 0 else SYMBOL_EMBED_MAX
    SYMBOL_VOCAB_SIZE = min(max(SYMBOL_VOCAB_SIZE, 1), SYMBOL_EMBED_MAX)  # 确保在合理范围内
else:
    SYMBOL_VOCAB_SIZE = max(_symbol_vocab, 1)

# 命令行参数解析器定义
parser = argparse.ArgumentParser()
# 添加各种命令行参数
parser.add_argument('--mode', default="train", type=str, help="select running mode: train, test, predict")
parser.add_argument('--model', default="hybrid", type=str, help="available model names (e.g. lstm, transformer, hybrid, ptft_vssm, diffusion, graph)")
parser.add_argument('--begin_code', default="", type=str, help="begin code")
parser.add_argument('--cpu', default=0, type=int, help="only use cpu")
parser.add_argument('--pkl', default=1, type=int, help="use pkl file instead of csv file")
parser.add_argument('--pkl_queue', default=1, type=int, help="use pkl queue instead of csv file")
parser.add_argument('--test_code', default="", type=str, help="test code")
parser.add_argument('--test_gpu', default=1, type=int, help="test method use gpu or not")
parser.add_argument('--predict_days', default=0, type=int, help="number of the predict days,Positive numbers use interval prediction algorithm, 0 and negative numbers use date prediction algorithm")
parser.add_argument('--api', default="akshare", type=str, help="api-interface, tushare, akshare or yfinance")
parser.add_argument('--trend', default=0, type=int, help="predict the trend of stock, not the price")
parser.add_argument('--epoch', default=5, type=int, help="training epochs")
parser.add_argument('--plot_days', default=30, type=int, help="history days to display in test/predict plots")
parser.add_argument('--full_train', default=0, type=int, help="train on full dataset without validation/test (1 to enable)")
parser.add_argument('--hybrid_size', default="auto", type=str, help="Hybrid model size: auto (data-adaptive), tiny, small, medium, large, full")
parser.add_argument('--hybrid_mse_weight', default=1.0, type=float, help="HybridLoss MSE weight")
parser.add_argument('--hybrid_quantile_weight', default=0.1, type=float, help="HybridLoss quantile loss weight")
parser.add_argument('--hybrid_direction_weight', default=0.05, type=float, help="HybridLoss direction consistency weight")
parser.add_argument('--hybrid_regime_weight', default=0.05, type=float, help="HybridLoss regime alignment weight")
parser.add_argument('--hybrid_volatility_weight', default=0.12, type=float, help="HybridLoss volatility penalty weight")
parser.add_argument('--hybrid_extreme_weight', default=0.02, type=float, help="HybridLoss extreme value penalty weight")
parser.add_argument('--hybrid_mean_weight', default=0.05, type=float, help="HybridLoss mean alignment weight")
parser.add_argument('--hybrid_return_weight', default=0.08, type=float, help="HybridLoss return series alignment weight")

# 默认参数类（用于测试和直接导入）
class DefaultArgs:
    mode = "train"
    model = "hybrid"
    begin_code = ""
    cpu = 0
    pkl = 1
    pkl_queue = 1
    test_code = ""
    test_gpu = 1
    predict_days = 0
    api = "akshare"
    trend = 0
    epoch = 5
    plot_days = 30
    full_train = 0
    hybrid_size = "auto"
    full_train = 0
    hybrid_mse_weight = 1.0
    hybrid_quantile_weight = 0.1
    hybrid_direction_weight = 0.05
    hybrid_regime_weight = 0.05
    hybrid_volatility_weight = 0.12
    hybrid_extreme_weight = 0.02
    hybrid_mean_weight = 0.05
    hybrid_return_weight = 0.08

args = DefaultArgs()  # 创建默认参数实例

# 初始化模块级状态变量
last_save_time = 0  # 上次保存模型的时间戳
iteration = 0  # 迭代次数
batch_none = 0  # 空批次数
data_none = 0  # 空数据次数
loss = None  # 当前损失值
lo_list = []  # 损失值列表（用于记录）
loss_list = []  # 训练损失列表
last_loss = 1e10  # 上一次损失值（初始化为大数）
lr_scheduler = None  # 学习率调度器

# 如果使用CUDA设备，启用cudnn基准测试以加速
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True

def resolve_plot_window(total_length: int) -> int:
    """计算绘图窗口大小
    
    Args:
        total_length: 总数据长度
        
    Returns:
        绘图窗口大小（当plot_days=0时返回完整历史数据）
    """
    plot_days_value = int(getattr(args, "plot_days", 30))
    if plot_days_value == 0:
        return max(total_length, 0)
    if total_length <= 0:
        return max(plot_days_value, 1)
    return max(1, min(plot_days_value, total_length))  # 确保在合理范围内


# --- 训练器集成相关函数 ---
def build_scheduler(cfg, optimizer):
    """构建学习率调度器"""
    if cfg.scheduler_type == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.scheduler_step_size, gamma=cfg.scheduler_gamma)
    elif cfg.scheduler_type == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=cfg.early_stopping_patience, factor=cfg.scheduler_gamma)
    else:
        return None

def build_early_stopping(cfg):
    """构建早停机制"""
    return EarlyStopping(EarlyStoppingConfig(patience=cfg.early_stopping_patience, min_delta=cfg.early_stopping_min_delta, mode="min"))

def save_best_callback(context):
    """保存最佳模型的回调函数"""
    # context: {"epoch", "best", "train_loss", "val_loss"}
    thread_save_model(model, optimizer, save_path, True, int(args.predict_days))
    try:
        with open("loss.txt", "w") as file:
            file.write(str(context.get("best", "")))  # 保存最佳损失值
    except Exception:
        pass  # 忽略保存失败


def _apply_norm_from_params(norm_params, symbol=None):
    """应用保存的标准化参数并刷新符号标准化映射
    
    Args:
        norm_params: 标准化参数字典
        symbol: 股票代码符号
    """
    symbol_key = canonical_symbol(symbol)  # 规范化符号格式
    per_symbol = norm_params.get("per_symbol") or norm_params.get("per_symbol_stats")

    # 如果是每个符号的统计数据，记录到symbol_norm_map中
    if isinstance(per_symbol, dict):
        for sym, stats in per_symbol.items():
            means = stats.get("mean_list")
            stds = stats.get("std_list")
            if means and stds:
                record_symbol_norm(sym, means, stds)

    # 确定使用哪个统计数据（特定符号或全局）
    target_stats = None
    missing_symbol_stats = False
    if symbol_key and isinstance(per_symbol, dict):
        target_stats = per_symbol.get(symbol_key)
        if target_stats is None:
            missing_symbol_stats = True
    elif symbol_key and not isinstance(per_symbol, dict):
        missing_symbol_stats = True
    if target_stats is None:
        target_stats = norm_params

    # 提取统计数据
    means = target_stats.get("mean_list")
    stds = target_stats.get("std_list")
    shows = target_stats.get("show_list") or norm_params.get("show_list")
    names = target_stats.get("name_list") or norm_params.get("name_list")

    # 更新全局列表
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

    # 警告缺失特定符号的统计数据
    if missing_symbol_stats and symbol_key:
        print(f"[WARN] No symbol-specific normalization stats found for {symbol_key}; using global statistics.")

    # 记录特定符号的标准化参数
    if symbol_key and means and stds:
        record_symbol_norm(symbol_key, means, stds)


def _warn_if_norm_mismatch(symbol_key, observed_means, observed_stds, context):
    """检查标准化参数是否匹配，如果不匹配则发出警告"""
    if not symbol_key:
        return
    expected = symbol_norm_map.get(symbol_key)  # 获取预期的标准化参数
    if not expected:
        return
    try:
        # 计算观察值和预期值之间的差异
        obs_mean = np.asarray(observed_means, dtype=float)
        obs_std = np.asarray(observed_stds, dtype=float)
        exp_mean = np.asarray(expected.get("mean_list", []), dtype=float)
        exp_std = np.asarray(expected.get("std_list", []), dtype=float)
        
        mean_diff = None
        std_diff = None
        if exp_mean.size and obs_mean.size and exp_mean.shape == obs_mean.shape:
            mean_diff = float(np.max(np.abs(exp_mean - obs_mean)))  # 计算平均值的最大差异
        if exp_std.size and obs_std.size and exp_std.shape == obs_std.shape:
            std_diff = float(np.max(np.abs(exp_std - obs_std)))  # 计算标准差的最大差异
            
        threshold = 1e-3  # 差异阈值
        if (mean_diff is not None and mean_diff > threshold) or (std_diff is not None and std_diff > threshold):
            print(f"[WARN] Normalization mismatch detected for {symbol_key} during {context}: "
                  f"mean diff={mean_diff if mean_diff is not None else 'n/a'}, "
                  f"std diff={std_diff if std_diff is not None else 'n/a'}")
    except Exception:
        pass  # 忽略计算异常

def train_with_trainer(train_loader, val_loader=None, epoch_count=1):
    """使用训练器进行训练
    
    Args:
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器（可选）
        epoch_count: 训练轮数
        
    Returns:
        训练历史记录
    """
    scheduler = build_scheduler(config, optimizer)  # 构建学习率调度器
    # 如果 config 没有指定 scheduler，使用全局 CustomSchedule
    if scheduler is None:
        scheduler = lr_scheduler
    early_stopping = build_early_stopping(config)  # 构建早停机制
    
    epoch_count = max(1, int(epoch_count))  # 确保至少训练一个epoch
    
    # 创建训练器实例
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        train_loader=train_loader,
        val_loader=val_loader,
        scheduler=scheduler,
        early_stopping=early_stopping,
        epoch_count=epoch_count,
        scaler=None,
        use_amp=False,  # 不使用自动混合精度
        callbacks={"on_improve": save_best_callback},  # 改进时保存模型
        show_progress=True,
        predict_days=int(args.predict_days),
    )
    
    history = trainer.fit()  # 开始训练
    train_with_trainer.last_history = history  # 将历史记录附加到函数上以供全局访问
    return history


def test(dataset, testmodel=None, dataloader_mode=0, norm_symbol=None):
    """测试模型性能
    
    Args:
        dataset: 测试数据集
        testmodel: 测试模型（可选，如果为None则加载保存的模型）
        dataloader_mode: 数据加载器模式
        norm_symbol: 标准化符号
        
    Returns:
        测试损失，预测列表，数据加载器
    """
    if getattr(args, "full_train", False):
        return -1, -1, None  # 如果启用了完整训练，不进行测试
    
    # 声明全局变量
    global drop_last, total_test_length
    global test_model
    global test_mean_list, test_std_list
    
    # 获取标准化符号
    symbol_key = canonical_symbol(norm_symbol)
    if not symbol_key:
        candidate_symbol = getattr(args, "test_code", "")
        if candidate_symbol and str(candidate_symbol).lower() != "all":
            symbol_key = canonical_symbol(candidate_symbol)
    
    # 初始化预测和准确率列表
    predict_list = []
    accuracy_list = []
    
    # 确定是否使用GPU
    use_gpu = device.type == "cuda" and getattr(args, "test_gpu", 1) == 1 and torch.cuda.is_available()
    pin_memory = use_gpu  # 如果使用GPU则启用内存锁定
    
    # 根据数据加载器模式创建不同的数据集和数据加载器
    if dataloader_mode in [0, 2]:
        # 模式0和2：使用Stock_Data类
        stock_predict = Stock_Data(
            mode=dataloader_mode,
            dataFrame=dataset,
            label_num=OUTPUT_DIMENSION,
            predict_days=int(args.predict_days),
            trend=int(args.trend),
            norm_symbol=symbol_key,
        )
        dataloader = DataLoader(dataset=stock_predict, batch_size=BATCH_SIZE, shuffle=False, drop_last=drop_last, num_workers=NUM_WORKERS, pin_memory=pin_memory)
    elif dataloader_mode in [1]:
        # 模式1：使用队列数据集
        _stock_test_data_queue = deep_copy_queue(dataset)
        stock_test = stock_queue_dataset(mode=1, data_queue=_stock_test_data_queue, label_num=OUTPUT_DIMENSION, buffer_size=BUFFER_SIZE, total_length=total_test_length,predict_days=int(args.predict_days),trend=int(args.trend))
        dataloader=DataLoader(dataset=stock_test,batch_size=BATCH_SIZE,shuffle=False,drop_last=drop_last, num_workers=NUM_WORKERS, pin_memory=pin_memory, collate_fn=custom_collate)
    elif dataloader_mode in [3]:
        # 模式3：测试模式
        stock_predict = Stock_Data(
            mode=1,
            dataFrame=dataset,
            label_num=OUTPUT_DIMENSION,
            predict_days=int(args.predict_days),
            trend=int(args.trend),
            norm_symbol=symbol_key,
        )
        # 检查标准化参数是否匹配
        if symbol_key and test_mean_list:
            _warn_if_norm_mismatch(symbol_key, test_mean_list, test_std_list, "test-dataloader")
        dataloader = DataLoader(dataset=stock_predict, batch_size=BATCH_SIZE, shuffle=False, drop_last=drop_last, num_workers=NUM_WORKERS, pin_memory=pin_memory)

    # 如果没有提供测试模型，则尝试加载保存的模型
    if testmodel is None:
        predict_days = int(args.predict_days)
        # 构建检查点文件前缀
        ckpt_prefix = f"{save_path}_out{OUTPUT_DIMENSION}_time{SEQ_LEN}"
        if predict_days > 0:
            ckpt_prefix += f"_pre{predict_days}"
        
        # 尝试的候选模型文件列表
        candidates = [
            f"{ckpt_prefix}_Model.pkl",
            f"{ckpt_prefix}_Model_best.pkl",
        ]
        
        loaded = False
        for candidate in candidates:
            if os.path.exists(candidate):
                # 尝试加载标准化参数
                norm_file = candidate.replace("_Model.pkl", "_norm_params.json").replace("_Model_best.pkl", "_norm_params_best.json")
                if os.path.exists(norm_file):
                    try:
                        with open(norm_file, 'r', encoding='utf-8') as f:
                            norm_params = json.load(f)
                        _apply_norm_from_params(norm_params, symbol=symbol_key)
                        print(f"[LOG] Loaded normalization params from {norm_file}")
                        if symbol_key and symbol_key in symbol_norm_map:
                            stats = symbol_norm_map[symbol_key]
                            print(f"[LOG] Using symbol-specific norm stats for {symbol_key} "
                                  f"(features={len(stats.get('mean_list', []))})")
                        else:
                            print(f"[LOG] Using global normalization stats (features={len(mean_list)})")
                    except Exception as e:
                        print(f"[WARN] Failed to load normalization params from {norm_file}: {e}")
                
                # 尝试加载模型参数配置
                args_file = candidate.replace("_Model.pkl", "_Model_args.json").replace("_Model_best.pkl", "_Model_best_args.json")
                if os.path.exists(args_file):
                    try:
                        with open(args_file, 'r', encoding='utf-8') as f:
                            model_args = json.load(f)
                        
                        # 根据模型模式使用保存的参数重新创建模型
                        if model_mode == "LSTM":
                            from stock_prediction.models import LSTM
                            test_model = LSTM(**model_args)
                        elif model_mode == "GRU":
                            from stock_prediction.models import GRU
                            test_model = GRU(**model_args)
                        elif model_mode == "TRANSFORMER":
                            from stock_prediction.models import Transformer
                            test_model = Transformer(**model_args)
                        elif model_mode == "HYBRID":
                            from stock_prediction.models import TemporalHybridNet
                            test_model = TemporalHybridNet(**model_args)
                        elif model_mode == "PTFT_VSSM":
                            from stock_prediction.models import PTFTVSSMEnsemble
                            test_model = PTFTVSSMEnsemble(**model_args)
                        elif model_mode == "DIFFUSION":
                            from stock_prediction.models import DiffusionLSTM
                            test_model = DiffusionLSTM(**model_args)
                        elif model_mode == "GRAPH":
                            from stock_prediction.models import GraphLSTM
                            test_model = GraphLSTM(**model_args)
                        elif model_mode == "CNNLSTM":
                            from stock_prediction.models import CNNLSTM
                            test_model = CNNLSTM(**model_args)
                        
                        # 将模型移动到正确的设备
                        if args.test_gpu == 0:
                            test_model = test_model.to('cpu', non_blocking=True)
                        else:
                            test_model = test_model.to(device, non_blocking=True)
                        print(f"[LOG] Loaded model args from {args_file}")
                    except Exception as e:
                        print(f"[WARN] Failed to load model args from {args_file}: {e}, using default test_model")
                
                # 加载模型状态字典
                test_model.load_state_dict(torch.load(candidate))
                loaded = True
                break
                
        if not loaded:
            tqdm.write("No model found")
            return -1, -1, -1  # 返回错误代码
    else:
        test_model = testmodel  # 使用提供的测试模型
    
    test_model.eval()  # 设置为评估模式
    accuracy_fn = nn.MSELoss()  # 使用MSE作为准确率指标
    pbar = tqdm(total=len(dataloader), leave=False, ncols=TQDM_NCOLS)  # 进度条
    
    with torch.no_grad():  # 禁用梯度计算
        for batch in dataloader:
            try:
                if batch is None:
                    pbar.update(1)
                    continue
                    
                # 解析批次数据（支持多种格式）
                if isinstance(batch, (list, tuple)):
                    if len(batch) == 3:
                        data, label, symbol_idx = batch  # 包含符号索引
                    else:
                        data, label = batch[0], batch[1]
                        symbol_idx = None
                else:
                    data, label = batch
                    symbol_idx = None
                    
                # 检查数据是否为空
                if data is None or label is None:
                    pbar.update(1)
                    continue
                
                # 将数据移动到相应的设备（GPU或CPU）
                if args.test_gpu == 1:
                    data, label = data.to(device, non_blocking=True), label.to(device, non_blocking=True)
                    if symbol_idx is not None:
                        symbol_idx = symbol_idx.to(device, non_blocking=True).long()
                else:
                    data, label = data.to("cpu", non_blocking=True), label.to("cpu", non_blocking=True)
                    if symbol_idx is not None:
                        symbol_idx = symbol_idx.to("cpu", non_blocking=True).long()
                
                # 检查数据是否包含NaN或inf
                if torch.isnan(data).any() or torch.isinf(data).any():
                    tqdm.write(f"test error: data has nan or inf, skip batch")
                    pbar.update(1)
                    continue
                if torch.isnan(label).any() or torch.isinf(label).any():
                    tqdm.write(f"test error: label has nan or inf, skip batch")
                    pbar.update(1)
                    continue
                
                # 根据模型类型进行前向传播
                if model_mode == "MULTIBRANCH":
                    # 多分支网络：将数据分为价格特征和技术特征
                    price_dim = INPUT_DIMENSION // 2
                    tech_dim = INPUT_DIMENSION - price_dim
                    price_x = data[:, :, :price_dim]
                    tech_x = data[:, :, price_dim:]
                    predict = test_model.forward(price_x, tech_x)
                elif model_mode == "TRANSFORMER":
                    # Transformer模型：需要填充输入
                    data = pad_input(data)
                    predict = test_model.forward(data, label, int(args.predict_days))
                else:
                    # 其他模型：可能也需要填充输入
                    data = pad_input(data)
                    if symbol_idx is not None:
                        predict = test_model(data, symbol_index=symbol_idx)  # 传入符号索引
                    else:
                        predict = test_model(data)
                
                predict_list.append(predict)  # 收集预测结果
                
                # 计算准确率（如果预测和标签形状匹配）
                if(predict.shape == label.shape):
                    accuracy = accuracy_fn(predict, label)
                    
                    # 确保准确率是有限值
                    if not torch.isfinite(accuracy):
                        tqdm.write(f"test warning: accuracy is not finite (nan/inf), skip batch")
                        pbar.update(1)
                        continue
                    
                    if is_number(str(accuracy.item())):
                        accuracy_list.append(accuracy.item())
                    
                    # 更新进度条描述
                    if dataloader_mode not in [2]:
                        pbar.set_description(f"test accuracy: {np.mean(accuracy_list):.2e}")
                    pbar.update(1)
                else:
                    tqdm.write(f"test error: predict.shape != label.shape")
                    pbar.update(1)
                    continue
            except Exception as e:
                tqdm.write(f"test error: {e}")
                pbar.update(1)
                continue
    
    # 显示最终测试准确率
    if dataloader_mode not in [2]:
        tqdm.write(f"test accuracy: {np.mean(accuracy_list)}")
    
    pbar.close()  # 关闭进度条
    
    if not accuracy_list:
        accuracy_list = [0]  # 如果没有准确率数据，设为0
    
    test_loss = np.mean(accuracy_list)  # 计算平均测试损失
    
    # 检查标准化参数是否匹配
    if symbol_key and dataloader_mode in [3] and len(test_mean_list) and len(test_std_list):
        _warn_if_norm_mismatch(symbol_key, test_mean_list, test_std_list, "test")
    
    return test_loss, predict_list, dataloader


def predict(test_codes):
    """使用模型进行预测
    
    Args:
        test_codes: 要预测的股票代码列表
    """
    global model_mode
    print("test_code=", test_codes)
    
    # 加载数据（根据PKL设置选择不同方式）
    if PKL == 0:
        # 不使用PKL：从CSV加载数据
        load_data(test_codes, data_queue=data_queue)
        try:
            data = data_queue.get(timeout=30)
        except queue.Empty:
            print("Error: data_queue is empty")
            return
    else:
        # 使用PKL：从pkl文件加载数据
        _data = NoneDataFrame
        with open(train_pkl_path, 'rb') as f:
            data_queue = ensure_queue_compatibility(dill.load(f))
        while data_queue.empty() == False:
            try:
                item = data_queue.get(timeout=30)
                if str(item['ts_code'].iloc[0]).zfill(6) in test_codes:
                    _data = item
                    break
            except queue.Empty:
                break
    
    data_queue = queue.Queue()  # 重置数据队列
    data = copy.deepcopy(_data)  # 深度复制数据
    
    data = normalize_date_column(data)  # 标准化日期列
    
    # 数据验证
    if data.empty or data["ts_code"].iloc[0] == "None":
        print("Error: data is empty or ts_code is None")
        return

    if str(data['ts_code'].iloc[0]).zfill(6) != str(test_codes[0]):
        print("Error: ts_code is not match")
        return

    predict_size = int(data.shape[0])
    if predict_size < SEQ_LEN:
        print("Error: train_size is too small or too large")
        return

    # 准备预测数据
    predict_data = normalize_date_column(copy.deepcopy(data))
    spliced_data = normalize_date_column(copy.deepcopy(data))
    history_window = resolve_plot_window(spliced_data.shape[0])  # 计算历史窗口大小
    predicted_rows: list[dict] = []  # 存储预测行的列表
    
    if predict_data.empty:
        print("Error: Train_data or Test_data is None")
        return
    
    symbol_code = str(test_codes[0]).split('.')[0].zfill(6)  # 提取并格式化股票代码
    
    # 根据预测天数选择预测策略
    if int(args.predict_days) <= 0:
        # 日期预测算法：逐日预测
        predict_days = abs(int(args.predict_days)) or 1
        pbar = tqdm(total=predict_days, leave=False, ncols=TQDM_NCOLS)
        
        while predict_days > 0:
            lastdate = pd.to_datetime(predict_data["Date"].iloc[0])  # 最后日期
            
            if args.api == "tushare":
                lastclose = float(predict_data["Close"].iloc[0])  # 最后收盘价
            
            # 准备特征数据
            feature_frame = predict_data.drop(columns=['ts_code', 'Date']).copy()
            feature_frame = feature_frame.fillna(feature_frame.median(numeric_only=True))
            
            # 测试/预测
            test_loss, predict_list, _ = test(feature_frame, dataloader_mode=2, norm_symbol=symbol_code)
            if test_loss == -1 and predict_list == -1:
                return
            
            # 处理预测结果
            rows = []
            for items in predict_list:
                items = items.to("cpu", non_blocking=True)
                for idxs in items:
                    row = []
                    for index, item in enumerate(idxs):
                        if use_list[index] == 1:  # 只处理需要显示的特征
                            # 反标准化：将标准化值转换回原始值
                            row.append(float((item * std_list[index] + mean_list[index]).detach().numpy()))
                    if row:
                        rows.append(row)
            
            print("time_interval : " + time_interval)
            
            # 构建新的数据行
            date_obj = lastdate + timedelta(minutes=int(time_interval))  # 计算下一个时间点
            tmp_data = [test_codes[0], date_obj]  # 股票代码和日期
            
            if rows:
                # 模型输出顺序 = use_list 中为 1 的特征按 name_list 排列（如 [open, close, high, low]），
                # 需按 spliced_data 列顺序（Open/High/Low/Close）重排，避免 High/Low/Close 错位。
                _pred_names = [name_list[i] for i in range(len(use_list)) if use_list[i] == 1]
                pred_by_name = {name: rows[0][j] for j, name in enumerate(_pred_names)}
                tmp_data.extend(
                    pred_by_name.get(col.lower(), 0.0)
                    for col in spliced_data.columns[2:2 + len(rows[0])]
                )
            
            # 添加其他特征的平均值（用于填充缺失值）
            _splice_data = copy.deepcopy(spliced_data).drop(columns=['ts_code', 'Date'])
            df_mean = _splice_data.mean().tolist()
            
            if args.api == "tushare":
                for index in range(len(tmp_data) - 2, len(df_mean) - 1):
                    tmp_data.append(df_mean[index])
                tmp_data.append(lastclose)  # 添加最后收盘价
            else:
                for index in range(len(tmp_data) - 2, len(df_mean)):
                    tmp_data.append(-0.0)  # 填充零值
            
            # 创建新的DataFrame行
            tmp_df = pd.DataFrame([tmp_data], columns=spliced_data.columns)
            predicted_rows.append(tmp_df.iloc[0].to_dict())  # 保存预测行
            
            # 更新预测数据：将新行拼接到开头
            predict_data = pd.concat([tmp_df, spliced_data], axis=0, ignore_index=True)
            spliced_data = normalize_date_column(copy.deepcopy(predict_data))
            predict_data['Date'] = pd.to_datetime(predict_data['Date'])
            
            # 根据API调整数据格式
            if args.api in ("akshare", "yfinance"):
                # 转换数据类型
                predict_data[['Open', 'High', 'Low', 'Close', 'change', 'pct_change', 'Volume', 'amount', 'amplitude', 'exchange_rate']] = (
                    predict_data[['Open', 'High', 'Low', 'Close', 'change', 'pct_change', 'Volume', 'amount', 'amplitude', 'exchange_rate']].astype('float64')
                )
                predict_data['Date'] = predict_data['Date'].dt.strftime('%Y%m%d %H%M%S')  # 格式化日期
                # 重命名列以匹配API格式
                predict_data.rename(
                    columns={
                        'Date': 'trade_date', 'Open': 'open',
                        'High': 'high', 'Low': 'low',
                        'Close': 'close', 'Volume': 'vol'},
                    inplace=True)
                # 选择需要的列
                predict_data = predict_data.loc[:, [
                    "ts_code", "trade_date", "open", "high", "low", "close",
                    "change", "pct_change", "vol", "amount", "amplitude", "exchange_rate"
                ]]
            elif args.api == "tushare":
                predict_data['Date'] = predict_data['Date'].dt.strftime('%Y%m%d')
                predict_data = predict_data.loc[:, [
                    "ts_code", "Date", "Open", "Close", "High", "Low",
                    "Volume", "amount", "amplitude", "pct_change", "change", "exchange_rate"
                ]]
                predict_data.rename(
                    columns={
                        'Date': 'trade_date', 'Open': 'open',
                        'High': 'high', 'Low': 'low',
                        'Close': 'close', 'Volume': 'vol'},
                    inplace=True)

            # 保存预测数据到CSV
            predict_data.to_csv(test_path, sep=',', index=False, header=True)
            
            # 重新加载数据
            load_data([test_codes[0]], None, test_path, data_queue=data_queue)
            while data_queue.empty() is False:
                try:
                    predict_data = data_queue.get(timeout=30)
                    predict_data = normalize_date_column(predict_data)
                    break
                except queue.Empty:
                    break

            predict_days -= 1  # 减少剩余预测天数
            pbar.update(1)  # 更新进度条
        
        pbar.close()  # 关闭进度条

        # 准备绘图数据
        full_df = spliced_data.copy()
        full_df['Date'] = pd.to_datetime(full_df['Date'])
        predicted_df = pd.DataFrame(predicted_rows)
        if not predicted_df.empty:
            predicted_df['Date'] = pd.to_datetime(predicted_df['Date'])
        
        # 提取历史数据用于对比
        history_df = full_df.iloc[len(predicted_rows):len(predicted_rows) + history_window].copy()
        history_df['Date'] = pd.to_datetime(history_df['Date'])
        history_df = history_df.sort_values('Date').tail(history_window)  # 按日期排序并取最后N个

        # 应用偏置校正
        bias_corrections = load_bias_corrections(symbol_code, model_mode)

        # 先基于"未校正"预测计算偏差用于保存（避免校正量自我衰减减半）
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

        # 为每个特征绘制对比图
        for col in PLOT_FEATURE_COLUMNS:
            if col not in history_df.columns:
                continue
            history_series = history_df.set_index('Date')[col].astype(float).dropna()
            prediction_series = pd.Series(dtype=float)
            if not predicted_df.empty and col in predicted_df.columns:
                prediction_series = predicted_df.set_index('Date')[col].astype(float).dropna()
            
            # 绘制特征对比图
            plot_feature_comparison(
                symbol_code,
                model_mode,
                col,
                history_series,
                prediction_series,
                Path(png_path) / "predict",
                prefix="predict",
            )
        
        # 收集评估指标（校正后）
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

        # 保存偏置校正和评估指标（保存"未校正"预测的偏差）
        if distribution_out_raw:
            save_bias_corrections(symbol_code, model_mode, distribution_out_raw, smoothing=0.5)
        if metrics_out:
            output_dir = Path("output")
            output_dir.mkdir(exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d%H%M%S")  # 时间戳
            metrics_path = output_dir / f"metrics_{symbol_code}_{model_mode}_{ts}.json"
            payload = {
                "regression": metrics_out,  # 回归指标
                "distribution": distribution_out,  # 分布指标
                "meta": {  # 元数据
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
        return
    else:
        # 区间预测算法：一次性预测多个时间点
        normalized_predict = normalize_date_column(predict_data)
        feature_frame = normalized_predict.drop(columns=['ts_code', 'Date']).copy()
        feature_frame = feature_frame.fillna(feature_frame.median(numeric_only=True))
        
        # 测试/预测
        test_loss, predict_list, _ = test(feature_frame, dataloader_mode=2, norm_symbol=symbol_code)
        
        # 处理预测结果
        predictions = []
        for items in predict_list:
            items = items.to("cpu", non_blocking=True)
            for idxs in items:
                row = []
                for index, item in enumerate(idxs):
                    if show_list[index] == 1:  # 只处理需要显示的特征
                        # 反标准化：将标准化值转换回原始值
                        row.append(float(item * std_list[index] + mean_list[index]))
                if row:
                    predictions.append(row)

        # 构建预测DataFrame
        selected_features = [name_list[idx] for idx, flag in enumerate(show_list) if flag == 1]
        rename_map = {"open": "Open", "high": "High", "low": "Low", "close": "Close"}  # 列名映射
        pred_columns = [rename_map.get(name, name.title()) for name in selected_features]  # 生成列名
        pred_df = pd.DataFrame(predictions, columns=pred_columns)
        
        # 准备实际数据
        actual_df = normalize_date_column(predict_data)
        actual_df['Date'] = pd.to_datetime(actual_df['Date'])
        actual_df = actual_df.sort_values('Date')  # 按日期排序
        window = resolve_plot_window(len(actual_df))  # 计算窗口大小
        if window > 0:
            actual_df = actual_df.tail(window)  # 取最后N个
        
        # 对齐预测数据
        if not pred_df.empty:
            pred_df = pred_df.tail(len(actual_df))
        pred_df['Date'] = actual_df['Date'].iloc[:len(pred_df)].values  # 复制日期

        # 应用偏置校正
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

        # 为每个特征绘制对比图
        for col in PLOT_FEATURE_COLUMNS:
            if col not in actual_df.columns:
                actual_df[col] = np.nan  # 如果列不存在，添加NaN列
            history_series = actual_df.set_index('Date')[col].astype(float).dropna()
            prediction_series = pd.Series(dtype=float)
            if col in pred_df.columns:
                prediction_series = pred_df.set_index('Date')[col].astype(float).dropna()
            
            plot_feature_comparison(
                symbol_code,
                model_mode,
                col,
                history_series,
                prediction_series,
                Path(png_path) / "predict",
                prefix="predict",
            )
        
        # 收集评估指标（校正后）
        metrics_out = {}
        distribution_out = {}
        for col in PLOT_FEATURE_COLUMNS:
            if col not in actual_df.columns:
                actual_df[col] = np.nan
            history_series = actual_df.set_index('Date')[col].astype(float).dropna()
            prediction_series = pd.Series(dtype=float)
            if col in pred_df.columns:
                prediction_series = pred_df.set_index('Date')[col].astype(float).dropna()
            
            evaluate_feature_metrics(col, history_series, prediction_series, metrics_out, distribution_out)

        # 保存偏置校正和评估指标（保存"未校正"预测的偏差）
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
        return


def loss_curve(loss_list):
    """绘制损失曲线图
    
    Args:
        loss_list: 损失值列表
    """
    global model_mode
    try:
        if not loss_list:
            print("[WARN] loss_curve: loss_list is empty, skip plotting")
            return
        
        # 创建保存目录
        save_dir = Path(png_path) / "train_loss"
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(12, 6))
        steps = np.arange(1, len(loss_list) + 1)
        ax.plot(steps, np.array(loss_list), label="Training Loss", linewidth=1.2)
        ax.set_ylabel("MSELoss")
        ax.set_xlabel("iteration")
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)  # 添加网格
        ax.legend()  # 添加图例
        
        # 保存图形
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        img_path = save_dir / f"{cnname}_{model_mode}_{timestamp}_train_loss.png"
        fig.savefig(img_path, dpi=600)  # 高DPI保存
        plt.close(fig)
        print(f"[LOG] Training loss figure saved: {img_path}")
    except Exception as e:
        print("Error: loss_curve", e)


def ensure_checkpoint_ready() -> None:
    """同步保存最新权重和最佳权重，确保后续加载"""
    predict_days = int(getattr(args, "predict_days", 0))
    save_model(model, optimizer, save_path, False, predict_days)  # 保存最新模型
    save_model(model, optimizer, save_path, True, predict_days)   # 保存最佳模型


def contrast_lines(test_codes):
    """对比真实值和预测值，绘制对比图
    
    Args:
        test_codes: 测试股票代码列表
        
    Returns:
        真实值和预测值的元组 (y_true, y_pred)，或None
    """
    if getattr(args, "full_train", False):
        print("[LOG] full_train enabled, skip contrast_lines.")
        return
    
    global model_mode
    data = NoneDataFrame
    
    # 加载数据
    if PKL is False:
        load_data(test_codes, data_queue=data_queue)
        try:
            data = data_queue.get(timeout=30)
        except queue.Empty:
            print("Error: data_queue is empty")
            return
    else:
        with open(train_pkl_path, 'rb') as f:
            data_queue = ensure_queue_compatibility(dill.load(f))
        while data_queue.empty() == False:
            try:
                item = data_queue.get(timeout=30)
            except queue.Empty:
                break
            if str(item['ts_code'].iloc[0]).zfill(6) in test_codes:
                data = copy.deepcopy(item)
                break
        if data is NoneDataFrame:
            print("Error: data is None")
            return
        data_queue = queue.Queue()  # 重置队列

    data = normalize_date_column(data)  # 标准化日期列
    
    # 保存ts_code用于符号映射
    ts_code_value = None
    if 'ts_code' in data.columns and not data.empty:
        ts_code_value = str(data['ts_code'].iloc[0])
    
    # 如果启用符号嵌入，添加_symbol_index列
    from stock_prediction.common import feature_engineer
    if feature_engineer.settings.use_symbol_embedding and ts_code_value:
        # 使用feature_engineer的符号映射
        if not hasattr(feature_engineer, 'symbol_to_id') or not feature_engineer.symbol_to_id:
            # 如果没有映射，尝试构建一个简单的
            symbol_id = hash(ts_code_value) % 4096  # 简单哈希到0-4095
        else:
            symbol_id = feature_engineer.symbol_to_id.get(ts_code_value, 0)
        data['_symbol_index'] = symbol_id
        print(f"[LOG] Added _symbol_index={symbol_id} for ts_code={ts_code_value}")
    
    # 准备特征数据
    feature_data = data.drop(columns=['ts_code', 'Date'], errors='ignore').copy()
    feature_data = feature_data.fillna(feature_data.median(numeric_only=True))
    print("test_code=", test_codes)
    
    if feature_data.empty:
        print("Error: data is empty or ts_code is None")
        return -1

    if PKL is False and ('ts_code' in data.columns and data["ts_code"].iloc[0] == "None"):
        print("Error: data is empty or ts_code is None")
        return -1

    # 计算训练大小
    train_size = int(TRAIN_WEIGHT * (feature_data.shape[0]))
    if train_size < SEQ_LEN or train_size + SEQ_LEN > feature_data.shape[0]:
        print("Error: train_size is too small or too large")
        return -1

    # 分割训练和测试数据
    Train_data = copy.deepcopy(feature_data)
    Test_data = copy.deepcopy(feature_data)
    if Train_data.empty or Test_data.empty or Train_data is None or Test_data is None:
        print("Error: Train_data or Test_data is None")
        return -1

    # 测试模型
    accuracy_list, predict_list = [], []
    real_list = []
    prediction_list = []
    test_loss, predict_list, dataloader = test(Test_data, dataloader_mode=3, norm_symbol=ts_code_value)
    
    if test_loss == -1 and predict_list == -1:
        print("Error: No model excist")
        # 如果没有模型，尝试绘制损失曲线
        try:
            import os
            import matplotlib
            import platform
            
            # 配置字体以避免跨操作系统缺失字形警告
            sys_plat = platform.system()
            # 仅使用英文/西文字体以避免中文字形警告
            matplotlib.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans', 'sans-serif']
            matplotlib.rcParams['axes.unicode_minus'] = False
            
            save_dir = os.path.join(png_path, "train_loss")
            os.makedirs(save_dir, exist_ok=True)
            plt.figure()
            x=np.linspace(1,len(loss_list),len(loss_list))
            x=20*x
            plt.plot(x,np.array(loss_list),label="train_loss")
            plt.ylabel("MSELoss")
            plt.xlabel("iteration")
            now = datetime.now()
            date_string = now.strftime("%Y%m%d%H%M%S")
            img_path = os.path.join(save_dir, f"{cnname}_{model_mode}_{date_string}_train_loss.png")
            plt.savefig(img_path, dpi=600)
            plt.close()
            print(f"[LOG] Training loss figure saved: {img_path}")
        except Exception as e:
            print("Error: loss_curve", e)
    else:
        # 处理真实值
        for i, batch in enumerate(dataloader):
            # 解析批次格式：可能是 (data, label) 或 (data, label, symbol_idx)
            if isinstance(batch, (list, tuple)):
                if len(batch) == 3:
                    _, label, _ = batch
                else:
                    _, label = batch[0], batch[1]
            else:
                continue  # 跳过无效batch
            
            # 选择用于反标准化的统计量：测试集统计优先，缺失时退回训练统计
            use_mean = test_mean_list if 'test_mean_list' in globals() and len(test_mean_list) > 0 else mean_list
            use_std = test_std_list if 'test_std_list' in globals() and len(test_std_list) > 0 else std_list
            
            for idx in range(label.shape[0]):
                _tmp = []
                for index in range(len(show_list)):
                    value = label[idx]
                    # 支持标量和高维张量
                    if hasattr(value, 'dim'):
                        if value.dim() == 0:
                            v = value.item()
                        elif value.dim() == 1:
                            v = value[index].item() if index < value.shape[0] else value[-1].item()
                        else:
                            v = value[0][index].item() if index < value.shape[-1] else value[0][-1].item()
                    else:
                        v = value
                    
                    if show_list[index] == 1:
                        # 在测试模式下优先使用test_mean/std进行反标准化
                        if index < len(use_std) and index < len(use_mean):
                            _tmp.append(v * use_std[index] + use_mean[index])
                        else:
                            print(f"[WARN] Index {index} out of range for denorm stats (mean/std), using raw value")
                            _tmp.append(v)
                if _tmp:  # 只添加非空结果
                    real_list.append(np.array(_tmp))

        # 处理预测值
        for items in predict_list:
            items = items.to("cpu", non_blocking=True)
            for idxs in items:
                _tmp = []
                # 处理不同维度的idxs张量
                if hasattr(idxs, 'dim'):
                    if idxs.dim() == 0:
                        values = [idxs.item()]
                    elif idxs.dim() == 1:
                        values = idxs.tolist()
                    elif idxs.dim() == 2:
                        values = idxs[0].tolist()
                    else:
                        values = idxs.flatten().tolist()
                else:
                    values = [idxs]
                    
                for index, item in enumerate(values):
                    if index < len(show_list) and show_list[index] == 1:
                        # 与上面真实值一致，预测值也用测试统计做反标准化
                        if index < len(use_std) and index < len(use_mean):
                            _tmp.append(item * use_std[index] + use_mean[index])
                        else:
                            print(f"[WARN] Index {index} out of range for denorm stats (mean/std), using raw value")
                            _tmp.append(item)
                if _tmp:  # 只添加非空结果
                    prediction_list.append(np.array(_tmp))
    
    # 准备绘图数据
    selected_features = [name_list[idx] for idx, flag in enumerate(show_list) if flag == 1]
    rename_map = {"open": "Open", "high": "High", "low": "Low", "close": "Close"}
    real_array = np.array(real_list)
    pred_array = np.array(prediction_list)
    
    # 对齐长度
    min_len = min(len(real_array), len(pred_array))
    if min_len == 0:
        print("Error: No valid prediction results for plotting.")
        return
    
    # 截取窗口大小
    plot_window = resolve_plot_window(min_len)
    real_array = real_array[:min_len][-plot_window:]
    pred_array = pred_array[:min_len][-plot_window:]
    
    # 创建DataFrame
    column_names = [rename_map.get(name, name.title()) for name in selected_features]
    real_df = pd.DataFrame(real_array, columns=column_names)
    pred_df = pd.DataFrame(pred_array, columns=column_names)
    
    # 添加日期列
    if data is not None and "Date" in data.columns:
        date_series = pd.to_datetime(data['Date']).iloc[:min_len][-plot_window:]
    else:
        print("Error: contrast_lines cannot find date column.")
        return -1
    
    real_df['Date'] = date_series.values
    pred_df['Date'] = date_series.values
    real_df.sort_values('Date', inplace=True)
    pred_df.sort_values('Date', inplace=True)
    
    # 应用偏置校正
    symbol_code = str(test_codes[0]).split('.')[0].zfill(6)
    bias_corrections = load_bias_corrections(symbol_code, model_mode)
    if bias_corrections and not pred_df.empty:
        if apply_bias_corrections_to_dataframe(pred_df, bias_corrections):
            print(f"[LOG] Applied bias corrections for {symbol_code}: {bias_corrections}")
    
    # 为每个特征绘制对比图
    for col in PLOT_FEATURE_COLUMNS:
        if col not in real_df.columns:
            continue
        history_series = real_df.set_index('Date')[col].astype(float).dropna()
        prediction_series = pd.Series(dtype=float)
        if col in pred_df.columns:
            prediction_series = pred_df.set_index('Date')[col].astype(float).dropna()
        
        plot_feature_comparison(
            symbol_code,
            model_mode,
            col,
            history_series,
            prediction_series,
            Path(png_path) / "test",
            prefix="test",
        )
    
    # 收集评估指标
    metrics_out = {}
    distribution_out = {}
    for col in PLOT_FEATURE_COLUMNS:
        if col in real_df.columns and col in pred_df.columns:
            history_series = real_df.set_index('Date')[col].astype(float).dropna()
            prediction_series = pred_df.set_index('Date')[col].astype(float).dropna()
            evaluate_feature_metrics(col, history_series, prediction_series, metrics_out, distribution_out)
    
    # 保存偏置校正和评估指标
    if distribution_out:
        save_bias_corrections(symbol_code, model_mode, distribution_out, smoothing=0.5)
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
    
    # 返回真实值和预测值供metrics计算使用
    y_true = None
    y_pred = None
    if 'Close' in real_df.columns and 'Close' in pred_df.columns:
        y_true = real_df.set_index('Date')['Close'].astype(float).dropna().values
        y_pred = pred_df.set_index('Date')['Close'].astype(float).dropna().values
    
    return (y_true, y_pred) if y_true is not None else None


def _compute_all_stock_biases():
    """训练完成后，为所有股票生成偏置修正文件。
    通过子进程调用 predict.py，避免 parser 参数冲突。
    """
    print("\n[BIAS] 开始为所有股票生成偏置修正...")
    try:
        import subprocess as _sp
        
        stock_dir = Path(daily_path)
        if not stock_dir.exists():
            print("[BIAS] stock_daily 目录不存在，跳过")
            return
        
        stock_codes = sorted([p.stem for p in stock_dir.glob("*.csv")])
        if not stock_codes:
            print("[BIAS] 无股票数据，跳过")
            return
        
        pd_val = abs(int(args.predict_days)) or 5
        cpu_flag = [] if torch.cuda.is_available() else ["--cpu", "1"]
        
        for i, code in enumerate(stock_codes):
            try:
                print(f"[BIAS] [{i+1}/{len(stock_codes)}] 计算 {code} 偏置...")
                # __file__ = src/stock_prediction/train.py, parents[2] = 项目根目录
                predict_script = Path(__file__).resolve().parents[2] / "scripts" / "predict.py"
                cmd = [
                    sys.executable, str(predict_script),
                    "--model", model_mode.lower(),
                    "--test_code", code,
                    "--predict_days", str(pd_val),
                    "--test_gpu", "0",
                ] + cpu_flag
                result = _sp.run(cmd, capture_output=True, text=True, timeout=120)
                if result.returncode != 0:
                    print(f"[BIAS] {code} 失败: {result.stderr[-200:]}")
            except Exception as e:
                print(f"[BIAS] {code} 偏置计算失败: {e}")
        
        print(f"[BIAS] 偏置修正生成完成，共 {len(stock_codes)} 只股票\n")
    except Exception as e:
        print(f"[BIAS] 偏置生成异常: {e}")


def main():
    """主入口点：训练、测试和预测"""
    global args
    global last_loss, test_model, model, total_test_length, lr_scheduler, drop_last
    global criterion, optimizer, model_mode, save_path, device, last_save_time
    global lo_list, PKL, cnname
    
    # 解析命令行参数（仅在作为脚本执行时）
    args = parser.parse_args()
    args.full_train = bool(int(getattr(args, "full_train", 0)))
    
    # 参数验证（已注释）
    # b_size * (p_days * n_head) * (d_model // n_head) = b_size * seq_len * d_model
    # if int(args.predict_days) > 0:
    #     assert BATCH_SIZE * (int(args.predict_days) * NHEAD) * (D_MODEL // NHEAD) == BATCH_SIZE * SEQ_LEN * D_MODEL and D_MODEL % NHEAD == 0, "Error: assert error"

    # if args.predict_days <= 0:
    #     drop_last = False
    # else:
    #     drop_last = True
    
    drop_last = False  # 固定设置
    last_loss = 1e10  # 初始化上次损失值
    
    # 读取保存的损失值
    if os.path.exists('loss.txt'):
        with open('loss.txt', 'r') as file:
            last_loss = float(file.read())
    print("last_loss=", last_loss)

    # 解析参数
    mode = args.mode
    model_mode = args.model.upper()
    cnname = args.test_code or "generic"  # 图表文件名用股票代码标识
    
    # 如果是训练模式，清空符号标准化映射
    if mode == "train":
        symbol_norm_map.clear()
    
    # 确定是否使用PKL文件
    PKL = False if args.pkl <= 0 else True
    
    # 设备设置
    if args.cpu == 1:
        device = torch.device("cpu")
    
    # 固定值（调试用，强制设置为特定值）
    # fix value,must be train
    '''mode = "train" 
    model_mode = "PTFT_VSSM"
    PKL = True
    args.epoch = config.epoch
    '''
    # fix over
    # 根据选择的模型类型初始化模型、测试模型、保存路径和损失函数
    if model_mode == "LSTM":
        model = LSTM(input_dim=INPUT_DIMENSION)
        model._init_args = dict(input_dim=INPUT_DIMENSION)  # 保存初始化参数
        test_model = LSTM(input_dim=INPUT_DIMENSION)
        test_model._init_args = dict(input_dim=INPUT_DIMENSION)
        save_path = str(config.get_model_path("LSTM", symbol))
        criterion = nn.MSELoss()
    elif model_mode == "ATTENTION_LSTM":
        model = AttentionLSTM(input_dim=INPUT_DIMENSION, hidden_dim=128, num_layers=2, output_dim=OUTPUT_DIMENSION)
        model._init_args = dict(input_dim=INPUT_DIMENSION, hidden_dim=128, num_layers=2, output_dim=OUTPUT_DIMENSION)
        test_model = AttentionLSTM(input_dim=INPUT_DIMENSION, hidden_dim=128, num_layers=2, output_dim=OUTPUT_DIMENSION)
        test_model._init_args = dict(input_dim=INPUT_DIMENSION, hidden_dim=128, num_layers=2, output_dim=OUTPUT_DIMENSION)
        save_path = "output/attention_lstm"
        criterion = nn.MSELoss()
    elif model_mode == "BILSTM":
        model = BiLSTM(input_dim=INPUT_DIMENSION, hidden_dim=128, num_layers=2, output_dim=OUTPUT_DIMENSION)
        model._init_args = dict(input_dim=INPUT_DIMENSION, hidden_dim=128, num_layers=2, output_dim=OUTPUT_DIMENSION)
        test_model = BiLSTM(input_dim=INPUT_DIMENSION, hidden_dim=128, num_layers=2, output_dim=OUTPUT_DIMENSION)
        test_model._init_args = dict(input_dim=INPUT_DIMENSION, hidden_dim=128, num_layers=2, output_dim=OUTPUT_DIMENSION)
        save_path = "output/bilstm"
        criterion = nn.MSELoss()
    elif model_mode == "TCN":
        model = TCN(input_dim=INPUT_DIMENSION, output_dim=OUTPUT_DIMENSION, num_channels=[64, 64, 64], kernel_size=3)
        model._init_args = dict(input_dim=INPUT_DIMENSION, output_dim=OUTPUT_DIMENSION, num_channels=[64, 64, 64], kernel_size=3)
        test_model = TCN(input_dim=INPUT_DIMENSION, output_dim=OUTPUT_DIMENSION, num_channels=[64, 64, 64], kernel_size=3)
        test_model._init_args = dict(input_dim=INPUT_DIMENSION, output_dim=OUTPUT_DIMENSION, num_channels=[64, 64, 64], kernel_size=3)
        save_path = "output/tcn"
        criterion = nn.MSELoss()
    elif model_mode == "MULTIBRANCH":
        price_dim = INPUT_DIMENSION // 2
        tech_dim = INPUT_DIMENSION - price_dim
        model = MultiBranchNet(price_dim=price_dim, tech_dim=tech_dim, hidden_dim=64, output_dim=OUTPUT_DIMENSION)
        model._init_args = dict(price_dim=price_dim, tech_dim=tech_dim, hidden_dim=64, output_dim=OUTPUT_DIMENSION)
        test_model = MultiBranchNet(price_dim=price_dim, tech_dim=tech_dim, hidden_dim=64, output_dim=OUTPUT_DIMENSION)
        test_model._init_args = dict(price_dim=price_dim, tech_dim=tech_dim, hidden_dim=64, output_dim=OUTPUT_DIMENSION)
        save_path = "output/multibranch"
        criterion = nn.MSELoss()
    elif model_mode == "TRANSFORMER":
        model = TransformerModel(input_dim=INPUT_DIMENSION, d_model=D_MODEL, nhead=NHEAD, num_layers=6, 
                               dim_feedforward=2048, output_dim=OUTPUT_DIMENSION, max_len=SEQ_LEN, mode=0)
        model._init_args = dict(input_dim=INPUT_DIMENSION, d_model=D_MODEL, nhead=NHEAD, num_layers=6,
                               dim_feedforward=2048, output_dim=OUTPUT_DIMENSION, max_len=SEQ_LEN, mode=0)
        test_model = TransformerModel(input_dim=INPUT_DIMENSION, d_model=D_MODEL, nhead=NHEAD, 
                                    num_layers=6, dim_feedforward=2048, output_dim=OUTPUT_DIMENSION, max_len=SEQ_LEN, mode=1)
        test_model._init_args = dict(input_dim=INPUT_DIMENSION, d_model=D_MODEL, nhead=NHEAD, num_layers=6,
                                    dim_feedforward=2048, output_dim=OUTPUT_DIMENSION, max_len=SEQ_LEN, mode=1)
        save_path = transformer_path
        criterion = nn.MSELoss()
    elif model_mode == "HYBRID":
        hybrid_steps = abs(int(args.predict_days)) if int(args.predict_days) > 0 else 1
        
        # 自适应模型配置：根据训练数据大小或用户指定自动调整模型容量
        # 优点：小数据集使用轻量模型避免过拟合，大数据集使用完整模型提高表达能力
        def get_adaptive_hybrid_config(size_hint: str = "auto", data_size: int = 0) -> dict:
            """
            根据数据大小或用户指定自适应调整Hybrid模型配置
            
            Args:
                size_hint: 模型大小提示 ("auto", "tiny", "small", "medium", "large", "full")
                data_size: 训练样本数（仅当size_hint="auto"时使用）
            
            Returns:
                dict: 包含hidden_dim和branch_config的配置字典
            
            配置策略:
                - tiny: hidden_dim=32, 仅legacy分支（适合 < 500 样本）
                - small: hidden_dim=64, 仅legacy分支（适合 500-1000 样本）
                - medium: hidden_dim=128, legacy + ptft分支（适合 1000-5000 样本）
                - large: hidden_dim=160, legacy + ptft + vssm分支（适合 5000-10000 样本）
                - full: hidden_dim=160, 所有分支（适合 >= 10000 样本）
                - auto: 根据data_size自动选择以上配置
            """
            configs = {
                "tiny": {
                    "hidden_dim": 32,
                    "branch_config": {
                        "legacy": True,
                        "ptft": False,
                        "vssm": False,
                        "diffusion": False,
                        "graph": False,
                    },
                    "description": "Minimal config (for < 500 samples)"
                },
                "small": {
                    "hidden_dim": 64,
                    "branch_config": {
                        "legacy": True,
                        "ptft": False,
                        "vssm": False,
                        "diffusion": False,
                        "graph": False,
                    },
                    "description": "Lightweight config (for 500-1000 samples)"
                },
                "medium": {
                    "hidden_dim": 128,
                    "branch_config": {
                        "legacy": True,
                        "ptft": True,
                        "vssm": False,
                        "diffusion": False,
                        "graph": False,
                    },
                    "description": "Standard config (for 1000-5000 samples)"
                },
                "large": {
                    "hidden_dim": 160,
                    "branch_config": {
                        "legacy": True,
                        "ptft": True,
                        "vssm": True,
                        "diffusion": False,
                        "graph": False,
                    },
                    "description": "Enhanced config (for 5000-10000 samples)"
                },
                "full": {
                    "hidden_dim": 160,
                    "branch_config": {
                        "legacy": True,
                        "ptft": True,
                        "vssm": True,
                        "diffusion": True,
                        "graph": True,
                    },
                    "description": "Full config (for >= 10000 samples)"
                }
            }
            
            # 手动配置选择
            if size_hint != "auto" and size_hint in configs:
                config = configs[size_hint]
                print(f"[Model Config] Using manual configuration: {size_hint}")
                print(f"               Description: {config['description']}")
                print(f"               hidden_dim={config['hidden_dim']}")
                enabled_branches = [k for k, v in config['branch_config'].items() if v]
                print(f"               Enabled branches: {', '.join(enabled_branches)}")
                return config
            
            # 自动模式：根据数据大小选择
            if data_size < 500:
                selected = "tiny"
            elif data_size < 1000:
                selected = "small"
            elif data_size < 5000:
                selected = "medium"
            elif data_size < 10000:
                selected = "large"
            else:
                selected = "full"
            
            config = configs[selected]
            print(f"[Model Config] Adaptive configuration (based on samples={data_size})")
            print(f"               Selected level: {selected}")
            print(f"               Description: {config['description']}")
            print(f"               hidden_dim={config['hidden_dim']}")
            enabled_branches = [k for k, v in config['branch_config'].items() if v]
            print(f"               Enabled branches: {', '.join(enabled_branches)}")
            return config
        
        # 获取配置
        size_hint = getattr(args, "hybrid_size", "auto")
        # 估算数据大小（如果在模型初始化前未加载数据，使用保守估计）
        estimated_data_size = int(os.getenv("TRAIN_DATA_SIZE", "1000"))  # 默认假设小规模
        hybrid_config = get_adaptive_hybrid_config(size_hint, estimated_data_size)
        
        # 初始化混合模型
        model = TemporalHybridNet(
            input_dim=INPUT_DIMENSION,
            output_dim=OUTPUT_DIMENSION,
            hidden_dim=hybrid_config["hidden_dim"],
            predict_steps=hybrid_steps,
            branch_config=hybrid_config["branch_config"],
            use_symbol_embedding=SYMBOL_EMBED_ENABLED,
            symbol_embedding_dim=SYMBOL_EMBED_DIM,
            max_symbols=SYMBOL_VOCAB_SIZE,
        )
        model._init_args = dict(
            input_dim=INPUT_DIMENSION,
            output_dim=OUTPUT_DIMENSION,
            hidden_dim=hybrid_config["hidden_dim"],
            predict_steps=hybrid_steps,
            branch_config=hybrid_config["branch_config"],
            use_symbol_embedding=SYMBOL_EMBED_ENABLED,
            symbol_embedding_dim=SYMBOL_EMBED_DIM,
            max_symbols=SYMBOL_VOCAB_SIZE,
        )
        test_model = TemporalHybridNet(
            input_dim=INPUT_DIMENSION,
            output_dim=OUTPUT_DIMENSION,
            hidden_dim=hybrid_config["hidden_dim"],
            predict_steps=hybrid_steps,
            branch_config=hybrid_config["branch_config"],
            use_symbol_embedding=SYMBOL_EMBED_ENABLED,
            symbol_embedding_dim=SYMBOL_EMBED_DIM,
            max_symbols=SYMBOL_VOCAB_SIZE,
        )
        test_model._init_args = dict(
            input_dim=INPUT_DIMENSION,
            output_dim=OUTPUT_DIMENSION,
            hidden_dim=hybrid_config["hidden_dim"],
            predict_steps=hybrid_steps,
            branch_config=hybrid_config["branch_config"],
            use_symbol_embedding=SYMBOL_EMBED_ENABLED,
            symbol_embedding_dim=SYMBOL_EMBED_DIM,
            max_symbols=SYMBOL_VOCAB_SIZE,
        )
        save_path = str(config.get_model_path("HYBRID", symbol))
        # 初始化混合损失函数
        criterion = HybridLoss(
            model,
            mse_weight=float(getattr(args, "hybrid_mse_weight", 1.0)),
            quantile_weight=float(getattr(args, "hybrid_quantile_weight", 0.1)),
            direction_weight=float(getattr(args, "hybrid_direction_weight", 0.05)),
            regime_weight=float(getattr(args, "hybrid_regime_weight", 0.05)),
            volatility_weight=float(getattr(args, "hybrid_volatility_weight", 0.12)),
            extreme_weight=float(getattr(args, "hybrid_extreme_weight", 0.02)),
            mean_weight=float(getattr(args, "hybrid_mean_weight", 0.05)),
            return_weight=float(getattr(args, "hybrid_return_weight", 0.08)),
        )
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
        model._init_args = dict(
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
        test_model._init_args = dict(
            input_dim=INPUT_DIMENSION,
            output_dim=OUTPUT_DIMENSION,
            predict_steps=ensemble_steps,
            use_symbol_embedding=SYMBOL_EMBED_ENABLED,
            symbol_embedding_dim=SYMBOL_EMBED_DIM,
            max_symbols=SYMBOL_VOCAB_SIZE,
        )
        save_path = str(config.get_model_path("PTFT_VSSM", symbol))
        criterion = PTFTVSSMLoss(model, mse_weight=1.0, kl_weight=1e-3)  # MSE + KL散度损失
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
        model._init_args = dict(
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
        test_model._init_args = dict(
            input_dim=INPUT_DIMENSION,
            output_dim=OUTPUT_DIMENSION,
            predict_steps=diffusion_steps,
            use_symbol_embedding=SYMBOL_EMBED_ENABLED,
            symbol_embedding_dim=SYMBOL_EMBED_DIM,
            max_symbols=SYMBOL_VOCAB_SIZE,
        )
        save_path = str(config.get_model_path("DIFFUSION", symbol))
        criterion = nn.MSELoss()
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
        model._init_args = dict(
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
        test_model._init_args = dict(
            input_dim=INPUT_DIMENSION,
            output_dim=OUTPUT_DIMENSION,
            predict_steps=graph_steps,
            use_symbol_embedding=SYMBOL_EMBED_ENABLED,
            symbol_embedding_dim=SYMBOL_EMBED_DIM,
            max_symbols=SYMBOL_VOCAB_SIZE,
        )
        save_path = str(config.get_model_path("GRAPH", symbol))
        criterion = nn.MSELoss()
    elif model_mode == "CNNLSTM":
        assert abs(abs(int(args.predict_days))) > 0, "Error: predict_days must be greater than 0"
        model = CNNLSTM(input_dim=INPUT_DIMENSION, num_classes=OUTPUT_DIMENSION, predict_days=abs(int(args.predict_days)))
        model._init_args = dict(input_dim=INPUT_DIMENSION, num_classes=OUTPUT_DIMENSION, predict_days=abs(int(args.predict_days)))
        test_model = CNNLSTM(input_dim=INPUT_DIMENSION, num_classes=OUTPUT_DIMENSION, predict_days=abs(int(args.predict_days)))
        test_model._init_args = dict(input_dim=INPUT_DIMENSION, num_classes=OUTPUT_DIMENSION, predict_days=abs(int(args.predict_days)))
        save_path = str(config.get_model_path("CNNLSTM", symbol))
        criterion = nn.MSELoss()
    else:
        print(f"No such model: {model_mode}")
        exit(0)  # 未知模型，退出程序

    # 将模型移动到设备（GPU/CPU）
    model = model.to(device, non_blocking=True)
    if args.test_gpu == 0:
        test_model = test_model.to('cpu', non_blocking=True)  # 测试使用CPU
    else:
        test_model = test_model.to(device, non_blocking=True)  # 测试使用GPU
    
    # 多GPU支持
    if torch.cuda.device_count() >= 1:
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)  # 数据并行
            if args.test_gpu == 1:
                test_model = nn.DataParallel(test_model)
    else:
        print("Let's use CPU!")  # 没有GPU，使用CPU

    print(model)  # 打印模型结构
    
    # 优化器设置
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    lr_scheduler = CustomSchedule(d_model=D_MODEL, warmup_steps=WARMUP_STEPS, optimizer=optimizer)
    
    # 加载预训练模型和优化器（如果存在）
    if int(args.predict_days) > 0:
        model_file = save_path + "_out" + str(OUTPUT_DIMENSION) + "_time" + str(SEQ_LEN) + "_pre" + str(args.predict_days) + "_Model.pkl"
        optimizer_file = save_path + "_out" + str(OUTPUT_DIMENSION) + "_time" + str(SEQ_LEN) + "_pre" + str(args.predict_days) + "_Optimizer.pkl"
        if os.path.exists(model_file) and os.path.exists(optimizer_file):
            print("Load model and optimizer from file")
            model.load_state_dict(torch.load(model_file))
            optimizer.load_state_dict(torch.load(optimizer_file))
        else:
            print("No model and optimizer file, train from scratch")
    else:
        model_file = save_path + "_out" + str(OUTPUT_DIMENSION) + "_time" + str(SEQ_LEN) + "_Model.pkl"
        optimizer_file = save_path + "_out" + str(OUTPUT_DIMENSION) + "_time" + str(SEQ_LEN) + "_Optimizer.pkl"
        if os.path.exists(model_file) and os.path.exists(optimizer_file):
            print("Load model and optimizer from file")
            model.load_state_dict(torch.load(model_file))
            optimizer.load_state_dict(torch.load(optimizer_file))
        else:
            print("No model and optimizer file, train from scratch")

    # 准备股票代码列表
    train_codes = []
    test_codes = []
    print("Clean the data...")
    
    # 根据配置确定股票代码
    if symbol == 'Generic.Data':
        # 通用数据：从CSV文件获取所有股票代码
        csv_files = glob.glob(daily_path+"/*.csv")
        ts_codes =[]
        for csv_file in csv_files:
            ts_codes.append(os.path.basename(csv_file).rsplit(".", 1)[0])  # 从文件名提取股票代码
    else:
        ts_codes = [symbol]  # 使用特定股票代码
    
    # 分割训练和测试代码
    if len(ts_codes) > 1:
        # 如果存在测试代码文件，从文件读取
        if os.path.exists("test_codes.txt"):
            with open("test_codes.txt", 'r') as f:
                test_codes = f.read().splitlines()
            train_codes = list(set(ts_codes) - set(test_codes))  # 剩下的作为训练代码
        else:
            # 随机分割
            train_codes = random.sample(ts_codes, int(TRAIN_WEIGHT*len(ts_codes)))
            test_codes = list(set(ts_codes) - set(train_codes))
            # 保存测试代码供以后使用
            with open("test_codes.txt", 'w') as f:
                for test_code in test_codes:
                    f.write(test_code + "\n")
    else:
        # 只有一个股票代码，同时用于训练和测试
        train_codes = ts_codes
        test_codes = ts_codes
    
    # 如果启用了完整训练，使用所有代码进行训练
    if getattr(args, "full_train", False):
        train_codes = ts_codes
        test_codes = []
    
    # 随机打乱顺序
    random.shuffle(ts_codes)
    random.shuffle(train_codes)
    random.shuffle(test_codes)

    # 根据模式执行不同操作
    if mode == 'train':
        lo_list.clear()  # 清空损失列表
        data_len = 0
        total_length = 0  # 总训练数据长度
        total_test_length = 0  # 总测试数据长度
        
        # 加载数据
        if PKL is False:
            print("Load data from csv using thread ...")
            data_thread = threading.Thread(target=load_data, args=(ts_codes,))
            data_thread.start()
            codes_len = len(ts_codes)
        else:
            _datas = []
            with open(train_pkl_path, 'rb') as f:
                _data_queue = ensure_queue_compatibility(dill.load(f))
                # 从队列中提取所有数据
                while _data_queue.empty() == False:
                    try:
                        _datas.append(_data_queue.get(timeout=30))
                    except queue.Empty:
                        break
                
                random.shuffle(_datas)  # 随机打乱数据顺序
                init_bar = tqdm(total=len(_datas), ncols=TQDM_NCOLS)  # 进度条
                
                for _data in _datas:
                    init_bar.update(1)
                    # 处理缺失值
                    _data = _data.fillna(_data.median(numeric_only=True))
                    if _data.empty:
                        continue
                    
                    _ts_code = str(_data['ts_code'].iloc[0]).zfill(6)
                    if args.api == "akshare":
                        _ts_code = _ts_code.zfill(6)
                    
                    # 根据股票代码分配到训练或测试队列
                    if _ts_code in train_codes:
                        data_queue.put(_data)
                        total_length += _data.shape[0] - SEQ_LEN  # 减去序列长度
                    if _ts_code in test_codes:
                        test_queue.put(_data)
                        total_test_length += _data.shape[0] - SEQ_LEN
                    
                    # 验证代码分配
                    if not getattr(args, "full_train", False) and _ts_code not in train_codes and _ts_code not in test_codes:
                        print("Error: %s not in train or test"%_ts_code)
                        continue
                    if not getattr(args, "full_train", False) and _ts_code in train_codes and _ts_code in test_codes:
                        print("Error: %s in train and test"%_ts_code)
                        continue
                
                init_bar.close()
            codes_len = data_queue.qsize()  # 队列大小
        
        print("data_queue size: %d" % (data_queue.qsize()))
        print("total codes: %d, total length: %d"%(codes_len, total_length))
        print("total test codes: %d, total test length: %d"%(test_queue.qsize(), total_test_length))
        
        # 显示基于实际数据量的模型配置建议（仅对HYBRID模型）
        if model_mode == "HYBRID" and total_length > 0:
            if total_length < 500:
                suggested = "tiny"
            elif total_length < 1000:
                suggested = "small"
            elif total_length < 5000:
                suggested = "medium"
            elif total_length < 10000:
                suggested = "large"
            else:
                suggested = "full"
            
            current_size = getattr(args, "hybrid_size", "auto")
            print(f"\n[Data Analysis] Training samples: {total_length}")
            print(f"[Model Config] Current configuration level: {current_size}")
            if current_size == "auto":
                print(f"               Auto-selected: {suggested}")
            print(f"[Suggestion] To manually adjust, use: --hybrid_size {suggested}")
            if total_length < 1000:
                print(f"[Note] Small dataset detected. Consider increasing training epochs or using data augmentation\n")
        
        # 训练循环
        pbar = tqdm(total=args.epoch, leave=False, ncols=TQDM_NCOLS)  # 总epoch进度条
        last_epoch = 0
        
        for epoch in range(0, args.epoch):
            # 计算平均损失
            if len(lo_list) == 0:
                m_loss = 0
            else:
                m_loss = np.mean(lo_list)
            pbar.set_description("%d, %e"%(epoch+1, m_loss))
            
            # 根据pkl_queue设置选择不同的数据处理方式
            if args.pkl_queue == 0:
                if epoch == 0:
                    tqdm.write("pkl_queue is disabled")
                
                code_bar = tqdm(total=codes_len, ncols=TQDM_NCOLS)  # 股票代码进度条
                
                for index in range(codes_len):
                    try:
                        # 非PKL队列模式：逐个处理每个股票数据
                        if PKL is False:
                            # 从队列获取数据
                            while data_queue.empty() == False:
                                try:
                                    data_list += [data_queue.get(timeout=30)]
                                except queue.Empty:
                                    break
                                data_len = max(data_len, data_queue.qsize())
                            
                            # 等待数据
                            Err_nums = 5
                            while index >= len(data_list):
                                if data_queue.empty() == False:
                                    try:
                                        data_list += [data_queue.get(timeout=30)]
                                    except queue.Empty:
                                        break
                                time.sleep(5)
                                Err_nums -= 1
                                if Err_nums == 0:
                                    tqdm.write("Error: data_list is empty")
                                    exit(0)
                        elif index >= len(data_list):
                            tqdm.write("Error: data_list is empty")
                            code_bar.close()
                            break
                        
                        # 处理单个股票数据
                        data = data_list[index].copy(deep=True)
                        data = data.fillna(data.median(numeric_only=True))  # 填充缺失值
                        
                        if data.empty or data["ts_code"].iloc[0] == "None":
                            tqdm.write("data is empty or data has invalid col")
                            code_bar.update(1)
                            continue
                        
                        ts_code = str(data['ts_code'].iloc[0]).zfill(6)
                        
                        # 如果指定了开始代码，只处理该代码
                        if args.begin_code != "":
                            if ts_code != args.begin_code:
                                code_bar.update(1)
                                continue
                            else:
                                args.begin_code = ""
                        
                        # 删除不必要的列
                        data.drop(['ts_code', 'Date'], axis=1, inplace=True)
                        
                        # 分割训练数据
                        if getattr(args, "full_train", False):
                            Train_data = data  # 完整训练
                        else:
                            train_size = int(TRAIN_WEIGHT*(data.shape[0]))
                            if train_size < SEQ_LEN or train_size + SEQ_LEN > data.shape[0]:
                                code_bar.update(1)
                                continue
                            Train_data = data[:train_size+SEQ_LEN]  # 训练数据
                        
                        if Train_data.shape[0] < SEQ_LEN:
                            code_bar.update(1)
                            continue
                        
                        if Train_data.empty or Train_data is None:
                            tqdm.write(ts_code + ":Train_data is None")
                            code_bar.update(1)
                            continue
                        
                        # 创建训练数据集
                        stock_train = Stock_Data(mode=0, dataFrame=Train_data, label_num=OUTPUT_DIMENSION, norm_symbol=ts_code)
                        
                        # 更新进度条描述
                        if len(loss_list) == 0:
                            m_loss = 0
                        else:
                            m_loss = np.mean(loss_list)
                        code_bar.set_description("%s, %d, %e" % (ts_code, data_len, m_loss))
                        
                    except Exception as e:
                        print(ts_code, "main function ", e)
                        code_bar.update(1)
                        continue
            else:
                # PKL队列模式：使用队列数据集
                if epoch == 0:
                    tqdm.write("pkl_queue is enabled")
                
                ts_code = "data_queue"
                index = len(ts_codes) - 1
                
                # 深度复制数据队列（避免修改原始队列）
                _stock_data_queue = deep_copy_queue(data_queue)
                
                # 创建队列数据集
                stock_train = stock_queue_dataset(mode=0, data_queue=_stock_data_queue, label_num=OUTPUT_DIMENSION, 
                                                  buffer_size=BUFFER_SIZE, total_length=total_length,
                                                  predict_days=int(args.predict_days), trend=int(args.trend))
            
            # 重置损失列表
            loss_list = []
            
            # 创建训练数据加载器
            train_pin_memory = torch.cuda.is_available() and device.type == "cuda" and getattr(args, "cpu", 0) == 0
            train_dataloader = DataLoader(dataset=stock_train, batch_size=BATCH_SIZE, shuffle=False, drop_last=drop_last, 
                                          num_workers=NUM_WORKERS, pin_memory=train_pin_memory, collate_fn=custom_collate)
            
            # 使用训练器进行训练
            train_with_trainer(train_dataloader, epoch_count=1)
            
            # 保存模型（定期保存或处理完所有代码后保存）
            if args.pkl_queue == 0:
                code_bar.update(1)
            if (time.time() - last_save_time >= SAVE_INTERVAL or index == len(ts_codes) - 1) and safe_save == True:
                thread_save_model(model, optimizer, save_path, False, int(args.predict_days))
                last_save_time = time.time()
            
            if args.pkl_queue == 0:
                code_bar.close()  # 关闭股票代码进度条
            
            pbar.update(1)  # 更新总epoch进度条
            last_epoch = epoch
        
        pbar.close()  # 关闭总进度条
        print("Training finished!")
        
        # 自动为所有股票生成偏置修正文件
        _compute_all_stock_biases()
        
        # 确保检查点已保存
        ensure_checkpoint_ready()
        
        # 绘制训练损失曲线
        if hasattr(train_with_trainer, "last_history") and train_with_trainer.last_history is not None:
            train_loss_list = train_with_trainer.last_history.get("batch_loss", [])
            if train_loss_list:
                print("Start create image for loss (final)")
                loss_curve(train_loss_list)
        elif len(lo_list) > 0:
            print("Start create image for loss (final)")
            loss_curve(lo_list)
        
        # 如果没有启用完整训练且存在测试代码，进行预测对比
        if getattr(args, "full_train", False) or len(test_codes) == 0:
            print("[LOG] full_train enabled or no test codes available, skipping prediction comparison.")
        else:
            print("Start create image for pred-real")
            test_index = random.randint(0, len(test_codes) - 1)
            test_code = [test_codes[test_index]]
            
            # 收集并保存评估指标
            try:
                pred_result = contrast_lines(test_code)
                if isinstance(pred_result, tuple) and len(pred_result) == 2:
                    y_true, y_pred = pred_result
                    regression = {"close": metrics_report(y_true, y_pred)}
                    distribution = {"close": distribution_report(y_true, y_pred)}
                    
                    output_dir = Path("output")
                    output_dir.mkdir(exist_ok=True)
                    ts = datetime.now().strftime("%Y%m%d%H%M%S")
                    metrics_path = output_dir / f"metrics_train_{test_code[0]}_{model_mode}_{ts}.json"
                    payload = {
                        "regression": regression,
                        "distribution": distribution,
                        "meta": {
                            "std_ratio_warning": STD_RATIO_WARNING,
                            "bias_warning": BIAS_WARNING,
                            "generated_at": ts,
                            "symbol": test_code[0],
                            "mode": f"train-{model_mode}",
                        },
                    }
                    with open(metrics_path, "w", encoding="utf-8") as f:
                        json.dump(payload, f, ensure_ascii=False, indent=2)
                    print(f"[LOG] Train metrics saved: {metrics_path}")
            except Exception as e:
                print(f"[WARN] Train metrics collection failed: {e}")
        
        print("train epoch: %d" % (last_epoch+1))
    
    elif mode == "test":
        # 测试模式
        if getattr(args, "full_train", False) and not test_codes and args.test_code == "":
            print("[LOG] No test data available for comparison.")
            return
        
        # 确定测试代码
        if args.test_code != "" or args.test_code == "all":
            test_code = [args.test_code]
        else:
            test_index = random.randint(0, len(test_codes) - 1)
            test_code = [test_codes[test_index]]
        
        # 执行对比线测试
        contrast_lines(test_code)
    
    elif mode == "predict":
        # 预测模式
        if args.test_code == "":
            print("Error: test_code is empty")
            exit(0)
        elif args.test_code in ts_codes or PKL == True:
            test_code = [args.test_code]
            predict(test_code)  # 执行预测
        else:
            print("Error: test_code is not in ts_codes")
            exit(0)


def create_predictor(model_type="lstm", device_type="cpu"):
    """创建预测器实例（供测试和外部调用者使用）"""
    
    class Predictor:
        def __init__(self, model_type, device_type):
            self.model_type = model_type.upper()
            self.device = torch.device(device_type)
            
    return Predictor(model_type, device_type)


# 主程序入口
if __name__ == "__main__":
    main()  # 执行主函数