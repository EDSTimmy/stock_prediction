import getdata
import data_preprocess
import train
#import predict
import argparse

getdata.main()
# 命令行参数解析器定义
parser = argparse.ArgumentParser()
# 添加各种命令行参数
parser.add_argument("--code", default="", type=str, help="单个股票代码或代码列表")
parser.add_argument('--mode', default="train", type=str, help="select running mode: train, test, predict")
parser.add_argument('--begin_code', default="", type=str, help="begin code")
parser.add_argument('--test_code', default="", type=str, help="test code")
parser.add_argument('--epoch', default=5, type=int, help="training epochs")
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
parser.add_argument('--model', default="hybrid", type=str, help="model name, e.g. lstm / transformer / hybrid / ptft_vssm / diffusion / graph")
parser.add_argument('--cpu', default=0, type=int, help="set 1 to run on CPU only")
parser.add_argument('--pkl', default=1, type=int, help="whether to use preprocessed pkl data (1 means use)")
parser.add_argument('--pkl_queue', default=1, type=int, help="whether to use pkl queue data")
parser.add_argument('--predict_days', default=0, type=int, help=">0 for interval prediction, <=0 for day-by-day prediction")
parser.add_argument('--plot_days', default=30, type=int, help="history days to display in test/predict plots; 0 uses full history")
parser.add_argument('--api', default="akshare", type=str, help="data source: tushare / akshare / yfinance")
parser.add_argument('--trend', default=0, type=int, help="set 1 to predict trend instead of price")
parser.add_argument('--test_gpu', default=1, type=int, help="set 1 to run inference on GPU")
parser.add_argument('--pkl_path', default="./pkl_handle/train.pkl", type=str, help="path to the pkl file") 
#添加按照指令中给定的pkl文件进行训练的功能，不再依赖config.yaml

data_preprocess.main()
train.main()
##predict.main()