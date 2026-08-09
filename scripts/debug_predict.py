"""快速诊断 per_symbol 反归一化"""
import sys; sys.path.insert(0, 'src')

sys.argv = ['predict.py', '--model', 'LSTM', '--test_code', '600519',
            '--predict_days', '-5', '--cpu', '1', '--test_gpu', '0']

import stock_prediction.predict as p

p.args = p.parser.parse_args([
    '--model', 'LSTM', '--test_code', '600519',
    '--predict_days', '-5', '--cpu', '1', '--test_gpu', '0',
])
p.parse_pklpath(['--pkl_path', './pkl_handle/train.pkl'])
p._init_models('600519')
p.predict(['600519'])
