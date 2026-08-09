import torch
import torch.nn as nn

from stock_prediction.init import OUTPUT_DIMENSION

MAX_PREDICT_STEPS = 10  # 最大支持10步直接预测


class LSTM(nn.Module):
    """多层 LSTM，支持直接多步预测输出"""

    def __init__(self, input_dim: int, output_dim: int = OUTPUT_DIMENSION,
                 max_predict_steps: int = MAX_PREDICT_STEPS):
        super().__init__()
        self.output_dim = output_dim
        self.max_predict_steps = max_predict_steps
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=128,
            num_layers=3,
            batch_first=True,
            dropout=0.5,
        )
        self.linear1 = nn.Linear(128, 64)
        # 输出头：支持单步和多步
        self.linear_single = nn.Linear(64, output_dim)          # 单步: (batch, 4)
        self.linear_multi  = nn.Linear(64, output_dim * max_predict_steps)  # 多步: (batch, 4*N)
        self.activation = nn.LeakyReLU()

    def forward(self, x: torch.Tensor, _tgt: torch.Tensor = None,
                predict_days: int = 0, **kwargs):
        out, _ = self.lstm(x)
        out = out[:, -1, :]                       # (batch, 128)
        out = self.activation(self.linear1(out))   # (batch, 64)

        if predict_days > 1:
            # 直接多步预测：输出 predict_days * output_dim
            raw = self.linear_multi(out)           # (batch, 4*N)
            raw = raw[:, :predict_days * self.output_dim]
            out = raw.view(-1, predict_days, self.output_dim)  # (batch, N, 4)
        elif predict_days == 1:
            out = self.linear_single(out).unsqueeze(1)  # (batch, 1, 4)
        else:
            out = self.linear_single(out)          # (batch, 4)
        return out
