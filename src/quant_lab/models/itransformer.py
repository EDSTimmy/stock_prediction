"""iTransformer 倒置注意力预测模型：在变量（因子）维度建模高阶跨特征交互。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .revin import RevIN


class ITransformerForecaster(nn.Module):
    """将每个量化因子的整段历史序列映射为一个 Token，通过变量维自注意力捕捉跨因子共振。"""

    def __init__(
        self,
        num_features: int,
        seq_len: int = 48,
        horizon: int = 3,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.seq_len = seq_len
        self.horizon = horizon

        self.revin = RevIN(num_features=num_features, affine=True)
        # 倒置嵌入：(B, C, L) -> (B, C, d_model)
        self.var_embed = nn.Sequential(
            nn.Linear(seq_len, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.var_pos = nn.Parameter(torch.randn(1, num_features, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

        # 变量注意力池化（自适应给有效因子高权重）
        self.var_pool = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )
        # 结合最新截面原始值
        self.last_proj = nn.Sequential(
            nn.Linear(num_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        head_in = d_model * 2
        self.trunk = nn.Sequential(
            nn.Linear(head_in, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_ret = nn.Linear(d_model, horizon)
        self.head_lo = nn.Linear(d_model, horizon)
        self.head_hi = nn.Linear(d_model, horizon)
        self.head_dir = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # 动态对齐时间长度（以防推理/训练长度微调）
        x_norm = self.revin(x)
        xv = x_norm.transpose(1, 2)  # (B, C, L)
        if xv.size(2) != self.seq_len:
            xv = F.interpolate(xv, size=self.seq_len, mode="linear", align_corners=False)

        tokens = self.var_embed(xv) + self.var_pos[:, : xv.size(1), :]
        enc = self.norm(self.encoder(tokens))  # (B, C, d_model)

        w = torch.softmax(self.var_pool(enc), dim=1)
        pooled = (enc * w).sum(dim=1)
        last_raw = self.last_proj(x[:, -1, :])

        h = self.trunk(torch.cat([pooled, last_raw], dim=-1))
        pred_return = self.head_ret(h)
        q10 = pred_return - F.softplus(self.head_lo(h))
        q90 = pred_return + F.softplus(self.head_hi(h))
        dir_logit = self.head_dir(h)
        return {"pred_return": pred_return, "q10": q10, "q90": q90, "dir_logit": dir_logit}
