"""BiGRU-TCN-Attention 混合时序网络（多尺度扩张因果卷积 + 双向 GRU + 自注意力）。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .revin import RevIN


class _CausalDilatedBlock(nn.Module):
    """带左填充的严格因果扩张 1D 卷积块（确保绝不跨越未来时刻）。"""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.2) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.norm = nn.GroupNorm(4, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        out = F.pad(x, (self.pad, 0))
        out = F.gelu(self.norm(self.conv(out)))
        return x + self.drop(out)


class BiGRUAttentionForecaster(nn.Module):
    """融合 RevIN、多尺度因果 TCN、双向 GRU 与多头自注意力的多任务预测网络。"""

    def __init__(
        self,
        num_features: int,
        seq_len: int = 48,
        horizon: int = 3,
        hidden_size: int = 112,
        num_layers: int = 2,
        nhead: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.seq_len = seq_len
        self.horizon = horizon

        self.revin = RevIN(num_features=num_features, affine=True)
        self.input_proj = nn.Sequential(
            nn.Linear(num_features, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
        )
        # TCN 局部形态分支（扩张率 1/2/4）
        self.tcn = nn.Sequential(
            _CausalDilatedBlock(hidden_size, kernel_size=3, dilation=1, dropout=dropout * 0.6),
            _CausalDilatedBlock(hidden_size, kernel_size=3, dilation=2, dropout=dropout * 0.6),
            _CausalDilatedBlock(hidden_size, kernel_size=3, dilation=4, dropout=dropout * 0.6),
        )
        # BiGRU 序列分支
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        bi_dim = hidden_size * 2
        self.attn_norm = nn.LayerNorm(bi_dim)
        self.mha = nn.MultiheadAttention(embed_dim=bi_dim, num_heads=nhead, dropout=dropout, batch_first=True)
        self.attn_pool = nn.Sequential(
            nn.Linear(bi_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        self.last_proj = nn.Sequential(
            nn.Linear(num_features, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.GELU(),
        )

        head_in = bi_dim * 2 + hidden_size + hidden_size // 2
        self.trunk = nn.Sequential(
            nn.Linear(head_in, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_ret = nn.Linear(hidden_size, horizon)
        self.head_lo = nn.Linear(hidden_size, horizon)
        self.head_hi = nn.Linear(hidden_size, horizon)
        self.head_dir = nn.Linear(hidden_size, horizon)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x_norm = self.revin(x)
        seq = self.input_proj(x_norm)

        # TCN 分支取最后一步特征
        tcn_last = self.tcn(seq.transpose(1, 2))[:, :, -1]

        # BiGRU + 自注意力分支
        gru_out, _ = self.gru(seq)
        normed = self.attn_norm(gru_out)
        attn_out, _ = self.mha(normed, normed, normed, need_weights=False)
        h_seq = gru_out + attn_out

        w = torch.softmax(self.attn_pool(h_seq), dim=1)
        pooled = (h_seq * w).sum(dim=1)
        last_state = h_seq[:, -1, :]
        last_raw = self.last_proj(x[:, -1, :])

        h = self.trunk(torch.cat([pooled, last_state, tcn_last, last_raw], dim=-1))
        pred_return = self.head_ret(h)
        q10 = pred_return - F.softplus(self.head_lo(h))
        q90 = pred_return + F.softplus(self.head_hi(h))
        dir_logit = self.head_dir(h)
        return {"pred_return": pred_return, "q10": q10, "q90": q90, "dir_logit": dir_logit}
