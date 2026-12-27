"""PatchTST v2：多尺度 Patch（kernel=4/8）+ RevIN + 最新截面水平双分支时序预测网络。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .revin import RevIN


class PatchTSTForecaster(nn.Module):
    """结合多尺度 Patch Embedding、RevIN 与 Pre-Norm Transformer 的多任务量化预测模型。"""

    def __init__(
        self,
        num_features: int,
        seq_len: int = 48,
        horizon: int = 3,
        patch_len: int = 8,
        stride: int = 4,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.seq_len = seq_len
        self.horizon = horizon
        p_lg = min(patch_len, seq_len)
        p_sm = max(2, min(4, p_lg))
        st = max(1, min(stride, p_sm))
        half_d = d_model // 2

        self.revin = RevIN(num_features=num_features, affine=True)
        # 多尺度卷积 Patch：小尺度抓短期蜡烛组合，大尺度抓波段形态
        self.patch_sm = nn.Conv1d(num_features, half_d, kernel_size=p_sm, stride=st)
        self.patch_lg = nn.Conv1d(num_features, d_model - half_d, kernel_size=p_lg, stride=st, padding=(p_lg - p_sm) // 2)

        num_patches = max(1, (seq_len - p_sm) // st + 1)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 4, d_model) * 0.02)
        self.embed_norm = nn.LayerNorm(d_model)
        self.embed_drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

        self.attn_pool = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )
        # 分支 2：保留未实例归一化的最新一日/bar 截面水平信息
        self.last_proj = nn.Sequential(
            nn.Linear(num_features, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

        head_in = d_model * 2 + d_model // 2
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
        x_norm = self.revin(x)
        xt = x_norm.transpose(1, 2)  # (B, C, L)
        t_sm = self.patch_sm(xt)
        t_lg = self.patch_lg(xt)
        min_t = min(t_sm.size(2), t_lg.size(2))
        tokens = torch.cat([t_sm[:, :, -min_t:], t_lg[:, :, -min_t:]], dim=1).transpose(1, 2)

        if tokens.size(1) <= self.pos_embed.size(1):
            tokens = tokens + self.pos_embed[:, : tokens.size(1), :]
        else:
            pos = F.interpolate(
                self.pos_embed.transpose(1, 2), size=tokens.size(1), mode="linear", align_corners=False
            ).transpose(1, 2)
            tokens = tokens + pos
        tokens = self.embed_drop(self.embed_norm(tokens))
        enc = self.norm(self.encoder(tokens))

        attn_w = torch.softmax(self.attn_pool(enc), dim=1)
        pooled = (enc * attn_w).sum(dim=1)
        last_tok = enc[:, -1, :]
        last_raw = self.last_proj(x[:, -1, :])

        h = self.trunk(torch.cat([pooled, last_tok, last_raw], dim=-1))
        pred_return = self.head_ret(h)
        q10 = pred_return - F.softplus(self.head_lo(h))
        q90 = pred_return + F.softplus(self.head_hi(h))
        dir_logit = self.head_dir(h)
        return {"pred_return": pred_return, "q10": q10, "q90": q90, "dir_logit": dir_logit}
