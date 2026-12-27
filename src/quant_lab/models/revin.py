"""可逆实例归一化（RevIN），消除个股与时段间的分布偏移。"""

from __future__ import annotations

import torch
import torch.nn as nn


class RevIN(nn.Module):
    """沿时间维度对每个样本的每个特征通道独立做零均值单位方差归一化。"""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.gamma = nn.Parameter(torch.ones(1, 1, num_features))
            self.beta = nn.Parameter(torch.zeros(1, 1, num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入/输出形状均为 `(B, L, C)`。"""
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        std = torch.sqrt(var + self.eps)
        out = (x - mean) / std
        if self.affine:
            out = out * self.gamma + self.beta
        return out
