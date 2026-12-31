"""Window-specific feature fusion."""

import torch.nn as nn


class MultiModalFusion(nn.Module):
    """多模态特征融合模块 - 简化版本"""
    def __init__(self, input_dim, output_dim):
        super(MultiModalFusion, self).__init__()

        # 简单的特征融合
        self.fusion = nn.Sequential(
            nn.Linear(input_dim, output_dim * 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(output_dim * 2, output_dim),
            nn.LayerNorm(output_dim)
        )

    def forward(self, x):
        return self.fusion(x)
