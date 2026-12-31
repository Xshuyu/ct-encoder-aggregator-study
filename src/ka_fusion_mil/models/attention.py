"""Attention aggregation layers used by KA-FusionMIL."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HDMILayer(nn.Module):
    """分层蒸馏多示例学习层 (基于CVPR 2025 HDMIL) - 修复版本"""
    def __init__(self, feature_dim, num_heads=8, dropout=0.1):
        super(HDMILayer, self).__init__()
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads

        # 确保head_dim是整数且能被feature_dim整除
        assert self.head_dim * num_heads == feature_dim, "feature_dim must be divisible by num_heads"

        self.query = nn.Linear(feature_dim, feature_dim)
        self.key = nn.Linear(feature_dim, feature_dim)
        self.value = nn.Linear(feature_dim, feature_dim)

        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

        # 动态多示例网络组件
        self.dynamic_projection = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 2, feature_dim)
        )

        self.layer_norm1 = nn.LayerNorm(feature_dim)
        self.layer_norm2 = nn.LayerNorm(feature_dim)

    def forward(self, x, mask=None):
        batch_size, num_slices, _ = x.shape

        # 多头注意力机制
        q = self.query(x).view(batch_size, num_slices, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(batch_size, num_slices, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(batch_size, num_slices, self.num_heads, self.head_dim).transpose(1, 2)

        # 计算注意力分数
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attention_dropout(attn_weights)

        # 应用注意力
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, num_slices, self.feature_dim)

        # 残差连接和层归一化
        x = self.layer_norm1(x + attn_output)

        # 动态多示例投影
        dynamic_output = self.dynamic_projection(x)
        x = self.layer_norm2(x + dynamic_output)

        return x, attn_weights

class ImprovedHDMILayer(nn.Module):
    """改进的HDMIL层 - 解决注意力过度集中"""
    def __init__(self, feature_dim, num_heads=8, dropout=0.1,
                 temperature=1.0, attention_smoothing=0.1):
        super(ImprovedHDMILayer, self).__init__()
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        self.attention_smoothing = attention_smoothing

        # 温度参数: 初始化为较高值,避免过度尖锐
        self.temperature = nn.Parameter(torch.tensor(temperature))

        assert self.head_dim * num_heads == feature_dim

        self.query = nn.Linear(feature_dim, feature_dim)
        self.key = nn.Linear(feature_dim, feature_dim)
        self.value = nn.Linear(feature_dim, feature_dim)

        # Xavier初始化,增加gain以避免梯度消失
        nn.init.xavier_uniform_(self.query.weight, gain=1.5)
        nn.init.xavier_uniform_(self.key.weight, gain=1.5)
        nn.init.xavier_uniform_(self.value.weight, gain=1.5)

        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

        # 动态投影网络
        self.dynamic_projection = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 2),
            nn.LayerNorm(feature_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.LayerNorm(feature_dim)
        )

        self.layer_norm1 = nn.LayerNorm(feature_dim)
        self.layer_norm2 = nn.LayerNorm(feature_dim)

        # 改进的门控机制: 添加偏置防止完全抑制
        self.gate = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.Sigmoid()
        )
        # 添加可学习的偏置,确保门控值不会太小
        self.gate_bias = nn.Parameter(torch.ones(1) * 0.5)

    def apply_attention_smoothing(self, attn_weights):
        """应用标签平滑技术到注意力权重"""
        if self.attention_smoothing > 0 and self.training:
            num_slices = attn_weights.size(-1)
            uniform_dist = torch.ones_like(attn_weights) / num_slices
            attn_weights = (1 - self.attention_smoothing) * attn_weights + \
                          self.attention_smoothing * uniform_dist
        return attn_weights

    def forward(self, x, mask=None, return_attention=False):
        batch_size, num_slices, _ = x.shape

        # 多头注意力
        q = self.query(x).view(batch_size, num_slices, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(batch_size, num_slices, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(batch_size, num_slices, self.num_heads, self.head_dim).transpose(1, 2)

        # 计算注意力分数
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        # 温度缩放: 限制在合理范围,避免过度尖锐
        temp = torch.clamp(self.temperature, min=0.5, max=5.0)
        attn_scores = attn_scores / temp

        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)

        # Softmax归一化
        attn_weights = F.softmax(attn_scores, dim=-1)

        # 应用注意力平滑
        attn_weights = self.apply_attention_smoothing(attn_weights)

        # 移除训练时的稀疏化操作,保持完整的注意力分布
        # 原因: 稀疏化会导致注意力过度集中到少数切片

        attn_weights = self.attention_dropout(attn_weights)

        # 应用注意力到value
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, num_slices, self.feature_dim
        )

        # 改进的门控机制: 添加偏置,避免过度抑制
        gate_values = self.gate(x) + self.gate_bias
        gate_values = torch.clamp(gate_values, min=0.1, max=1.0)

        x = self.layer_norm1(x + gate_values * attn_output)

        # 动态投影
        dynamic_output = self.dynamic_projection(x)
        x = self.layer_norm2(x + dynamic_output)

        if return_attention:
            return x, attn_weights
        return x, attn_weights


class SparseHDMILLayer(nn.Module):
    """Temperature-controlled top-k attention used by the optimized model."""

    def __init__(
        self,
        feature_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        temperature: float = 1.0,
        use_sparse_attention: bool = True,
        retention_ratio: float = 0.3,
    ) -> None:
        super().__init__()
        if feature_dim % num_heads:
            raise ValueError("feature_dim must be divisible by num_heads")
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        self.temperature = nn.Parameter(torch.tensor(float(temperature)))
        self.use_sparse_attention = use_sparse_attention
        self.retention_ratio = retention_ratio
        self.query = nn.Linear(feature_dim, feature_dim)
        self.key = nn.Linear(feature_dim, feature_dim)
        self.value = nn.Linear(feature_dim, feature_dim)
        self.attention_dropout = nn.Dropout(dropout)
        self.dynamic_projection = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 2),
            nn.LayerNorm(feature_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 2, feature_dim),
        )
        self.gate = nn.Sequential(nn.Linear(feature_dim, feature_dim), nn.Sigmoid())
        self.layer_norm1 = nn.LayerNorm(feature_dim)
        self.layer_norm2 = nn.LayerNorm(feature_dim)
        for projection in (self.query, self.key, self.value):
            nn.init.xavier_uniform_(projection.weight)

    def forward(self, x, mask=None, return_attention=False):
        batch_size, num_slices, _ = x.shape
        shape = (batch_size, num_slices, self.num_heads, self.head_dim)
        q = self.query(x).view(shape).transpose(1, 2)
        k = self.key(x).view(shape).transpose(1, 2)
        v = self.value(x).view(shape).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.head_dim**0.5
        scores = scores / torch.clamp(self.temperature, min=0.5, max=5.0)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        if self.use_sparse_attention:
            keep = max(1, int(num_slices * self.retention_ratio))
            _, indices = torch.topk(scores, keep, dim=-1)
            sparse_mask = torch.zeros_like(scores, dtype=torch.bool)
            sparse_mask.scatter_(-1, indices, True)
            scores = scores.masked_fill(~sparse_mask, float("-inf"))
        weights = self.attention_dropout(F.softmax(scores, dim=-1))
        output = torch.matmul(weights, v).transpose(1, 2).contiguous()
        output = output.view(batch_size, num_slices, self.feature_dim)
        x = self.layer_norm1(x + self.gate(x) * output)
        x = self.layer_norm2(x + self.dynamic_projection(x))
        return (x, weights) if return_attention else (x, weights)


OptimizedHDMILayer = SparseHDMILLayer
OptimizedHDMILLayer = SparseHDMILLayer
