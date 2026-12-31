"""Auxiliary loss functions for attention regularization."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def patient_pairwise_ranking_loss(logits, labels, temperature=1.0):
    """Logistic ranking surrogate over all positive-negative patient pairs.

    The positive-class logit margin is invariant to a shared shift of the two
    logits. Batches containing only one class contribute an exact differentiable
    zero, which keeps the objective safe with stochastic patient sampling.
    """
    if temperature <= 0:
        raise ValueError("ranking temperature must be positive")
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError("ranking loss expects two-class logits [batch, 2]")
    labels = labels.reshape(-1)
    if labels.shape[0] != logits.shape[0]:
        raise ValueError("labels must align with the batch dimension")

    positive_score = logits[:, 1] - logits[:, 0]
    positives = positive_score[labels == 1]
    negatives = positive_score[labels == 0]
    if positives.numel() == 0 or negatives.numel() == 0:
        return logits.sum() * 0.0
    pairwise_margin = (positives[:, None] - negatives[None, :]) / temperature
    return F.softplus(-pairwise_margin).mean()


class ImprovedAttentionSupervisionLoss(nn.Module):
    """改进的注意力监督损失 - 更强的正则化"""
    def __init__(self, lambda_entropy=0.1, lambda_diversity=0.05,
                 lambda_concentration=0.1, target_entropy=None):
        super(ImprovedAttentionSupervisionLoss, self).__init__()
        self.lambda_entropy = lambda_entropy
        self.lambda_diversity = lambda_diversity
        self.lambda_concentration = lambda_concentration
        self.target_entropy = target_entropy

    def forward(self, attn_weights):
        batch_size, num_heads, num_slices, _ = attn_weights.shape

        # 1. 熵正则化 - 鼓励更均匀的分布
        attn_dist = attn_weights.mean(dim=1)  # [batch, num_slices, num_slices]
        entropy = -torch.sum(attn_dist * torch.log(attn_dist + 1e-8), dim=-1)

        # 目标熵: 如果未指定,使用log(num_slices)作为目标
        if self.target_entropy is None:
            target_entropy = np.log(num_slices)
        else:
            target_entropy = self.target_entropy

        # 熵损失: 惩罚偏离目标熵的情况
        entropy_loss = torch.mean((entropy - target_entropy) ** 2)

        # 2. 多样性损失 - 确保不同头关注不同区域
        head_attn = attn_weights.mean(dim=2)  # [batch, num_heads, num_slices]
        head_attn_norm = F.normalize(head_attn, p=2, dim=-1)
        similarity = torch.matmul(head_attn_norm, head_attn_norm.transpose(1, 2))
        mask = torch.eye(num_heads, device=attn_weights.device).unsqueeze(0)
        diversity_loss = (similarity * (1 - mask)).sum() / (num_heads * (num_heads - 1) + 1e-8)

        # 3. 集中度损失 - 惩罚单个切片占主导
        slice_importance = attn_weights.mean(dim=(1, 2))  # [batch, num_slices]
        max_importance = slice_importance.max(dim=-1)[0]
        # 惩罚最大重要性过高的情况
        concentration_loss = F.relu(max_importance - 0.5).mean()

        total_loss = (self.lambda_entropy * entropy_loss +
                     self.lambda_diversity * diversity_loss +
                     self.lambda_concentration * concentration_loss)

        return total_loss, {
            'entropy_loss': entropy_loss.item(),
            'diversity_loss': diversity_loss.item(),
            'concentration_loss': concentration_loss.item(),
            'avg_entropy': entropy.mean().item(),
            'max_importance': max_importance.mean().item()
        }
