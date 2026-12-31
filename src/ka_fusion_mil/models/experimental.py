"""Experimental optimized aggregation network retained for reproducibility."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import OptimizedHDMILLayer
from .classifiers import KolmogorovArnoldClassifier
from .fusion import MultiModalFusion


class OptimizedEnhancedSliceAggregationModel(nn.Module):
    """
    优化的切片聚合模型

    主要改进：
    1. 使用优化的HDMIL层
    2. 添加注意力监督机制
    3. 改进的多模态融合
    4. 自适应池化策略
    """
    def __init__(self, base_model, num_slices=17, feature_dim=2048,
                 aggregation_type='hdmil', model_type='resnet101',
                 temperature=2.0, use_sparse_attention=True):
        super(OptimizedEnhancedSliceAggregationModel, self).__init__()
        self.base_model = base_model
        self.num_slices = num_slices
        self.feature_dim = feature_dim
        self.aggregation_type = aggregation_type
        self.model_type = model_type

        # 多模态特征提取（增强版）
        self.multimodal_extractor = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )

        # 多模态融合
        self.multimodal_fusion = MultiModalFusion(
            input_dim=64, output_dim=64
        )

        # 优化的HDMIL层
        hdmil_feature_dim = feature_dim + 64
        num_heads = 8
        while hdmil_feature_dim % num_heads != 0 and num_heads > 1:
            num_heads -= 1

        self.hdmil_layer = OptimizedHDMILayer(
            feature_dim=hdmil_feature_dim,
            num_heads=num_heads,
            temperature=temperature,
            use_sparse_attention=use_sparse_attention
        )

        # 自适应聚合策略
        self.adaptive_pooling = nn.Sequential(
            nn.Linear(hdmil_feature_dim, hdmil_feature_dim),
            nn.ReLU(),
            nn.Linear(hdmil_feature_dim, 1),
            nn.Sigmoid()
        )

        # Kolmogorov-Arnold分类器
        self.ka_classifier = KolmogorovArnoldClassifier(
            input_dim=hdmil_feature_dim, num_classes=2
        )

        # 传统分类器备用
        self.classifier = nn.Sequential(
            nn.Linear(hdmil_feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )

    def forward(self, x, return_attention=False):
        batch_size = x.size(0)

        # 保存原始输入用于多模态特征提取
        x_flat = x.view(-1, *x.shape[2:])

        # 提取基础特征
        features = self.base_model(x_flat)

        if 'swin' in self.model_type:
            if hasattr(features, 'logits'):
                features = features.logits
            if features.dim() == 3:
                features = torch.mean(features, dim=1)
        else:
            if hasattr(features, 'logits'):
                features = features.logits
            elif isinstance(features, tuple):
                features = features[0]
            if features.dim() == 4:
                features = torch.mean(features, dim=[2, 3])

        if features.dim() > 2:
            features = features.view(features.size(0), -1)

        features = features.view(batch_size, self.num_slices, -1)

        # 提取多模态特征
        multimodal_features = self.multimodal_extractor(x_flat)
        multimodal_features = self.multimodal_fusion(multimodal_features)
        multimodal_features = multimodal_features.view(batch_size, self.num_slices, -1)

        # 拼接基础特征和多模态特征
        combined_features = torch.cat([features, multimodal_features], dim=-1)

        # 应用HDMIL
        if self.aggregation_type == 'hdmil':
            hdmil_output, attn_weights = self.hdmil_layer(
                combined_features, return_attention=True
            )

            # 自适应加权聚合（而非简单平均）
            slice_weights = self.adaptive_pooling(hdmil_output).squeeze(-1)  # [batch, num_slices]
            slice_weights = F.softmax(slice_weights, dim=1).unsqueeze(-1)  # [batch, num_slices, 1]
            aggregated = (hdmil_output * slice_weights).sum(dim=1)  # [batch, feature_dim]

            output = self.ka_classifier(aggregated)
        else:
            # 备用聚合策略
            aggregated = torch.mean(combined_features, dim=1)
            output = self.classifier(aggregated)
            attn_weights = None

        if return_attention:
            return output, attn_weights
        return output
