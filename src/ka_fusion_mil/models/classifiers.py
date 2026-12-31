"""Patient-level classification heads."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SingletonSafeBatchNorm1d(nn.BatchNorm1d):
    """Use frozen running statistics for a training singleton only."""

    def forward(self, input):
        if self.training and input.ndim == 2 and input.shape[0] == 1:
            return F.batch_norm(
                input,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=False,
                momentum=0.0,
                eps=self.eps,
            )
        return super().forward(input)


class KolmogorovArnoldClassifier(nn.Module):
    """Kolmogorov-Arnold分类器 (基于CVPR 2025 HDMIL论文)"""
    def __init__(self, input_dim, hidden_dims=[512, 256, 128], num_classes=2,
                 spline_order=3, grid_size=5, dropout=0.2):
        super(KolmogorovArnoldClassifier, self).__init__()

        self.input_dim = input_dim
        self.num_classes = num_classes

        # 特征提取层
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(SingletonSafeBatchNorm1d(hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        self.feature_extractor = nn.Sequential(*layers)

        # Kolmogorov-Arnold网络组件
        self.spline_basis = nn.Parameter(
            torch.randn(prev_dim, grid_size + spline_order), requires_grad=True
        )
        self.spline_coeffs = nn.Parameter(
            torch.randn(prev_dim, grid_size + spline_order, num_classes), requires_grad=True
        )

        # 初始化参数
        nn.init.xavier_uniform_(self.spline_basis)
        nn.init.xavier_uniform_(self.spline_coeffs)

    def forward(self, x):
        # 提取特征
        # Keep this small patient-level head in FP32 under the outer AMP
        # context; its hidden-by-basis reduction can overflow FP16.
        x = x.float()
        with torch.autocast(device_type=x.device.type, enabled=False):
            features = self.feature_extractor(x)
        batch_size = features.size(0)

        # 计算样条基函数
        x_normalized = features.unsqueeze(-1)
        basis = F.softmax(self.spline_basis, dim=-1)

        # 计算样条输出
        spline_output = torch.zeros(batch_size, self.num_classes, device=x.device)
        for i in range(self.num_classes):
            coeffs = self.spline_coeffs[:, :, i]
            output = (x_normalized * basis.unsqueeze(0) * coeffs.unsqueeze(0)).sum(dim=1).sum(dim=1)
            spline_output[:, i] = output

        return spline_output
