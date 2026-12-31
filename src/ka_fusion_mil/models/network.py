"""End-to-end patient-level KA-FusionMIL network."""

import torch
import torch.nn as nn

from .attention import HDMILayer
from .classifiers import KolmogorovArnoldClassifier
from .fusion import MultiModalFusion
from .windows import (
    CrossWindowInteractionResidual,
    PatientWindowCalibration,
    WindowSpecificResidualAdapter,
)
from .pooling import (
    AxialClassEvidenceBranch,
    AxialClassFeatureFusion,
    AxialPyramidResidual,
    GatedAttentionPooling,
)
from .triwin_context_mil import sinusoidal_axial_encoding


class EnhancedSliceAggregationModel(nn.Module):
    """改进的切片聚合模型，集成HDMIL和多模态融合 - 简化版本"""
    def __init__(self, base_model, num_slices=7, feature_dim=2048,
                 aggregation_type='hdmil', model_type='resnet50',
                 use_auxiliary=True, classifier_type=None,
                 pooling_type='mean', use_window_calibration=False,
                 use_window_residual_adapter=False,
                 use_cross_window_interaction=False, num_classes=2):
        super(EnhancedSliceAggregationModel, self).__init__()
        if not isinstance(num_classes, int) or num_classes < 2:
            raise ValueError("num_classes must be an integer greater than one")
        self.base_model = base_model
        self.num_slices = num_slices
        self.feature_dim = feature_dim
        self.aggregation_type = aggregation_type
        self.model_type = model_type
        self.use_auxiliary = use_auxiliary
        self.classifier_type = classifier_type or (
            'basis' if aggregation_type == 'hdmil' else 'mlp')
        self.pooling_type = pooling_type
        self.use_window_calibration = use_window_calibration
        self.use_window_residual_adapter = use_window_residual_adapter
        self.use_cross_window_interaction = use_cross_window_interaction
        self.num_classes = num_classes
        self.use_position = False
        if (
            use_window_residual_adapter or use_cross_window_interaction
        ) and not use_auxiliary:
            raise ValueError("window residual adapters require the auxiliary branch")

        # 多模态特征提取
        self.multimodal_extractor = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )

        # 多模态融合
        self.multimodal_fusion = MultiModalFusion(
            input_dim=64, output_dim=64
        )

        # HDMIL层 - 确保feature_dim能被num_heads整除
        hdmil_feature_dim = feature_dim + (64 if use_auxiliary else 0)
        # 调整num_heads以确保整除
        num_heads = 8
        while hdmil_feature_dim % num_heads != 0 and num_heads > 1:
            num_heads -= 1

        self.hdmil_layer = HDMILayer(
            feature_dim=hdmil_feature_dim,
            num_heads=num_heads
        )
        self.window_calibration = None
        self.window_residual_adapter = None
        self.cross_window_interaction = None
        self.axial_evidence = None
        self.axial_evidence_scale = None
        self.axial_feature = None
        self.axial_feature_scale = None
        self.axial_pyramid = None
        if aggregation_type in ('abmil', 'axial_pyramid'):
            if pooling_type != 'gated':
                raise ValueError("AB-MIL-derived aggregation requires gated pooling")
            self.slice_pooling = GatedAttentionPooling(
                hdmil_feature_dim, zero_init=False,
            )
        elif pooling_type in ('gated', 'axial_class', 'axial_feature'):
            self.slice_pooling = GatedAttentionPooling(hdmil_feature_dim)
        elif pooling_type == 'mean':
            self.slice_pooling = None
        else:
            raise ValueError(f"Unsupported pooling type: {pooling_type}")

        # Kolmogorov-Arnold分类器
        self.ka_classifier = KolmogorovArnoldClassifier(
            input_dim=hdmil_feature_dim, num_classes=num_classes
        )

        # 传统分类器备用
        self.classifier = nn.Sequential(
            nn.Linear(hdmil_feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
        self.linear_classifier = nn.Linear(hdmil_feature_dim, num_classes)
        # Initialize optional branches after every shared module and isolate CPU RNG use.
        # The training routine replaces HDMIL after model construction, so an
        # optional branch must not perturb that shared layer or sampler order.
        with torch.random.fork_rng(devices=[]):
            if use_window_residual_adapter:
                self.window_residual_adapter = WindowSpecificResidualAdapter()
            if use_cross_window_interaction:
                self.cross_window_interaction = CrossWindowInteractionResidual()
            if use_window_calibration:
                self.window_calibration = PatientWindowCalibration(feature_dim)
            if pooling_type == 'axial_class':
                self.axial_evidence = AxialClassEvidenceBranch(
                    hdmil_feature_dim, num_classes=num_classes,
                )
                self.axial_evidence_scale = nn.Parameter(torch.zeros(()))
            elif pooling_type == 'axial_feature':
                self.axial_feature = AxialClassFeatureFusion(
                    hdmil_feature_dim, num_classes=num_classes,
                )
                self.axial_feature_scale = nn.Parameter(torch.zeros(()))
            if aggregation_type == 'axial_pyramid':
                self.axial_pyramid = AxialPyramidResidual(hdmil_feature_dim)
        inactive_modules = []
        if not self.use_auxiliary:
            inactive_modules.extend([self.multimodal_extractor, self.multimodal_fusion])
        if self.aggregation_type != 'hdmil':
            inactive_modules.append(self.hdmil_layer)
        if self.classifier_type == 'basis':
            inactive_modules.extend([self.classifier, self.linear_classifier])
        elif self.classifier_type == 'mlp':
            inactive_modules.extend([self.ka_classifier, self.linear_classifier])
        elif self.classifier_type == 'linear':
            inactive_modules.extend([self.ka_classifier, self.classifier])
        else:
            raise ValueError(f"Unsupported classifier type: {self.classifier_type}")
        for module in inactive_modules:
            for parameter in module.parameters():
                parameter.requires_grad = False

    def forward(self, x, return_attention=False):
        combined_features = self._encode_slices(x)
        output, attn_weights = self._aggregate_and_classify(combined_features)

        if return_attention:
            return output, attn_weights
        return output

    def _encode_slices(self, x):
        """Encode every CT slice once and return the fused slice sequence."""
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
        if self.window_calibration is not None:
            features = self.window_calibration(x, features)

        if self.use_auxiliary:
            multimodal_features = self.multimodal_extractor(x_flat)
            if self.window_residual_adapter is not None:
                residual = self.window_residual_adapter(x)
                multimodal_features = multimodal_features + residual.flatten(0, 1)
            if self.cross_window_interaction is not None:
                interaction = self.cross_window_interaction(x)
                multimodal_features = multimodal_features + interaction.flatten(0, 1)
            multimodal_features = self.multimodal_fusion(multimodal_features)
            multimodal_features = multimodal_features.view(batch_size, self.num_slices, -1)
            combined_features = torch.cat([features, multimodal_features], dim=-1)
        else:
            combined_features = features

        return combined_features

    def _classify(self, aggregated):
        if self.classifier_type == 'basis':
            return self.ka_classifier(aggregated)
        if self.classifier_type == 'mlp':
            return self.classifier(aggregated)
        if self.classifier_type == 'linear':
            return self.linear_classifier(aggregated)
        raise ValueError(f"Unsupported classifier type: {self.classifier_type}")

    def _aggregate_and_classify(self, combined_features):
        attn_weights = None
        if self.aggregation_type == 'hdmil':
            if self.use_position:
                position = sinusoidal_axial_encoding(
                    combined_features.shape[1],
                    combined_features.shape[2],
                    device=combined_features.device,
                    dtype=combined_features.dtype,
                )
                combined_features = combined_features + position.unsqueeze(0)
            hdmil_output, attn_weights = self.hdmil_layer(combined_features)
            if self.slice_pooling is None:
                aggregated = torch.mean(hdmil_output, dim=1)
            else:
                aggregated, _ = self.slice_pooling(hdmil_output)
        elif self.aggregation_type in ('abmil', 'axial_pyramid'):
            aggregated, attn_weights = self.slice_pooling(combined_features)
            if self.axial_pyramid is not None:
                axial_delta, _ = self.axial_pyramid(combined_features, aggregated)
                aggregated = aggregated + axial_delta
        else:
            aggregated = torch.mean(combined_features, dim=1)

        if self.axial_feature is not None:
            feature_delta, _ = self.axial_feature(hdmil_output)
            aggregated = aggregated + torch.tanh(self.axial_feature_scale) * feature_delta

        evidence_logits = None
        if self.axial_evidence is not None:
            evidence_logits, _ = self.axial_evidence(hdmil_output)

        output = self._classify(aggregated)

        if evidence_logits is not None:
            output = output + torch.tanh(self.axial_evidence_scale) * evidence_logits

        return output, attn_weights

    def forward_axial_subbag(self, x, keep_mask, return_embeddings=False):
        """Return full-bag and contiguous-subbag outputs from one encoding.

        This training-only path shares the backbone and HDMIL computation. The
        second prediction masks an axial region only at patient pooling, so
        inference remains the unchanged single-view v1 network.
        """
        if self.aggregation_type != 'hdmil' or self.slice_pooling is None:
            raise RuntimeError("axial subbag consistency requires gated HDMIL pooling")
        if self.axial_feature is not None or self.axial_evidence is not None:
            raise RuntimeError("axial subbag consistency is defined for the v1 path")

        combined_features = self._encode_slices(x)
        hdmil_output, attn_weights = self.hdmil_layer(combined_features)
        full_bag, _ = self.slice_pooling(hdmil_output)
        subbag, _ = self.slice_pooling(hdmil_output, mask=keep_mask)
        joint_logits = self._classify(torch.cat((full_bag, subbag), dim=0))
        full_logits, subbag_logits = joint_logits.chunk(2, dim=0)
        if return_embeddings:
            return full_logits, subbag_logits, attn_weights, full_bag, subbag
        return full_logits, subbag_logits, attn_weights
