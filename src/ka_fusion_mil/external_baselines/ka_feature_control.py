"""Controlled KA-FusionMIL aggregator for frozen ResNet-50 feature bags.

This module intentionally excludes the image encoder and auxiliary image branch.
It permits an encoder-matched comparison with external MIL aggregators that all
consume the same cached 2048-dimensional slice features.
"""

from __future__ import annotations

import torch
from torch import nn

from ka_fusion_mil.models.attention import ImprovedHDMILayer
from ka_fusion_mil.models.classifiers import KolmogorovArnoldClassifier
from ka_fusion_mil.models.pooling import GatedAttentionPooling


class FrozenFeatureKAFusionMIL(nn.Module):
    """Apply the V1 contextualizer, gated pooler, and basis head to cached features."""

    def __init__(
        self,
        input_dim: int = 2048,
        num_heads: int = 8,
        attention_dropout: float = 0.1,
        pooling_hidden_dim: int = 256,
        pooling_dropout: float = 0.1,
        temperature: float = 1.5,
        attention_smoothing: float = 0.05,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        if input_dim % num_heads:
            raise ValueError("input_dim must be divisible by num_heads")
        self.contextualizer = ImprovedHDMILayer(
            feature_dim=input_dim,
            num_heads=num_heads,
            dropout=attention_dropout,
            temperature=temperature,
            attention_smoothing=attention_smoothing,
        )
        self.pooling = GatedAttentionPooling(
            input_dim=input_dim,
            hidden_dim=pooling_hidden_dim,
            dropout=pooling_dropout,
        )
        self.classifier = KolmogorovArnoldClassifier(
            input_dim=input_dim,
            num_classes=num_classes,
        )

    def contextualize(self, features: torch.Tensor) -> torch.Tensor:
        """Return contextualized instances for controlled pooling checks."""
        if features.ndim == 2:
            features = features.unsqueeze(0)
        if features.ndim != 3:
            raise ValueError(
                "Expected feature bags shaped (batch, instances, features), "
                f"got {tuple(features.shape)}"
            )
        # Cached ResNet features can exceed FP16's safe QK-product range even
        # when every input value is finite.  Keep the unchanged contextualizer
        # equations in FP32 so AMP cannot overflow attention scores.
        with torch.autocast(device_type=features.device.type, enabled=False):
            contextualized, _ = self.contextualizer(features.float())
        return contextualized

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        contextualized = self.contextualize(features)
        pooled, slice_weights = self.pooling(contextualized)
        return self.classifier(pooled), slice_weights
