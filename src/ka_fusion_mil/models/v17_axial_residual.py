"""Bounded axial-context residual over a frozen encoder-matched AB-MIL."""

from __future__ import annotations

import math

import torch
from torch import nn

from ..external_baselines import GatedAttentionMIL
from .multiview_feature_mil import GatedTokenPool


class ViTAxialResidualMIL(nn.Module):
    def __init__(
        self, input_dim: int = 768, hidden_dim: int = 128,
        dropout: float = 0.20, max_residual: float = 1.0,
    ) -> None:
        super().__init__()
        if max_residual <= 0:
            raise ValueError("max_residual must be positive")
        self.foundation = GatedAttentionMIL(input_dim=input_dim)
        self.projection = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim),
            nn.GELU(), nn.Dropout(dropout),
        )
        self.position_projection = nn.Linear(4, hidden_dim, bias=False)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=4, dim_feedforward=hidden_dim * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.axial_encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.axial_pool = GatedTokenPool(hidden_dim, hidden_dim // 2)
        self.residual_classifier = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.residual_classifier.weight)
        nn.init.zeros_(self.residual_classifier.bias)
        self.register_buffer("max_residual", torch.tensor(float(max_residual)))

    def load_and_freeze_foundation(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.foundation.load_state_dict(state_dict, strict=True)
        self.foundation.requires_grad_(False)
        self.foundation.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.foundation.eval()
        return self

    def forward(self, features: torch.Tensor, return_details: bool = False):
        if features.ndim != 3:
            raise ValueError(f"Expected [batch, slices, features], got {tuple(features.shape)}")
        base_logits, base_attention = self.foundation(features)
        tokens = self.projection(features)
        slices = features.shape[1]
        position = torch.linspace(-1.0, 1.0, slices, device=features.device, dtype=features.dtype)
        position_features = torch.stack((
            position, position.square(), torch.sin(math.pi * position),
            torch.cos(math.pi * position)), dim=-1,
        )
        tokens = tokens + self.position_projection(position_features).unsqueeze(0)
        tokens = self.axial_encoder(tokens)
        patient_token, axial_attention = self.axial_pool(tokens)
        raw_residual = self.residual_classifier(patient_token).squeeze(-1)
        residual = self.max_residual.to(raw_residual.dtype) * torch.tanh(raw_residual)
        base_margin = base_logits[:, 1] - base_logits[:, 0]
        margin = base_margin + residual
        logits = torch.stack((-0.5 * margin, 0.5 * margin), dim=1)
        if return_details:
            return logits, {"base_logits": base_logits, "base_attention": base_attention,
                            "axial_attention": axial_attention, "residual_margin": residual}
        return logits

