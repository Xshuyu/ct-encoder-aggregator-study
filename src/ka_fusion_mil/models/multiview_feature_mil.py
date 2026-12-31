"""Feature-level MIL models for explicit CT-window and axial reasoning."""

from __future__ import annotations

import math

import torch
from torch import nn

from ..external_baselines.abmil import GatedAttentionMIL


class GatedTokenPool(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.value = nn.Linear(input_dim, hidden_dim)
        self.gate = nn.Linear(input_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.score(
            torch.tanh(self.value(tokens)) * torch.sigmoid(self.gate(tokens))
        ).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)
        return torch.sum(tokens * weights.unsqueeze(-1), dim=-2), weights


class WindowAxialResidualMIL(nn.Module):
    """AB-MIL anchor plus hierarchical window/axial residual evidence.

    View zero is the ordinary early-fusion ResNet feature used by the matched
    AB-MIL foundation. Views one through three are frozen features extracted by
    the same ResNet from replicated lung, mediastinal, and bone windows.
    """

    def __init__(
        self,
        feature_dim: int = 2048,
        hidden_dim: int = 256,
        attention_dim: int = 128,
        foundation_hidden_dim: int = 512,
        foundation_attention_dim: int = 128,
        dropout: float = 0.15,
        residual_weight: float = 0.2,
    ) -> None:
        super().__init__()
        if not 0.0 < residual_weight < 1.0:
            raise ValueError("residual_weight must be in (0, 1)")
        self.foundation = GatedAttentionMIL(
            input_dim=feature_dim,
            hidden_dim=foundation_hidden_dim,
            attention_dim=foundation_attention_dim,
            dropout=0.25,
        )
        self.window_projection = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.window_embedding = nn.Parameter(torch.zeros(3, hidden_dim))
        nn.init.normal_(self.window_embedding, std=0.02)
        window_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cross_window_encoder = nn.TransformerEncoder(window_layer, num_layers=1)
        self.window_pool = GatedTokenPool(hidden_dim, attention_dim)
        self.position_projection = nn.Linear(4, hidden_dim, bias=False)
        axial_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.axial_encoder = nn.TransformerEncoder(axial_layer, num_layers=1)
        self.axial_pool = GatedTokenPool(hidden_dim, attention_dim)
        self.branch_classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
        residual_logit = math.log(residual_weight / (1.0 - residual_weight))
        self.residual_logit = nn.Parameter(torch.tensor(residual_logit))

    def load_foundation_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.foundation.load_state_dict(state_dict, strict=True)

    def forward(self, features: torch.Tensor, return_details: bool = False):
        if features.ndim != 4 or features.shape[2] != 4:
            raise ValueError(
                "Expected [batch, slices, 4 views, features], "
                f"received {tuple(features.shape)}"
            )
        base_logits, base_attention = self.foundation(features[:, :, 0])
        windows = self.window_projection(features[:, :, 1:])
        windows = windows + self.window_embedding.view(1, 1, 3, -1)
        batch, slices, views, hidden = windows.shape
        contextual_windows = self.cross_window_encoder(
            windows.reshape(batch * slices, views, hidden)
        ).reshape(batch, slices, views, hidden)
        slice_tokens, window_attention = self.window_pool(contextual_windows)

        position = torch.linspace(
            -1.0, 1.0, slices, device=features.device, dtype=features.dtype,
        )
        position_features = torch.stack(
            (position, position.square(), torch.sin(math.pi * position),
             torch.cos(math.pi * position)),
            dim=-1,
        )
        slice_tokens = slice_tokens + self.position_projection(position_features).unsqueeze(0)
        axial_tokens = self.axial_encoder(slice_tokens)
        patient_token, axial_attention = self.axial_pool(axial_tokens)
        branch_logits = self.branch_classifier(patient_token)
        residual_weight = torch.sigmoid(self.residual_logit)
        logits = base_logits + residual_weight * branch_logits
        if return_details:
            return logits, {
                "base_logits": base_logits,
                "branch_logits": branch_logits,
                "base_attention": base_attention,
                "window_attention": window_attention,
                "axial_attention": axial_attention,
                "residual_weight": residual_weight,
            }
        return logits
