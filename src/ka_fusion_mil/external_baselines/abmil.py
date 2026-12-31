"""Classic gated attention MIL adapted to pre-extracted CT slice features."""

from __future__ import annotations

import torch
from torch import nn


class GatedAttentionMIL(nn.Module):
    """Ilse et al. gated attention pooling over a bag of instance features."""

    def __init__(
        self,
        input_dim: int = 2048,
        hidden_dim: int = 512,
        attention_dim: int = 128,
        num_classes: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.instance_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.attention_v = nn.Linear(hidden_dim, attention_dim)
        self.attention_u = nn.Linear(hidden_dim, attention_dim)
        self.attention_w = nn.Linear(attention_dim, 1)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim == 2:
            features = features.unsqueeze(0)
        if features.ndim != 3:
            raise ValueError(
                f"Expected feature bags shaped (batch, instances, features), got {features.shape}"
            )

        encoded = self.instance_encoder(features)
        gated = torch.tanh(self.attention_v(encoded)) * torch.sigmoid(self.attention_u(encoded))
        scores = self.attention_w(gated).squeeze(-1)
        attention = torch.softmax(scores, dim=1)
        bag_representation = torch.sum(attention.unsqueeze(-1) * encoded, dim=1)
        return self.classifier(bag_representation), attention
