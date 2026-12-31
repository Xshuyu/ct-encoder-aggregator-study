"""Revised context-aware MIL head with an explicit linear classifier.

This module is intentionally separate from the historical KA-FusionMIL
implementation.  The old basis-parameterized head remains available only for
reproducing the frozen V1 experiments; it is not used by TriWin-ContextMIL.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .attention import ImprovedHDMILayer
from .pooling import GatedAttentionPooling


def sinusoidal_axial_encoding(
    length: int,
    feature_dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return a deterministic encoding over superior-inferior position.

    ``positions`` defaults to normalized instance rank on ``[-1, 1]``, which is
    the frozen behaviour.  Passing a tensor instead expresses position in
    physically normalized units, so that bags acquired at different z-spacings
    occupy proportionally different portions of the range.  A ``[length]``
    tensor yields ``[length, feature_dim]``; a ``[batch, length]`` tensor yields
    ``[batch, length, feature_dim]``.
    """

    if length < 1 or feature_dim < 1:
        raise ValueError("length and feature_dim must be positive")
    if positions is None:
        position = torch.linspace(-1.0, 1.0, length, device=device, dtype=torch.float32)
    else:
        position = positions.to(device=device, dtype=torch.float32)
        if position.ndim not in (1, 2) or position.shape[-1] != length:
            raise ValueError("positions must have shape [length] or [batch, length]")
    pairs = (feature_dim + 1) // 2
    frequency = torch.exp(
        torch.arange(pairs, device=device, dtype=torch.float32)
        * (-math.log(10_000.0) / max(1, pairs - 1))
    )
    phase = math.pi * position[..., None] / frequency
    encoding = torch.empty(
        (*position.shape, feature_dim), device=device, dtype=torch.float32
    )
    encoding[..., 0::2] = torch.sin(phase[..., : encoding[..., 0::2].shape[-1]])
    if feature_dim > 1:
        encoding[..., 1::2] = torch.cos(phase[..., : encoding[..., 1::2].shape[-1]])
    return encoding.to(dtype=dtype)


class TriWinContextMIL(nn.Module):
    """Contextual feature-bag classifier used by the revised manuscript.

    The task head is exactly ``nn.Linear``.  Axial order is represented by a
    deterministic, parameter-free sinusoidal encoding before contextualization.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        *,
        num_heads: int = 8,
        dropout: float = 0.1,
        temperature: float = 1.5,
        attention_smoothing: float = 0.05,
        pooling_hidden_dim: int = 256,
        use_position: bool = True,
    ) -> None:
        super().__init__()
        if input_dim < 1 or num_classes < 2:
            raise ValueError("input_dim must be positive and num_classes at least two")
        if num_heads < 1 or input_dim % num_heads:
            raise ValueError("input_dim must be divisible by num_heads")
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.use_position = bool(use_position)
        self.contextualizer = ImprovedHDMILayer(
            feature_dim=input_dim,
            num_heads=num_heads,
            dropout=dropout,
            temperature=temperature,
            attention_smoothing=attention_smoothing,
        )
        self.pool = GatedAttentionPooling(
            input_dim=input_dim,
            hidden_dim=pooling_hidden_dim,
            dropout=dropout,
            zero_init=True,
        )
        self.classifier = nn.Linear(input_dim, num_classes)

    def forward(
        self,
        features: torch.Tensor,
        mask: torch.Tensor | None = None,
        axial_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim == 2:
            features = features.unsqueeze(0)
        if features.ndim != 3 or features.shape[-1] != self.input_dim:
            raise ValueError("feature bags must have shape [batch, instances, input_dim]")
        if mask is not None:
            if mask.shape != features.shape[:2]:
                raise ValueError("mask must have shape [batch, instances]")
            mask = mask.bool()
            if not torch.all(mask.any(dim=1)):
                raise ValueError("every bag must contain at least one valid instance")
        if axial_positions is not None:
            if axial_positions.ndim == 1:
                axial_positions = axial_positions.unsqueeze(0)
            if axial_positions.shape != features.shape[:2]:
                raise ValueError("axial_positions must have shape [batch, instances]")
            if not self.use_position:
                raise ValueError("axial_positions requires use_position")
        contextualizer_input = features
        if self.use_position:
            position = sinusoidal_axial_encoding(
                features.shape[1],
                self.input_dim,
                device=features.device,
                dtype=features.dtype,
                positions=axial_positions,
            )
            if position.ndim == 2:
                position = position.unsqueeze(0)
            contextualizer_input = features + position
        key_mask = None if mask is None else mask[:, None, None, :]
        with torch.autocast(device_type=features.device.type, enabled=False):
            contextualized, _ = self.contextualizer(
                contextualizer_input.float(), mask=key_mask
            )
        pooled, weights = self.pool(contextualized, mask=mask)
        return self.classifier(pooled), weights


__all__ = ["TriWinContextMIL", "sinusoidal_axial_encoding"]
