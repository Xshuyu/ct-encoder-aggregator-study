"""Ordered-sequence baselines for the axial instance dimension.

The internal review asked whether the benefit attributed to ordered axial
modelling actually comes from modelling order, noting that the comparison set
was drawn from permutation-invariant whole-slide MIL.  These baselines answer
that directly: each one keeps the primary model's gated attention pooling and
its plain linear head, and replaces only the contextualizer.  Any difference
between them is therefore attributable to the sequence operator alone.

``AxialTransformerMIL`` carries the explicit axial positional encoding the
review asked for, reusing the same deterministic encoding as the primary model
so the two differ in attention formulation rather than in how position is
represented.
"""

from __future__ import annotations

import torch
from torch import nn

from .pooling import GatedAttentionPooling
from .triwin_context_mil import sinusoidal_axial_encoding


def _masked_fill(features: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return features
    return features * mask.unsqueeze(-1).to(features.dtype)


class _SequenceMILBase(nn.Module):
    """Shared projection, pooling and head; subclasses supply the operator."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        *,
        hidden_dim: int = 768,
        dropout: float = 0.1,
        pooling_hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        if input_dim < 1 or num_classes < 2:
            raise ValueError("input_dim must be positive and num_classes at least two")
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.project = nn.Linear(input_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.pool = GatedAttentionPooling(
            input_dim=hidden_dim,
            hidden_dim=pooling_hidden_dim,
            dropout=dropout,
            zero_init=True,
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def contextualize(
        self, hidden: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    def forward(
        self,
        features: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim == 2:
            features = features.unsqueeze(0)
        if features.ndim != 3 or features.shape[-1] != self.input_dim:
            raise ValueError("feature bags must have shape [batch, instances, input_dim]")
        if mask is not None:
            mask = mask.bool()
            if mask.shape != features.shape[:2]:
                raise ValueError("mask must have shape [batch, instances]")
            if not torch.all(mask.any(dim=1)):
                raise ValueError("every bag must contain at least one valid instance")
        hidden = self.dropout(self.norm(self.project(features.float())))
        contextualized = self.contextualize(_masked_fill(hidden, mask), mask)
        pooled, weights = self.pool(contextualized, mask=mask)
        return self.classifier(pooled), weights


class _RecurrentMIL(_SequenceMILBase):
    cell: type[nn.RNNBase]

    def __init__(self, input_dim: int, num_classes: int, **kwargs) -> None:
        layers = kwargs.pop("layers", 2)
        super().__init__(input_dim, num_classes, **kwargs)
        # Bidirectional halves per-direction width so the output stays hidden_dim.
        if self.hidden_dim % 2:
            raise ValueError("hidden_dim must be even for a bidirectional baseline")
        self.recurrent = self.cell(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim // 2,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
        )

    def contextualize(
        self, hidden: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        # Run in fp32: cuDNN recurrent kernels are the one place in this study
        # where autocast has produced non-finite activations.
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            output, _ = self.recurrent(hidden.float())
        return _masked_fill(output, mask) + hidden


class BiLSTMMIL(_RecurrentMIL):
    cell = nn.LSTM


class BiGRUMIL(_RecurrentMIL):
    cell = nn.GRU


class TemporalCNNMIL(_SequenceMILBase):
    """Dilated 1-D convolutions over the axial axis, order-aware but local."""

    def __init__(
        self, input_dim: int, num_classes: int, *, kernel_size: int = 5, **kwargs
    ) -> None:
        super().__init__(input_dim, num_classes, **kwargs)
        if kernel_size < 1 or not kernel_size % 2:
            raise ValueError("kernel_size must be a positive odd number")
        blocks = []
        for dilation in (1, 2, 4):
            blocks.append(
                nn.Sequential(
                    nn.Conv1d(
                        self.hidden_dim,
                        self.hidden_dim,
                        kernel_size,
                        padding=dilation * (kernel_size // 2),
                        dilation=dilation,
                    ),
                    nn.GELU(),
                    # GroupNorm, not BatchNorm: a batch-norm running variance
                    # poisoned by one mixed-precision overflow stays poisoned,
                    # and evaluation then returns non-finite probabilities for
                    # the rest of the run. GroupNorm keeps no running state, and
                    # it also matches the other baselines, none of which carry
                    # batch statistics, so the comparison stays clean.
                    nn.GroupNorm(num_groups=8, num_channels=self.hidden_dim),
                )
            )
        self.blocks = nn.ModuleList(blocks)

    def contextualize(
        self, hidden: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        # fp32 boundary, as for the recurrent and attention operators.
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            current = hidden.float().transpose(1, 2)
            for block in self.blocks:
                current = current + block(current)
        return _masked_fill(current.transpose(1, 2), mask)


class AxialTransformerMIL(_SequenceMILBase):
    """Self-attention with the explicit axial positional encoding."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        *,
        num_heads: int = 8,
        layers: int = 2,
        **kwargs,
    ) -> None:
        super().__init__(input_dim, num_classes, **kwargs)
        if self.hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=num_heads,
            dim_feedforward=2 * self.hidden_dim,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)

    def contextualize(
        self, hidden: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        position = sinusoidal_axial_encoding(
            hidden.shape[1],
            self.hidden_dim,
            device=hidden.device,
            dtype=hidden.dtype,
        )
        padding_mask = None if mask is None else ~mask
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            output = self.encoder(
                (hidden + position.unsqueeze(0)).float(),
                src_key_padding_mask=padding_mask,
            )
        return _masked_fill(output, mask)


SEQUENCE_BASELINES = {
    "bilstm": BiLSTMMIL,
    "bigru": BiGRUMIL,
    "temporal_cnn": TemporalCNNMIL,
    "axial_transformer": AxialTransformerMIL,
}


def build_sequence_baseline(
    method: str, *, input_dim: int, num_classes: int, hidden_dim: int = 768
) -> nn.Module:
    if method not in SEQUENCE_BASELINES:
        raise ValueError(f"unknown sequence baseline: {method}")
    return SEQUENCE_BASELINES[method](
        input_dim, num_classes, hidden_dim=hidden_dim
    )


__all__ = [
    "SEQUENCE_BASELINES",
    "AxialTransformerMIL",
    "BiGRUMIL",
    "BiLSTMMIL",
    "TemporalCNNMIL",
    "build_sequence_baseline",
]
