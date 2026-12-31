"""Patient-level pooling and axial evidence layers for slice sequences."""

import math

import torch
import torch.nn as nn


class GatedAttentionPooling(nn.Module):
    """Learn a normalized importance weight for every slice.

    By default the final scoring layer is zero-initialized, so the module starts
    as exact mean pooling. Classic AB-MIL can retain the standard initialization.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        zero_init: bool = True,
    ) -> None:
        super().__init__()
        self.value = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.gate = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.score = nn.Linear(hidden_dim, 1, bias=False)
        if zero_init:
            nn.init.zeros_(self.score.weight)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        logits = self.score(self.value(x) * self.gate(x)).squeeze(-1)
        if mask is not None:
            logits = logits.masked_fill(~mask.bool(), float("-inf"))
        weights = torch.softmax(logits, dim=1)
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)
        return pooled, weights


class AxialPyramidResidual(nn.Module):
    """Model ordered superior/middle/inferior evidence as an AB-MIL residual.

    The enclosing network computes the ordinary global AB-MIL representation.
    This branch then summarizes three contiguous axial regions after adding
    positional and local-neighbour context. Its scalar fusion gate is
    zero-initialized, so the complete model starts exactly at the AB-MIL anchor
    while retaining a direct gradient into the new pathway.
    """

    def __init__(
        self,
        input_dim: int,
        attention_dim: int = 256,
        bottleneck_dim: int = 256,
        num_regions: int = 3,
    ) -> None:
        super().__init__()
        if num_regions < 2:
            raise ValueError("axial pyramid requires at least two regions")
        self.num_regions = num_regions
        self.position_projection = nn.Linear(4, input_dim, bias=False)
        self.local_context = nn.Conv1d(
            input_dim, input_dim, kernel_size=5, groups=input_dim, bias=False,
        )
        with torch.no_grad():
            self.local_context.weight[:, 0, :] = torch.tensor(
                [0.1, 0.2, 0.4, 0.2, 0.1],
            )
        self.context_scale = nn.Parameter(torch.tensor(0.1))
        self.context_norm = nn.LayerNorm(input_dim)
        self.region_pool = GatedAttentionPooling(
            input_dim, hidden_dim=attention_dim, zero_init=False,
        )
        self.region_score = nn.Linear(input_dim, 1, bias=False)
        self.delta_projection = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, input_dim),
        )
        self.fusion_scale = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor, global_pooled: torch.Tensor):
        _, num_slices, _ = x.shape
        if num_slices < self.num_regions:
            raise ValueError(
                f"need at least {self.num_regions} slices, received {num_slices}"
            )
        position = torch.linspace(-1.0, 1.0, num_slices, device=x.device, dtype=x.dtype)
        position_features = torch.stack(
            (position, position.square(), torch.sin(math.pi * position),
             torch.cos(math.pi * position)),
            dim=-1,
        )
        positional = self.position_projection(position_features).unsqueeze(0)
        padded = torch.nn.functional.pad(x.transpose(1, 2), (2, 2), mode="replicate")
        local = self.local_context(padded).transpose(1, 2)
        contextual = self.context_norm(
            x + positional + torch.tanh(self.context_scale) * local
        )

        boundaries = torch.linspace(
            0, num_slices, self.num_regions + 1, device=x.device,
        ).round().to(torch.long)
        region_bags = []
        region_weights = []
        for index in range(self.num_regions):
            start = int(boundaries[index].item())
            stop = int(boundaries[index + 1].item())
            bag, weights = self.region_pool(contextual[:, start:stop])
            region_bags.append(bag)
            padded_weights = x.new_zeros(x.shape[0], num_slices)
            padded_weights[:, start:stop] = weights
            region_weights.append(padded_weights)

        stacked = torch.stack(region_bags, dim=1)
        region_importance = torch.softmax(self.region_score(stacked).squeeze(-1), dim=1)
        regional = torch.sum(stacked * region_importance.unsqueeze(-1), dim=1)
        delta = self.delta_projection(regional - global_pooled)
        return torch.tanh(self.fusion_scale) * delta, torch.stack(region_weights, dim=1)


class AxialClassEvidenceBranch(nn.Module):
    """Class-conditional evidence from ordered neighbouring CT slices."""

    def __init__(self, input_dim: int, hidden_dim: int = 256, num_classes: int = 2) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.position_projection = nn.Linear(4, input_dim, bias=False)
        self.axial_context = nn.Conv1d(
            input_dim, input_dim, kernel_size=3, groups=input_dim, bias=False,
        )
        with torch.no_grad():
            self.axial_context.weight[:, 0, :] = torch.tensor([0.25, 0.5, 0.25])
        self.context_scale = nn.Parameter(torch.tensor(0.1))
        self.context_norm = nn.LayerNorm(input_dim)
        self.value = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh())
        self.gate = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Sigmoid())
        self.class_score = nn.Linear(hidden_dim, num_classes, bias=False)
        self.classifier_weight = nn.Parameter(torch.empty(num_classes, input_dim))
        self.classifier_bias = nn.Parameter(torch.zeros(num_classes))
        nn.init.xavier_uniform_(self.classifier_weight)

    def forward(self, x: torch.Tensor):
        _, num_slices, _ = x.shape
        position = torch.linspace(-1.0, 1.0, num_slices, device=x.device, dtype=x.dtype)
        position_features = torch.stack(
            (position, position.square(), torch.sin(math.pi * position), torch.cos(math.pi * position)),
            dim=-1,
        )
        position_context = self.position_projection(position_features).unsqueeze(0)
        padded = torch.nn.functional.pad(x.transpose(1, 2), (1, 1), mode="replicate")
        local_context = self.axial_context(padded).transpose(1, 2)
        contextual = self.context_norm(
            x + position_context + torch.tanh(self.context_scale) * local_context
        )
        scores = self.class_score(self.value(contextual) * self.gate(contextual))
        weights = torch.softmax(scores.transpose(1, 2), dim=-1)
        class_bags = torch.einsum("bcs,bsd->bcd", weights, contextual)
        evidence_logits = (
            torch.einsum("bcd,cd->bc", class_bags, self.classifier_weight)
            + self.classifier_bias
        )
        return evidence_logits, weights


class AxialClassFeatureFusion(nn.Module):
    """Fuse ordered class-specific slice evidence into a feature delta."""

    def __init__(
        self,
        input_dim: int,
        attention_dim: int = 256,
        fusion_dim: int = 128,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.position_projection = nn.Linear(4, input_dim, bias=False)
        self.axial_context = nn.Conv1d(
            input_dim, input_dim, kernel_size=3, groups=input_dim, bias=False,
        )
        with torch.no_grad():
            self.axial_context.weight[:, 0, :] = torch.tensor([0.25, 0.5, 0.25])
        self.context_scale = nn.Parameter(torch.tensor(0.1))
        self.context_norm = nn.LayerNorm(input_dim)
        self.value = nn.Sequential(nn.Linear(input_dim, attention_dim), nn.Tanh())
        self.gate = nn.Sequential(nn.Linear(input_dim, attention_dim), nn.Sigmoid())
        self.class_score = nn.Linear(attention_dim, num_classes, bias=False)
        self.bag_projection = nn.Sequential(
            nn.Linear(input_dim, fusion_dim),
            nn.GELU(),
        )
        self.output_projection = nn.Linear(num_classes * fusion_dim, input_dim)
        self.output_norm = nn.LayerNorm(input_dim)

    def forward(self, x: torch.Tensor):
        _, num_slices, _ = x.shape
        position = torch.linspace(-1.0, 1.0, num_slices, device=x.device, dtype=x.dtype)
        position_features = torch.stack(
            (position, position.square(), torch.sin(math.pi * position), torch.cos(math.pi * position)),
            dim=-1,
        )
        position_context = self.position_projection(position_features).unsqueeze(0)
        padded = torch.nn.functional.pad(x.transpose(1, 2), (1, 1), mode="replicate")
        local_context = self.axial_context(padded).transpose(1, 2)
        contextual = self.context_norm(
            x + position_context + torch.tanh(self.context_scale) * local_context
        )
        scores = self.class_score(self.value(contextual) * self.gate(contextual))
        weights = torch.softmax(scores.transpose(1, 2), dim=-1)
        class_bags = torch.einsum("bcs,bsd->bcd", weights, contextual)
        compact_bags = self.bag_projection(class_bags).flatten(1)
        feature_delta = self.output_norm(self.output_projection(compact_bags))
        return feature_delta, weights
