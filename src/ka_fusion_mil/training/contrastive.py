"""Patient-level contrastive objectives for ordered axial CT bags."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AxialSubbagProjectionHead(nn.Module):
    """Small training-only projector for patient-level contrastive learning."""

    def __init__(self, input_dim: int, hidden_dim: int = 256, output_dim: int = 128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.layers(features), dim=-1)


def supervised_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute supervised contrastive loss over multiple patient views.

    ``features`` has shape ``[batch, views, dimension]``. Each patient's
    alternate axial view guarantees at least one positive for every anchor,
    even when a class appears only once in a minibatch.
    """
    if features.ndim != 3:
        raise ValueError("features must have shape [batch, views, dimension]")
    if features.shape[0] != labels.shape[0]:
        raise ValueError("features and labels must have the same batch size")
    if features.shape[1] < 2:
        raise ValueError("at least two views per patient are required")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    batch_size, num_views, feature_dim = features.shape
    flattened = F.normalize(features, dim=-1).reshape(-1, feature_dim)
    expanded_labels = labels.reshape(-1, 1).expand(-1, num_views).reshape(-1)
    logits = flattened @ flattened.transpose(0, 1) / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()

    identity = torch.eye(
        batch_size * num_views, dtype=torch.bool, device=features.device,
    )
    positive_mask = expanded_labels[:, None].eq(expanded_labels[None, :]) & ~identity
    denominator_mask = ~identity
    log_denominator = torch.logsumexp(
        logits.masked_fill(~denominator_mask, float("-inf")), dim=1,
    )
    log_probability = logits - log_denominator[:, None]
    positives_per_anchor = positive_mask.sum(dim=1)
    if torch.any(positives_per_anchor == 0):
        raise RuntimeError("every anchor must have at least one positive view")
    mean_positive_log_probability = (
        log_probability.masked_fill(~positive_mask, 0.0).sum(dim=1)
        / positives_per_anchor
    )
    return -mean_positive_log_probability.mean()


def axial_subbag_contrastive_loss(
    full_logits: torch.Tensor,
    subbag_logits: torch.Tensor,
    labels: torch.Tensor,
    full_features: torch.Tensor,
    subbag_features: torch.Tensor,
    projector: nn.Module,
    subbag_ce_weight: float = 0.5,
    contrastive_weight: float = 0.2,
    temperature: float = 1.0,
):
    """Classify both axial views and contrast their patient embeddings."""
    if contrastive_weight < 0:
        raise ValueError("contrastive_weight must be non-negative")
    full_ce = F.cross_entropy(full_logits, labels)
    subbag_ce = F.cross_entropy(subbag_logits, labels)
    projected = projector(torch.stack((full_features, subbag_features), dim=1))
    contrastive = supervised_contrastive_loss(projected, labels, temperature)
    total = full_ce + subbag_ce_weight * subbag_ce + contrastive_weight * contrastive
    return total, {
        "full_ce": float(full_ce.detach()),
        "subbag_ce": float(subbag_ce.detach()),
        "supervised_contrastive": float(contrastive.detach()),
        "contrastive_weight": float(contrastive_weight),
    }
