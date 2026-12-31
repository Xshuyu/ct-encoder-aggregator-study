"""Shared feature-bag runner for public chest-CT method benchmarks.

This module contains no dataset discovery and never serializes identifiers.  A
separate intake audit must validate patient separation before a real loader is
passed here.  Until that happens, the runner is exercised with synthetic bags.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ka_fusion_mil.evaluation.public_benchmark import (
    classification_loss,
    evaluate_multilabel,
    evaluate_single_label,
)

from .abmil import GatedAttentionMIL
from .ka_feature_control import FrozenFeatureKAFusionMIL
from .pinned_public import PinnedDTFDMIL, PinnedTransMIL
from ka_fusion_mil.models.triwin_context_mil import TriWinContextMIL

PUBLIC_METHOD_STATUS = {
    "mean_pooling": "synthetic_ready",
    "gated_abmil": "synthetic_ready",
    "ka_fusion_mil": "synthetic_ready",
    "triwin_context_mil": "synthetic_ready",
    "transmil": "synthetic_ready_pinned_upstream",
    "dtfd_mil": "synthetic_ready_pinned_upstream",
}


class MeanPoolingMIL(nn.Module):
    """Arithmetic-mean feature pooling followed by a linear task head."""

    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        if input_dim < 1 or num_classes < 2:
            raise ValueError("input_dim must be positive and num_classes at least two")
        self.classifier = nn.Linear(input_dim, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 2:
            features = features.unsqueeze(0)
        if features.ndim != 3:
            raise ValueError("feature bags must have shape [batch, instances, features]")
        return self.classifier(features.mean(dim=1))


def build_public_feature_model(
    method: str,
    *,
    input_dim: int,
    num_classes: int,
    third_party_root: str | Path | None = None,
) -> nn.Module:
    """Build a currently audited feature-level method implementation."""

    if method not in PUBLIC_METHOD_STATUS:
        raise ValueError(f"unknown public benchmark method: {method}")
    status = PUBLIC_METHOD_STATUS[method]
    if not status.startswith("synthetic_ready"):
        raise NotImplementedError(
            f"{method} is {status}; using an approximate stand-in is prohibited"
        )
    if method == "mean_pooling":
        return MeanPoolingMIL(input_dim, num_classes)
    if method == "gated_abmil":
        return GatedAttentionMIL(
            input_dim=input_dim,
            hidden_dim=min(512, max(32, input_dim)),
            attention_dim=min(128, max(16, input_dim // 2)),
            num_classes=num_classes,
        )
    if method in {"transmil", "dtfd_mil"}:
        if third_party_root is None:
            raise ValueError(f"{method} requires third_party_root")
        if method == "transmil":
            return PinnedTransMIL(
                third_party_root, input_dim=input_dim, num_classes=num_classes,
            )
        return PinnedDTFDMIL(
            third_party_root, input_dim=input_dim, num_classes=num_classes,
        )
    if method == "triwin_context_mil":
        num_heads = min(8, input_dim)
        while input_dim % num_heads and num_heads > 1:
            num_heads -= 1
        return TriWinContextMIL(
            input_dim=input_dim,
            num_classes=num_classes,
            num_heads=num_heads,
            pooling_hidden_dim=min(256, max(32, input_dim)),
        )
    num_heads = min(8, input_dim)
    while input_dim % num_heads and num_heads > 1:
        num_heads -= 1
    return FrozenFeatureKAFusionMIL(
        input_dim=input_dim,
        num_heads=num_heads,
        pooling_hidden_dim=min(256, max(32, input_dim)),
        num_classes=num_classes,
    )


def extract_logits(output, *, expected_classes: int) -> torch.Tensor:
    """Normalize model-specific outputs to a validated logits matrix."""

    logits = output[0] if isinstance(output, (tuple, list)) else output
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
        raise ValueError("model output must contain logits shaped [batch, classes]")
    if logits.shape[1] != expected_classes:
        raise ValueError("model logits width does not match the configured task")
    if not torch.isfinite(logits).all():
        raise ValueError("model produced non-finite logits")
    return logits


def _unpack_batch(batch) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise ValueError("each batch must contain features and targets")
    return batch[0], batch[1]


def public_training_loss(
    model: nn.Module,
    features: torch.Tensor,
    targets: torch.Tensor,
    *,
    task_kind: str,
    num_classes: int,
    pos_weight: torch.Tensor | None = None,
    class_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the frozen task loss, including DTFD-MIL's tier-1 objective."""

    method_specific_training = hasattr(model, "forward_training") and (
        not hasattr(model, "aggregator")
        or hasattr(model.aggregator, "forward_training")
    )
    if method_specific_training:
        logits, auxiliary_logits, repeats = model.forward_training(features)
        logits = extract_logits(logits, expected_classes=num_classes)
        auxiliary_logits = extract_logits(
            auxiliary_logits, expected_classes=num_classes,
        )
        repeated_targets = targets.repeat_interleave(repeats, dim=0)
        loss = classification_loss(
            logits,
            targets,
            task_kind=task_kind,
            pos_weight=pos_weight,
            class_weight=class_weight,
        )
        return loss + classification_loss(
            auxiliary_logits,
            repeated_targets,
            task_kind=task_kind,
            pos_weight=pos_weight,
            class_weight=class_weight,
        )
    logits = extract_logits(model(features), expected_classes=num_classes)
    return classification_loss(
        logits,
        targets,
        task_kind=task_kind,
        pos_weight=pos_weight,
        class_weight=class_weight,
    )


def train_public_feature_epoch(
    model: nn.Module,
    loader: Iterable,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    task_kind: str,
    num_classes: int,
) -> dict:
    """Train one epoch and return aggregate optimization telemetry only."""

    model.train()
    loss_sum = 0.0
    sample_count = 0
    batch_count = 0
    for batch in loader:
        features, targets = _unpack_batch(batch)
        features = features.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = public_training_loss(
            model,
            features,
            targets,
            task_kind=task_kind,
            num_classes=num_classes,
        )
        loss.backward()
        optimizer.step()
        batch_size = int(features.shape[0])
        loss_sum += float(loss.detach()) * batch_size
        sample_count += batch_size
        batch_count += 1
    if sample_count == 0:
        raise ValueError("training loader is empty")
    return {
        "mean_loss": loss_sum / sample_count,
        "sample_count": sample_count,
        "batch_count": batch_count,
        "contains_identifiers": False,
    }


def evaluate_public_feature_model(
    model: nn.Module,
    loader: Iterable,
    *,
    device: torch.device,
    task_kind: str,
    num_classes: int,
) -> dict:
    """Evaluate in memory and return the frozen aggregate metric schema."""

    model.eval()
    label_batches: list[np.ndarray] = []
    probability_batches: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            features, targets = _unpack_batch(batch)
            logits = extract_logits(
                model(features.to(device)), expected_classes=num_classes,
            )
            probabilities = (
                torch.sigmoid(logits)
                if task_kind == "multilabel"
                else torch.softmax(logits, dim=1)
            )
            label_batches.append(targets.detach().cpu().numpy())
            probability_batches.append(probabilities.cpu().numpy())
    if not label_batches:
        raise ValueError("evaluation loader is empty")
    labels = np.concatenate(label_batches, axis=0)
    probabilities = np.concatenate(probability_batches, axis=0)
    if task_kind == "multilabel":
        return evaluate_multilabel(labels, probabilities)
    return evaluate_single_label(labels, probabilities, num_classes=num_classes)


__all__ = [
    "PUBLIC_METHOD_STATUS",
    "MeanPoolingMIL",
    "build_public_feature_model",
    "evaluate_public_feature_model",
    "extract_logits",
    "public_training_loss",
    "train_public_feature_epoch",
]
