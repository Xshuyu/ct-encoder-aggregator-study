"""Patient-level public infection pretraining for a transferable CT encoder."""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from ..data.public_pretraining import (
    PUBLIC_DATASET_DOI,
    PUBLIC_DATA_PAPER_DOI,
    PUBLIC_PRETRAINING_SEED,
)
from .pooling import GatedAttentionPooling


class PublicInfectionPretrainer(nn.Module):
    """Three-class patient classifier whose encoder alone is transferable."""

    def __init__(self, encoder: nn.Module, feature_dim: int, num_classes: int = 3):
        super().__init__()
        self.encoder = encoder
        self.feature_dim = int(feature_dim)
        self.pooling = GatedAttentionPooling(
            self.feature_dim, hidden_dim=256, zero_init=False
        )
        self.public_head = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Dropout(0.2),
            nn.Linear(self.feature_dim, num_classes),
        )

    def forward(self, x, return_attention: bool = False):
        batch, slices = x.shape[:2]
        features = self.encoder(x.flatten(0, 1))
        if isinstance(features, tuple):
            features = features[0]
        if hasattr(features, "logits"):
            features = features.logits
        if features.dim() == 4:
            features = features.mean(dim=(2, 3))
        features = features.reshape(batch, slices, -1)
        if features.shape[-1] != self.feature_dim:
            raise ValueError(
                f"Public encoder feature dimension {features.shape[-1]} does not "
                f"match configured {self.feature_dim}"
            )
        pooled, attention = self.pooling(features)
        logits = self.public_head(pooled)
        return (logits, attention) if return_attention else logits


def build_public_resnet50_pretrainer(*, imagenet_weights: bool = True):
    """Match the target ResNet-50 encoder and train only its final stage."""
    weights = models.ResNet50_Weights.IMAGENET1K_V1 if imagenet_weights else None
    encoder = models.resnet50(weights=weights)
    encoder.fc = nn.Identity()
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    for parameter in encoder.layer4.parameters():
        parameter.requires_grad = True
    return PublicInfectionPretrainer(encoder, feature_dim=2048)


def public_encoder_checkpoint_payload(model, *, training_metadata: dict) -> dict:
    """Export only encoder weights and aggregate provenance, never the public head."""
    encoder_state = OrderedDict(
        (name, tensor.detach().cpu())
        for name, tensor in model.encoder.state_dict().items()
    )
    metadata = {
        "schema_version": 1,
        "purpose": "infection_domain_pretraining_only",
        "dataset_doi": PUBLIC_DATASET_DOI,
        "data_paper_doi": PUBLIC_DATA_PAPER_DOI,
        "split_seed": PUBLIC_PRETRAINING_SEED,
        "target_task_labels_used": False,
        "locked_test_accessed": False,
        **training_metadata,
    }
    return {
        "encoder_architecture": "torchvision_resnet50",
        "encoder_state_dict": encoder_state,
        "metadata": metadata,
    }


def load_public_encoder_checkpoint(base_model, checkpoint, *, strict: bool = True):
    """Load an attested public encoder into a target model backbone."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("encoder_architecture") != "torchvision_resnet50":
        raise ValueError("Public encoder checkpoint architecture is not ResNet-50")
    metadata = payload.get("metadata", {})
    if metadata.get("purpose") != "infection_domain_pretraining_only":
        raise ValueError("Checkpoint is not attested for infection-domain pretraining")
    if metadata.get("locked_test_accessed") is not False:
        raise ValueError("Public encoder checkpoint does not attest a closed locked test")
    if metadata.get("target_task_labels_used") is not False:
        raise ValueError("Public encoder checkpoint used target-task labels")
    base_model.load_state_dict(payload["encoder_state_dict"], strict=strict)
    return metadata


class PublicDomainResidualResNet50(nn.Module):
    """Add a frozen public-CT layer-4 residual to an ImageNet ResNet-50.

    The ImageNet path remains the trainable foundation.  The public branch
    receives the same frozen layer-3 activation, and a bounded, zero-initialized
    channel gate injects only the normalized public-minus-ImageNet difference.
    Thus the encoder is exactly the ImageNet foundation at epoch zero.
    """

    def __init__(
        self,
        imagenet_encoder: nn.Module,
        public_encoder: nn.Module,
        *,
        feature_dim: int = 2048,
        maximum_residual_scale: float = 0.25,
    ) -> None:
        super().__init__()
        if maximum_residual_scale <= 0.0:
            raise ValueError("maximum_residual_scale must be positive")
        self.feature_dim = int(feature_dim)
        self.maximum_residual_scale = float(maximum_residual_scale)
        self.conv1 = imagenet_encoder.conv1
        self.bn1 = imagenet_encoder.bn1
        self.relu = imagenet_encoder.relu
        self.maxpool = imagenet_encoder.maxpool
        self.layer1 = imagenet_encoder.layer1
        self.layer2 = imagenet_encoder.layer2
        self.layer3 = imagenet_encoder.layer3
        self.imagenet_layer4 = imagenet_encoder.layer4
        self.public_layer4 = public_encoder.layer4
        self.avgpool = imagenet_encoder.avgpool
        self.residual_gate = nn.Parameter(torch.zeros(self.feature_dim))
        self.public_layer4.requires_grad_(False)
        self.public_layer4.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.public_layer4.eval()
        return self

    def _shared_forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        return self.layer3(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared = self._shared_forward(x)
        imagenet_features = torch.flatten(
            self.avgpool(self.imagenet_layer4(shared)), 1,
        )
        with torch.no_grad():
            public_features = torch.flatten(
                self.avgpool(self.public_layer4(shared.detach())), 1,
            )
        if imagenet_features.shape[-1] != self.feature_dim:
            raise ValueError(
                f"Expected {self.feature_dim} features, received "
                f"{imagenet_features.shape[-1]}"
            )
        difference = F.layer_norm(
            public_features - imagenet_features.detach(), (self.feature_dim,),
        )
        gate = self.maximum_residual_scale * torch.tanh(self.residual_gate)
        return imagenet_features + gate * difference


def build_public_domain_residual_resnet50(
    checkpoint, *, maximum_residual_scale: float = 0.25,
):
    """Build the ImageNet foundation plus a frozen attested public residual."""
    imagenet_encoder = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    imagenet_encoder.fc = nn.Identity()
    # The public branch is an extra construction step.  Isolate its temporary
    # random initialization so later MIL head initialization remains exactly
    # seed-matched to the ImageNet-only control.
    with torch.random.fork_rng(devices=[]):
        public_encoder = models.resnet50(weights=None)
        public_encoder.fc = nn.Identity()
        metadata = load_public_encoder_checkpoint(public_encoder, checkpoint)
    for parameter in imagenet_encoder.parameters():
        parameter.requires_grad = False
    for parameter in imagenet_encoder.layer4.parameters():
        parameter.requires_grad = True
    return (
        PublicDomainResidualResNet50(
            imagenet_encoder,
            public_encoder,
            maximum_residual_scale=maximum_residual_scale,
        ),
        metadata,
    )
