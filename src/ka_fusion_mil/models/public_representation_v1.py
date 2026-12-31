"""Model, view, objective, and export components for public representation V1."""

from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SimCLRRepresentationV1(nn.Module):
    """ResNet-50 representation encoder with a disposable projection head."""

    def __init__(self, *, imagenet_weights: bool = False, projection_dim: int = 128):
        super().__init__()
        if projection_dim < 2:
            raise ValueError("projection_dim must be at least two")
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if imagenet_weights else None
        self.encoder = models.resnet50(weights=weights)
        self.encoder.fc = nn.Identity()
        self.feature_dim = 2048
        self.projection = nn.Sequential(
            nn.Linear(self.feature_dim, self.feature_dim, bias=False),
            nn.BatchNorm1d(self.feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.feature_dim, projection_dim),
        )

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(images)
        projections = F.normalize(self.projection(features), dim=1)
        return features, projections


class Layer4TrainableResNet50(nn.Module):
    """ResNet-50 with a frozen stem/layers 1--3 and trainable final stage."""

    feature_dim = 2048

    def __init__(self, *, imagenet_weights: bool = False):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if imagenet_weights else None
        self.network = models.resnet50(weights=weights)
        self.network.fc = nn.Identity()
        self.network.requires_grad_(False)
        self.network.layer4.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        self.network.eval()
        self.network.layer4.train(mode)
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        network = self.network
        with torch.no_grad():
            features = network.conv1(images)
            features = network.bn1(features)
            features = network.relu(features)
            features = network.maxpool(features)
            features = network.layer1(features)
            features = network.layer2(features)
            features = network.layer3(features)
        features = network.layer4(features)
        return torch.flatten(network.avgpool(features), 1)


class PublicImageBagModel(nn.Module):
    """Connect a shared slice encoder to any audited feature-level MIL model."""

    def __init__(self, encoder: nn.Module, aggregator: nn.Module, *, encoder_chunk_size: int = 16):
        super().__init__()
        if encoder_chunk_size < 1:
            raise ValueError("encoder_chunk_size must be positive")
        self.encoder = encoder
        self.aggregator = aggregator
        self.encoder_chunk_size = encoder_chunk_size

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError("image bags must have shape [batch, slices, 3, height, width]")
        batch, slices = images.shape[:2]
        flattened = images.flatten(0, 1)
        features = torch.cat(
            [self.encoder(chunk) for chunk in flattened.split(self.encoder_chunk_size)],
            dim=0,
        )
        if features.ndim != 2:
            raise ValueError("slice encoder must return [images, features]")
        return features.reshape(batch, slices, -1)

    def forward(self, images: torch.Tensor):
        return self.aggregator(self.encode(images))

    def forward_training(self, images: torch.Tensor):
        if not hasattr(self.aggregator, "forward_training"):
            raise AttributeError("aggregator has no method-specific training forward")
        return self.aggregator.forward_training(self.encode(images))


def semantic_window_views(
    images: torch.Tensor,
    *,
    generator: torch.Generator,
    maximum_rotation_degrees: float = 5.0,
    maximum_translation_fraction: float = 0.05,
    noise_standard_deviation: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create two views without permuting or color-jittering semantic HU windows."""

    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("images must have shape [batch, 3, height, width]")
    if images.shape[0] < 2 or min(images.shape[-2:]) < 16:
        raise ValueError("at least two images of size 16 by 16 are required")
    if not 0.0 <= maximum_translation_fraction <= 0.25:
        raise ValueError("maximum translation fraction must lie in [0, 0.25]")

    def one_view() -> torch.Tensor:
        batch = images.shape[0]
        height, width = images.shape[-2:]
        random = torch.rand((4, batch), device=images.device, generator=generator)
        flip = random[0] < 0.5
        radians = (2.0 * random[1] - 1.0) * maximum_rotation_degrees * (np.pi / 180.0)
        horizontal = torch.round(
            (2.0 * random[2] - 1.0) * maximum_translation_fraction * width
        )
        vertical = torch.round(
            (2.0 * random[3] - 1.0) * maximum_translation_fraction * height
        )
        cosine, sine = torch.cos(radians), torch.sin(radians)
        theta = images.new_zeros((batch, 2, 3))
        theta[:, 0, 0] = cosine
        theta[:, 0, 1] = sine
        theta[:, 1, 0] = -sine
        theta[:, 1, 1] = cosine
        theta[:, 0, 2] = -2.0 * horizontal / width
        theta[:, 1, 2] = -2.0 * vertical / height
        grid = F.affine_grid(theta, images.shape, align_corners=False)
        output = F.grid_sample(
            images,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        output[flip] = torch.flip(output[flip], dims=(-1,))
        noise = torch.randn(
            output.shape,
            dtype=output.dtype,
            device=output.device,
            generator=generator,
        )
        output = (output + noise_standard_deviation * noise).clamp(0.0, 1.0)
        mean = output.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        standard_deviation = output.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
        return (output - mean) / standard_deviation

    return one_view(), one_view()


def nt_xent_loss(
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    temperature: float = 0.2,
) -> torch.Tensor:
    """Symmetric in-batch normalized temperature-scaled cross entropy."""

    if first.shape != second.shape or first.ndim != 2 or first.shape[0] < 2:
        raise ValueError("projection pairs must share shape [batch>=2, features]")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    # Similarity logits and their large negative diagonal mask are deliberately
    # computed in FP32 even under autocast. FP16 contrastive softmax can produce
    # non-finite gradients before GradScaler has an opportunity to recover.
    projections = F.normalize(torch.cat((first, second), dim=0).float(), dim=1)
    logits = projections @ projections.T / temperature
    diagonal = torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(diagonal, torch.finfo(logits.dtype).min)
    batch = first.shape[0]
    positives = (torch.arange(2 * batch, device=logits.device) + batch) % (2 * batch)
    return F.cross_entropy(logits, positives)


def state_dict_sha256(state_dict: OrderedDict[str, torch.Tensor] | dict) -> str:
    """Hash tensor names, types, shapes, and bytes without serialization metadata."""

    digest = hashlib.sha256()
    for name, tensor in sorted(state_dict.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(str(value.dtype).encode("ascii") + b"\0")
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


__all__ = [
    "Layer4TrainableResNet50",
    "PublicImageBagModel",
    "SimCLRRepresentationV1",
    "nt_xent_loss",
    "semantic_window_views",
    "state_dict_sha256",
]
