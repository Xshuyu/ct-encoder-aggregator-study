"""Pinned upstream TransMIL and DTFD-MIL adapters for public CT feature bags."""

from __future__ import annotations

import hashlib
import importlib
import math
from pathlib import Path
import sys

import torch
from torch import nn


TRANSMIL_REPOSITORY = "https://github.com/ChongQingNoSubway/DGR-MIL.git"
TRANSMIL_COMMIT = "ac6257ffa768f154c52ac8b01e2086e5d3a714bf"
TRANSMIL_SOURCE_SHA256 = (
    "75cc8a192e778be9bc7cf4ccabdae8a9218e792c7a6aa735b374c8d90e6f8aab"
)
DTFD_REPOSITORY = "https://github.com/hrzhang1123/DTFD-MIL.git"
DTFD_COMMIT = "10964f4dcc27c65ce110a0e9a3b9240bff58da8a"
DTFD_NETWORK_SHA256 = (
    "d1052249640d1739543aacdddabec5b34a9669da3d75566e95aefe57af0d404a"
)
DTFD_ATTENTION_SHA256 = (
    "28512c6bbd2fdbfb561074889970acad0f6ccd8b3b62a987cfb3248dc643425f"
)
DTFD_NETWORK_LF_SHA256 = (
    "8a45fad3cdd461fc5826b21d45481001835fd9586182ee139f9000193006c30a"
)
DTFD_ATTENTION_LF_SHA256 = (
    "bcdc596fb8a1eae79575aa373032f1939eaf7998e885c280052d34fb396c1d34"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _require_source(path: Path, expected_sha256: str | tuple[str, ...]) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"pinned upstream source is missing: {path}")
    observed = _sha256_file(path)
    expected = (
        (expected_sha256,) if isinstance(expected_sha256, str) else expected_sha256
    )
    if observed not in expected:
        raise RuntimeError(
            f"pinned upstream source hash mismatch for {path.name}: {observed}"
        )


def _import_from_checkout(module_name: str, checkout: Path, expected_file: Path):
    checkout_text = str(checkout)
    if checkout_text not in sys.path:
        sys.path.insert(0, checkout_text)
    module = importlib.import_module(module_name)
    imported_file = Path(module.__file__).resolve()
    if imported_file != expected_file.resolve():
        raise ImportError(
            f"{module_name} resolved to {imported_file}, expected {expected_file}"
        )
    return module


class PinnedTransMIL(nn.Module):
    """Batch/device-safe wrapper around the pinned upstream TransMIL modules.

    The upstream implementation is instantiated unchanged. Its forward method
    assumes batch size one and calls ``.cuda()`` directly, so this adapter
    applies the same modules in the same order while placing the class token on
    the input device and supporting a patient batch.
    """

    def __init__(
        self,
        upstream_root: str | Path,
        *,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 512,
    ) -> None:
        super().__init__()
        checkout = Path(upstream_root).expanduser().resolve() / "2024_DGR-MIL"
        source = checkout / "models" / "transmil_naive.py"
        _require_source(source, TRANSMIL_SOURCE_SHA256)
        module = _import_from_checkout("models.transmil_naive", checkout, source)
        self.network = module.TransMIL(
            input_size=input_dim, n_classes=num_classes, mDim=hidden_dim,
        )
        self.num_classes = num_classes

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 2:
            features = features.unsqueeze(0)
        if features.ndim != 3:
            raise ValueError("TransMIL expects [batch, instances, features]")
        hidden = self.network._fc1(features.float())
        side = int(math.ceil(math.sqrt(hidden.shape[1])))
        add_length = side * side - hidden.shape[1]
        if add_length:
            hidden = torch.cat((hidden, hidden[:, :add_length]), dim=1)
        class_tokens = self.network.cls_token.to(hidden.device).expand(
            hidden.shape[0], -1, -1,
        )
        hidden = torch.cat((class_tokens, hidden), dim=1)
        hidden = self.network.layer1(hidden)
        hidden = self.network.pos_layer(hidden, side, side)
        hidden = self.network.layer2(hidden)
        hidden = self.network.norm(hidden)[:, 0]
        return self.network._fc2(hidden)


class PinnedDTFDMIL(nn.Module):
    """Pinned four-group DTFD-MIL AFS adapter with its two-tier objective."""

    def __init__(
        self,
        upstream_root: str | Path,
        *,
        input_dim: int,
        num_classes: int,
        groups: int = 4,
        reduced_dim: int = 512,
        attention_dim: int = 128,
        evaluation_permutation_seed: int = 20260809,
    ) -> None:
        super().__init__()
        if groups < 2:
            raise ValueError("DTFD-MIL requires at least two groups")
        checkout = Path(upstream_root).expanduser().resolve() / "2022_DTFD-MIL"
        network_source = checkout / "Model" / "network.py"
        attention_source = checkout / "Model" / "Attention.py"
        _require_source(
            network_source, (DTFD_NETWORK_SHA256, DTFD_NETWORK_LF_SHA256)
        )
        _require_source(
            attention_source, (DTFD_ATTENTION_SHA256, DTFD_ATTENTION_LF_SHA256)
        )
        network = _import_from_checkout("Model.network", checkout, network_source)
        attention = _import_from_checkout("Model.Attention", checkout, attention_source)

        self.dim_reduction = network.DimReduction(
            input_dim, reduced_dim, numLayer_Res=0,
        )
        self.tier1_attention = attention.Attention_Gated(
            L=reduced_dim, D=attention_dim, K=1,
        )
        self.tier1_classifier = network.Classifier_1fc(
            reduced_dim, num_classes, droprate=0.0,
        )
        self.tier2_classifier = attention.Attention_with_Classifier(
            L=reduced_dim,
            D=attention_dim,
            K=1,
            num_cls=num_classes,
            droprate=0.0,
        )
        self.groups = groups
        self.num_classes = num_classes
        self.evaluation_permutation_seed = evaluation_permutation_seed

    def _fixed_permutation(self, count: int, device: torch.device) -> torch.Tensor:
        generator = torch.Generator().manual_seed(
            self.evaluation_permutation_seed + count * 1_000_003,
        )
        return torch.randperm(count, generator=generator).to(device)

    def forward_one(
        self,
        features: torch.Tensor,
        *,
        randomize_groups: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 2:
            raise ValueError("one DTFD-MIL bag must have shape [instances, features]")
        if features.shape[0] < self.groups:
            raise ValueError("DTFD-MIL bag has fewer instances than groups")
        permutation = (
            torch.randperm(features.shape[0], device=features.device)
            if randomize_groups
            else self._fixed_permutation(features.shape[0], features.device)
        )
        pseudo_features = []
        tier1_logits = []
        for indices in torch.tensor_split(permutation, self.groups):
            reduced = self.dim_reduction(features.index_select(0, indices))
            weights = self.tier1_attention(reduced).squeeze(0)
            pooled = torch.sum(reduced * weights.unsqueeze(1), dim=0, keepdim=True)
            tier1_logits.append(self.tier1_classifier(pooled))
            # The upstream AFS tier-2 optimizer does not update tier-1 modules.
            pseudo_features.append(pooled.detach())
        final_logits = self.tier2_classifier(torch.cat(pseudo_features, dim=0))
        return final_logits.squeeze(0), torch.cat(tier1_logits, dim=0)

    def forward_training(
        self, features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        if features.ndim == 2:
            features = features.unsqueeze(0)
        final, tier1 = zip(*(
            self.forward_one(bag, randomize_groups=True) for bag in features
        ))
        return torch.stack(final), torch.cat(tier1), self.groups

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 2:
            features = features.unsqueeze(0)
        if features.ndim != 3:
            raise ValueError("DTFD-MIL expects [batch, instances, features]")
        final = [
            self.forward_one(bag, randomize_groups=False)[0] for bag in features
        ]
        return torch.stack(final)


__all__ = [
    "DTFD_ATTENTION_SHA256",
    "DTFD_ATTENTION_LF_SHA256",
    "DTFD_COMMIT",
    "DTFD_NETWORK_SHA256",
    "DTFD_NETWORK_LF_SHA256",
    "DTFD_REPOSITORY",
    "PinnedDTFDMIL",
    "PinnedTransMIL",
    "TRANSMIL_COMMIT",
    "TRANSMIL_REPOSITORY",
    "TRANSMIL_SOURCE_SHA256",
]
