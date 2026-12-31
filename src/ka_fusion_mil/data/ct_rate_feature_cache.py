"""Deterministic frozen-encoder feature cache for CT-RATE experiments."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path

import sys

import numpy as np
import torch

from ka_fusion_mil.data.public_input_views import INPUT_VIEWS, select_window_view
from ka_fusion_mil.models.public_representation_v1 import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    Layer4TrainableResNet50,
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _open_state(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS feature_state ("
        "cache_key TEXT PRIMARY KEY, official_split TEXT NOT NULL, status TEXT NOT NULL, "
        "feature_file TEXT, feature_sha256 TEXT, error_type TEXT)"
    )
    connection.commit()
    return connection


ENCODER_KINDS = (
    "simclr_resnet50",
    "dinov2_vitb14",
    "imagenet_resnet50",
    "raddino_vitb14",
    "dinov3_vitl16",
)

# RAD-DINO's published preprocessor (microsoft/rad-dino, preprocessor_config.json).
RADDINO_MEAN = (0.5307, 0.5307, 0.5307)
RADDINO_STD = (0.2583, 0.2583, 0.2583)


def encoder_normalisation(kind: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Input normalisation each encoder was pretrained with.

    Every kind except RAD-DINO was pretrained under ImageNet statistics, including
    this study's own SimCLR encoder, whose pipeline used them, and DINOv3's
    LVD-1689M release, whose published transform uses them. RAD-DINO publishes
    its own single-channel statistics, and using ImageNet ones would put it off its
    pretraining distribution for a reason unrelated to the comparison.
    """

    if kind not in ENCODER_KINDS:
        raise ValueError(f"unknown encoder kind: {kind}")
    if kind == "raddino_vitb14":
        return RADDINO_MEAN, RADDINO_STD
    return IMAGENET_MEAN, IMAGENET_STD


def _dinov2_architecture(source_root):
    if source_root is None:
        raise ValueError("ViT-B/14 kinds need --encoder-source pointing at the DINOv2 repository")
    source = Path(source_root).expanduser().resolve()
    if not (source / "dinov2" / "__init__.py").is_file():
        raise FileNotFoundError(f"invalid DINOv2 source: {source}")
    sys.path.insert(0, str(source))
    from dinov2.hub.backbones import dinov2_vitb14

    return dinov2_vitb14


def _dinov3_architecture(source_root):
    if source_root is None:
        raise ValueError("dinov3_vitl16 needs --encoder-source pointing at the DINOv3 repository")
    source = Path(source_root).expanduser().resolve()
    if not (source / "dinov3" / "__init__.py").is_file():
        raise FileNotFoundError(f"invalid DINOv3 source: {source}")
    sys.path.insert(0, str(source))
    from dinov3.hub.backbones import dinov3_vitl16

    return dinov3_vitl16


def load_frozen_encoder(kind: str, encoder_path: Path, source_root=None):
    """Return a frozen encoder and the width of the features it emits.

    ``simclr_resnet50`` is this study's own encoder: torchvision's ImageNet-1k V1
    ResNet-50, then fitted with SimCLR on CT-RATE training images.
    ``imagenet_resnet50`` is that same initialisation without the CT step, so the
    pair differs in CT pretraining alone. ``dinov2_vitb14`` is the public DINOv2
    backbone (natural images). ``raddino_vitb14`` is RAD-DINO, the identical
    ViT-B/14 architecture continued on chest radiographs, so the pair differs in
    pretraining domain alone. ``dinov3_vitl16`` is DINOv3 ViT-L/16 (LVD-1689M), a
    current general-purpose encoder; it emits the normalised class token, as the
    DINOv2 kinds do. All five are loaded strictly.
    """

    if kind == "simclr_resnet50":
        encoder = Layer4TrainableResNet50(imagenet_weights=False)
        state = torch.load(encoder_path, map_location="cpu", weights_only=True)
        encoder.network.load_state_dict(state, strict=True)
        return encoder, 2048
    if kind == "imagenet_resnet50":
        encoder = Layer4TrainableResNet50(imagenet_weights=False)
        state = torch.load(encoder_path, map_location="cpu", weights_only=True)
        # torchvision's checkpoint carries the 1000-way classifier; the feature
        # encoder replaces it with an identity, so only fc.* may be left over.
        classifier = {key for key in state if key.startswith("fc.")}
        if classifier != {"fc.weight", "fc.bias"}:
            raise ValueError("not a torchvision ResNet-50 ImageNet checkpoint")
        encoder.network.load_state_dict(
            {key: value for key, value in state.items() if key not in classifier}, strict=True
        )
        return encoder, 2048
    if kind == "dinov2_vitb14":
        dinov2_vitb14 = _dinov2_architecture(source_root)
        encoder = dinov2_vitb14(pretrained=True, weights=str(Path(encoder_path).resolve()))
        return encoder, 768
    if kind == "raddino_vitb14":
        from safetensors.torch import load_file

        dinov2_vitb14 = _dinov2_architecture(source_root)
        encoder = dinov2_vitb14(pretrained=False)
        encoder.load_state_dict(load_file(str(Path(encoder_path).resolve())), strict=True)
        return encoder, 768
    if kind == "dinov3_vitl16":
        dinov3_vitl16 = _dinov3_architecture(source_root)
        # The default configuration is the LVD-1689M one; the satellite release
        # carries an extra norm layer and fails the strict load.
        encoder = dinov3_vitl16(pretrained=False)
        state = torch.load(encoder_path, map_location="cpu", weights_only=True)
        encoder.load_state_dict(state, strict=True)
        return encoder, 1024
    raise ValueError(f"unknown encoder kind: {kind}")


def build_ct_rate_feature_cache(
    *,
    image_cache_root: str | Path,
    encoder_path: str | Path,
    output_root: str | Path,
    input_view: str = "triwindow",
    device_name: str = "cuda:0",
    encoder_batch_size: int = 55,
    continue_on_error: bool = False,
    encoder_kind: str = "simclr_resnet50",
    encoder_source: str | Path | None = None,
) -> dict:
    """Encode each completed 55-slice bag once and resume by cache key."""

    if input_view not in INPUT_VIEWS:
        raise ValueError("unknown input view")
    if encoder_batch_size < 1:
        raise ValueError("encoder_batch_size must be positive")
    image_root = Path(image_cache_root).resolve()
    encoder_path = Path(encoder_path).resolve()
    output = Path(output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "features").mkdir(exist_ok=True)
    source = sqlite3.connect(
        image_root.joinpath("build_state.sqlite3").as_uri() + "?mode=ro", uri=True
    )
    source.execute("PRAGMA query_only=ON")
    try:
        rows = source.execute(
            "SELECT cache_key, split, status, record_json FROM volume_state ORDER BY ordinal"
        ).fetchall()
    finally:
        source.close()
    completed_rows = [row for row in rows if str(row[2]) == "completed"]
    if not completed_rows:
        raise ValueError("image cache contains no completed volumes")

    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("CUDA is required")
    encoder, feature_width = load_frozen_encoder(
        encoder_kind, Path(encoder_path), encoder_source
    )
    encoder = encoder.to(device).eval()
    encoder.requires_grad_(False)
    mean_values, std_values = encoder_normalisation(encoder_kind)
    mean = torch.tensor(mean_values, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std_values, device=device).view(1, 3, 1, 1)
    feature_state = _open_state(output / "feature_state.sqlite3")
    failures = 0
    try:
        for ordinal, (cache_key, official_split, _, record_json) in enumerate(completed_rows):
            key = str(cache_key)
            existing = feature_state.execute(
                "SELECT status FROM feature_state WHERE cache_key=?", (key,)
            ).fetchone()
            if existing is not None and existing[0] == "completed":
                continue
            try:
                record = json.loads(str(record_json))
                expected = f"samples/{key}.npy"
                if record.get("cache_file") != expected:
                    raise ValueError("image cache binding mismatch")
                images = np.load(image_root / expected, mmap_mode="r", allow_pickle=False)
                if images.shape != (55, 224, 224, 3) or images.dtype != np.uint8:
                    raise ValueError("image cache schema mismatch")
                tensor = torch.from_numpy(
                    np.asarray(images).transpose(0, 3, 1, 2).copy()
                ).to(device=device, dtype=torch.float32).div_(255.0)
                tensor = select_window_view(tensor, input_view)
                tensor = (tensor - mean) / std
                outputs = []
                with torch.inference_mode(), torch.amp.autocast("cuda", enabled=True):
                    for chunk in tensor.split(encoder_batch_size):
                        outputs.append(encoder(chunk).float().cpu())
                features = torch.cat(outputs).numpy().astype(np.float16)
                if features.shape != (55, feature_width) or not np.isfinite(features).all():
                    raise ValueError("feature schema mismatch")
                destination = output / "features" / f"{key}.npy"
                temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}.npy")
                np.save(temporary, features, allow_pickle=False)
                os.replace(temporary, destination)
                digest = sha256_file(destination)
                feature_state.execute(
                    "INSERT OR REPLACE INTO feature_state VALUES (?, ?, 'completed', ?, ?, NULL)",
                    (key, str(official_split), f"features/{key}.npy", digest),
                )
                feature_state.commit()
            except Exception as exc:
                failures += 1
                feature_state.execute(
                    "INSERT OR REPLACE INTO feature_state VALUES (?, ?, 'failed', NULL, NULL, ?)",
                    (key, str(official_split), type(exc).__name__),
                )
                feature_state.commit()
                if not continue_on_error:
                    raise
            if (ordinal + 1) % 100 == 0:
                counts = dict(
                    feature_state.execute(
                        "SELECT status, COUNT(*) FROM feature_state GROUP BY status"
                    ).fetchall()
                )
                print(json.dumps({"processed": ordinal + 1, **counts}, sort_keys=True), flush=True)
        counts = dict(
            feature_state.execute(
                "SELECT status, COUNT(*) FROM feature_state GROUP BY status"
            ).fetchall()
        )
    finally:
        feature_state.close()
    expected_count = len(completed_rows)
    audit = {
        "schema_version": 1,
        "protocol": "ct-rate-frozen-encoder-feature-cache",
        "status": "passed" if counts.get("completed", 0) == expected_count and not counts.get("failed", 0) else "failed",
        "input_view": input_view,
        "encoder_kind": encoder_kind,
        "input_normalisation": {"mean": list(mean_values), "std": list(std_values)},
        "feature_shape": [55, feature_width],
        "feature_dtype": "float16",
        "source_completed_volume_count": expected_count,
        "feature_status_counts": counts,
        "encoder_file_sha256": sha256_file(encoder_path),
        "encoder_fitted_during_feature_extraction": False,
        "target_labels_accessed": False,
        "official_validation_used_for_fitting": False,
        "contains_identifiers": False,
    }
    _atomic_json(output / "FEATURE_CACHE_AUDIT.json", audit)
    if audit["status"] != "passed":
        raise RuntimeError(f"feature cache incomplete: {counts}, new failures={failures}")
    return audit


__all__ = [
    "ENCODER_KINDS",
    "build_ct_rate_feature_cache",
    "encoder_normalisation",
    "load_frozen_encoder",
]
