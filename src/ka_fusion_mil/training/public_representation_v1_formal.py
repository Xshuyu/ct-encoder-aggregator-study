"""Frozen real-cache execution engine for public representation V1."""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ka_fusion_mil.data.public_representation_v1_reconciliation import (
    AUDIT_SHA256,
    METADATA_SHA256,
    RECONCILIATION_SHA256,
    ReconciliationError,
    load_reconciled_training_cache,
    sha256_file,
)
from ka_fusion_mil.models import public_representation_v1 as representation_components
from ka_fusion_mil.models.public_representation_v1 import (
    SimCLRRepresentationV1,
    nt_xent_loss,
    semantic_window_views,
    state_dict_sha256,
)
from ka_fusion_mil.utils import set_seed

AMENDMENT_SHA256 = "ac783609a9c3a2c78a9f786fad69a61eaf95ba5e942136cf7a7931791396f3b2"
SEED = 7
SLICES_PER_VOLUME = 55
POSITIONS_PER_VOLUME = 4
INPUT_SIZE = 224
BATCH_SIZE = 128
TEMPERATURE = 0.2
BASE_LEARNING_RATE = 1e-4
MINIMUM_LEARNING_RATE = 1e-6
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 5
MAXIMUM_EPOCHS = 50
PATIENCE = 10


class FormalRepresentationError(RuntimeError):
    """Fail-closed error whose message is safe for aggregate reporting."""


def _require(condition: bool, check: str) -> None:
    if not condition:
        raise FormalRepresentationError(check)


def deterministic_slice_positions(cache_path: Path, epoch: int) -> tuple[int, ...]:
    """Select four distinct rotating positions without exposing cache identity."""

    _require(epoch >= 1, "epoch_number")
    # The cache filename is already a SHA-256 pseudonym. It affects sampling in
    # memory only and is never included in an exported artifact.
    try:
        offset = int(cache_path.stem[:16], 16) % SLICES_PER_VOLUME
    except ValueError as error:
        raise FormalRepresentationError("cache_key_schema") from error
    start = (offset + (epoch - 1) * POSITIONS_PER_VOLUME) % SLICES_PER_VOLUME
    return tuple((start + slot) % SLICES_PER_VOLUME for slot in range(POSITIONS_PER_VOLUME))


class DeterministicVolumeSliceDataset(Dataset):
    """Expose four rotating cached slices from every admitted volume per epoch."""

    def __init__(self, cache_paths: list[Path]):
        _require(bool(cache_paths), "empty_partition")
        self._cache_paths = tuple(cache_paths)
        self._epoch = 1

    def set_epoch(self, epoch: int) -> None:
        _require(epoch >= 1, "epoch_number")
        self._epoch = epoch

    def __len__(self) -> int:
        return len(self._cache_paths) * POSITIONS_PER_VOLUME

    def __getitem__(self, index: int) -> torch.Tensor:
        volume_index, slot = divmod(index, POSITIONS_PER_VOLUME)
        cache_path = self._cache_paths[volume_index]
        position = deterministic_slice_positions(cache_path, self._epoch)[slot]
        try:
            array = np.load(cache_path, mmap_mode="r", allow_pickle=False)
            if array.shape != (SLICES_PER_VOLUME, INPUT_SIZE, INPUT_SIZE, 3):
                raise FormalRepresentationError("cache_array_shape")
            if array.dtype != np.uint8:
                raise FormalRepresentationError("cache_array_dtype")
            image = np.asarray(array[position]).transpose(2, 0, 1).copy()
        except FormalRepresentationError:
            raise
        except Exception as error:
            raise FormalRepresentationError("cache_array_read") from error
        return torch.from_numpy(image)


def learning_rate_for_epoch(epoch: int) -> float:
    _require(1 <= epoch <= MAXIMUM_EPOCHS, "schedule_epoch")
    if epoch <= WARMUP_EPOCHS:
        return BASE_LEARNING_RATE * epoch / WARMUP_EPOCHS
    progress = (epoch - WARMUP_EPOCHS) / (MAXIMUM_EPOCHS - WARMUP_EPOCHS)
    return MINIMUM_LEARNING_RATE + 0.5 * (BASE_LEARNING_RATE - MINIMUM_LEARNING_RATE) * (
        1.0 + math.cos(math.pi * progress)
    )


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _encoder_state_cpu(model: SimCLRRepresentationV1) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict(
        (name, tensor.detach().cpu().contiguous())
        for name, tensor in model.encoder.state_dict().items()
    )


def _mean_epoch_loss(
    *,
    model: SimCLRRepresentationV1,
    loader: DataLoader,
    device: torch.device,
    epoch: int,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
) -> tuple[float, int]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_samples = 0
    skipped_optimizer_steps = 0
    generator = torch.Generator(device=device).manual_seed(
        SEED + (100_000 if training else 200_000) + epoch
    )
    context = torch.enable_grad if training else torch.inference_mode
    with context():
        for images in loader:
            _require(images.shape[0] >= 2, "contrastive_batch_size")
            images = images.to(device, non_blocking=True).float().div_(255.0)
            first, second = semantic_window_views(images, generator=generator)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                _, first_projection = model(first)
                _, second_projection = model(second)
                loss = nt_xent_loss(first_projection, second_projection, temperature=TEMPERATURE)
            _require(bool(torch.isfinite(loss)), "nonfinite_loss")
            if training:
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                current_scale = scaler.get_scale()
                if not bool(torch.isfinite(gradient_norm)):
                    # GradScaler records non-finite gradients during unscale_,
                    # skips this optimizer step, and backs off its scale. This
                    # is the standard recoverable AMP-overflow path.
                    _require(current_scale < previous_scale, "unrecovered_nonfinite_gradient")
                    skipped_optimizer_steps += 1
            count = int(images.shape[0])
            total_loss += float(loss.detach()) * count
            total_samples += count
    _require(total_samples == len(loader.dataset), "epoch_sample_coverage")
    return total_loss / total_samples, skipped_optimizer_steps


def run_formal_public_representation_v1(
    *,
    repository_metadata: str | Path,
    cache_root: str | Path,
    cache_audit: str | Path,
    reconciliation_audit: str | Path,
    amendment: str | Path,
    output_dir: str | Path,
    device_name: str = "cuda:0",
    workers: int = 8,
) -> dict:
    """Execute the result-independent frozen learner and export encoder only."""

    _require(workers >= 0, "worker_count")
    output_path = Path(output_dir).expanduser().resolve()
    _require(not output_path.exists(), "output_directory_not_new")
    amendment_path = Path(amendment).expanduser().resolve()
    _require(sha256_file(amendment_path) == AMENDMENT_SHA256, "amendment_sha256")
    try:
        runtime_entries, aggregate = load_reconciled_training_cache(
            repository_metadata=repository_metadata,
            cache_root=cache_root,
            cache_audit=cache_audit,
            reconciliation_audit=reconciliation_audit,
        )
    except ReconciliationError as error:
        raise FormalRepresentationError(str(error)) from error
    training_paths = [path for partition, path in runtime_entries if partition == "representation_training"]
    selection_paths = [path for partition, path in runtime_entries if partition == "selection"]
    _require(len(training_paths) == aggregate["representation_volume_counts"]["training"], "training_count")
    _require(len(selection_paths) == aggregate["representation_volume_counts"]["selection"], "selection_count")

    device = torch.device(device_name)
    _require(device.type == "cuda", "formal_run_requires_cuda")
    _require(torch.cuda.is_available(), "cuda_unavailable")
    output_path.mkdir(parents=True)
    configuration = {
        "schema_version": 1,
        "protocol": "public-representation-v1",
        "status": "running",
        "repository_metadata_sha256": METADATA_SHA256,
        "cache_completion_audit_sha256": AUDIT_SHA256,
        "reconciliation_audit_sha256": RECONCILIATION_SHA256,
        "representation_amendment_sha256": AMENDMENT_SHA256,
        "formal_engine_sha256": sha256_file(Path(__file__)),
        "model_components_sha256": sha256_file(Path(representation_components.__file__)),
        **aggregate,
        "encoder": "torchvision-resnet50-imagenet1k-v1",
        "input_channels": ["lung", "mediastinal", "bone"],
        "input_size": INPUT_SIZE,
        "slices_per_volume": SLICES_PER_VOLUME,
        "positions_per_volume_per_epoch": POSITIONS_PER_VOLUME,
        "objective": "symmetric-nt-xent",
        "temperature": TEMPERATURE,
        "projection_head": "2048-2048-bn-relu-128",
        "optimizer": "AdamW",
        "learning_rate": BASE_LEARNING_RATE,
        "minimum_learning_rate": MINIMUM_LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "betas": [0.9, 0.999],
        "epsilon": 1e-8,
        "warmup_epochs": WARMUP_EPOCHS,
        "maximum_epochs": MAXIMUM_EPOCHS,
        "patience": PATIENCE,
        "batch_size_slices": BATCH_SIZE,
        "amp": True,
        "amp_overflow_policy": "skip_optimizer_step_and_backoff_scale",
        "similarity_logits_fp32": True,
        "gradient_clip_norm": 1.0,
        "seed": SEED,
        "official_validation_used_for_representation": False,
        "target_task_labels_used": False,
        "public_labels_accessed": False,
        "private_labels_accessed": False,
        "contains_identifiers": False,
        "scientific_result": False,
    }
    _atomic_json(output_path / "RUN_STARTED.json", configuration)

    set_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    training_dataset = DeterministicVolumeSliceDataset(training_paths)
    selection_dataset = DeterministicVolumeSliceDataset(selection_paths)
    loader_options = {
        "batch_size": BATCH_SIZE,
        "num_workers": workers,
        "pin_memory": True,
        "persistent_workers": False,
    }
    training_loader = DataLoader(
        training_dataset,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED + 300_000),
        **loader_options,
    )
    selection_loader = DataLoader(selection_dataset, shuffle=False, **loader_options)
    model = SimCLRRepresentationV1(imagenet_weights=True).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=BASE_LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    torch.cuda.reset_peak_memory_stats(device)
    best_selection = math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    started = time.perf_counter()
    cumulative_skipped_optimizer_steps = 0

    for epoch in range(1, MAXIMUM_EPOCHS + 1):
        learning_rate = learning_rate_for_epoch(epoch)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        training_dataset.set_epoch(epoch)
        selection_dataset.set_epoch(epoch)
        training_loss, skipped_optimizer_steps = _mean_epoch_loss(
            model=model,
            loader=training_loader,
            device=device,
            epoch=epoch,
            optimizer=optimizer,
            scaler=scaler,
        )
        selection_loss, selection_skipped_steps = _mean_epoch_loss(
            model=model,
            loader=selection_loader,
            device=device,
            epoch=epoch,
            optimizer=None,
            scaler=None,
        )
        _require(selection_skipped_steps == 0, "selection_optimizer_step")
        cumulative_skipped_optimizer_steps += skipped_optimizer_steps
        improved = selection_loss < best_selection
        if improved:
            best_selection = selection_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            encoder_state = _encoder_state_cpu(model)
            temporary = output_path / f".encoder_best.tmp-{os.getpid()}.pt"
            torch.save(encoder_state, temporary)
            os.replace(temporary, output_path / "encoder_best.pt")
        else:
            epochs_without_improvement += 1
        progress = {
            "schema_version": 1,
            "status": "running",
            "epoch": epoch,
            "training_mean_nt_xent": training_loss,
            "selection_mean_nt_xent": selection_loss,
            "best_epoch": best_epoch,
            "best_selection_mean_nt_xent": best_selection,
            "epochs_without_improvement": epochs_without_improvement,
            "learning_rate": learning_rate,
            "skipped_optimizer_steps_epoch": skipped_optimizer_steps,
            "skipped_optimizer_steps_cumulative": cumulative_skipped_optimizer_steps,
            "contains_identifiers": False,
            "scientific_result": False,
        }
        _atomic_json(output_path / "PROGRESS.json", progress)
        print(json.dumps(progress, sort_keys=True), flush=True)
        if epochs_without_improvement >= PATIENCE:
            break

    torch.cuda.synchronize(device)
    encoder_state = torch.load(output_path / "encoder_best.pt", map_location="cpu", weights_only=True)
    completion = {
        **configuration,
        "status": "completed",
        "epochs_completed": epoch,
        "stopped_early": epoch < MAXIMUM_EPOCHS,
        "checkpoint_epoch": best_epoch,
        "selection_mean_nt_xent": best_selection,
        "encoder_state_dict_sha256": state_dict_sha256(encoder_state),
        "encoder_weights_file": "encoder_best.pt",
        "projection_head_exported": False,
        "elapsed_seconds": time.perf_counter() - started,
        "device_type": device.type,
        "device_name": torch.cuda.get_device_name(device),
        "peak_allocated_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "skipped_optimizer_steps_cumulative": cumulative_skipped_optimizer_steps,
        "contains_identifiers": False,
        "scientific_result": False,
    }
    _atomic_json(output_path / "COMPLETED.json", completion)
    return completion


__all__ = [
    "DeterministicVolumeSliceDataset",
    "FormalRepresentationError",
    "deterministic_slice_positions",
    "learning_rate_for_epoch",
    "run_formal_public_representation_v1",
]
