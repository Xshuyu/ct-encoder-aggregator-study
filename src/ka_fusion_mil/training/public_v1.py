"""Prospective V1 public-benchmark training and validation-access guards."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ka_fusion_mil.external_baselines.public_runner import (
    evaluate_public_feature_model,
    public_training_loss,
)


PUBLIC_V1_PROTOCOL = "public-benchmark-v1"
PUBLIC_V1_SEEDS = (7, 42, 2025)
PUBLIC_V1_EPOCH_CAP = 120
PUBLIC_V1_PATIENCE = 25
PUBLIC_V1_EFFECTIVE_BATCH = 4
PUBLIC_V1_DATASETS = {
    "cov19_ct_db": ("binary", 2),
    "covid_ct_md": ("multiclass", 3),
    "ct_rate": ("multilabel", 18),
}


def _json_dump(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8",
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


@dataclass
class EarliestBestCheckpoint:
    """Maximize the frozen score; an exact tie keeps the earliest epoch."""

    patience: int = PUBLIC_V1_PATIENCE
    best_score: float = -math.inf
    best_epoch: int | None = None
    stale_epochs: int = 0

    def consider(self, epoch: int, score: float) -> bool:
        if epoch < 1 or not math.isfinite(score):
            raise ValueError("epoch and checkpoint score must be finite and valid")
        if score > self.best_score:
            self.best_score = float(score)
            self.best_epoch = epoch
            self.stale_epochs = 0
            return True
        self.stale_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.stale_epochs >= self.patience

    def aggregate_state(self) -> dict:
        return {
            "best_epoch": self.best_epoch,
            "best_score": self.best_score,
            "stale_epochs": self.stale_epochs,
            "patience": self.patience,
            "exact_tie_rule": "retain_earliest_epoch",
            "contains_identifiers": False,
        }


def validate_formal_v1_policy(
    *,
    seed: int,
    epoch_cap: int,
    patience: int,
    effective_batch_size: int,
    micro_batch_size: int,
) -> None:
    """Reject command-line drift from the prospectively frozen V1 policy."""

    if seed not in PUBLIC_V1_SEEDS:
        raise ValueError(f"formal V1 seed must be one of {PUBLIC_V1_SEEDS}")
    if epoch_cap != PUBLIC_V1_EPOCH_CAP:
        raise ValueError(f"formal V1 epoch cap must be {PUBLIC_V1_EPOCH_CAP}")
    if patience != PUBLIC_V1_PATIENCE:
        raise ValueError(f"formal V1 patience must be {PUBLIC_V1_PATIENCE}")
    if effective_batch_size != PUBLIC_V1_EFFECTIVE_BATCH:
        raise ValueError(
            f"formal V1 effective batch must be {PUBLIC_V1_EFFECTIVE_BATCH}"
        )
    if micro_batch_size not in (1, 2, 4):
        raise ValueError("micro batch must be 1, 2, or 4")
    if effective_batch_size % micro_batch_size:
        raise ValueError("micro batch must divide the effective batch exactly")


def train_public_v1_epoch(
    model: nn.Module,
    loader: Iterable,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    task_kind: str,
    num_classes: int,
    effective_batch_size: int = PUBLIC_V1_EFFECTIVE_BATCH,
    gradient_clip_norm: float = 5.0,
) -> dict:
    """Train with patient-count-aware accumulation to effective batch four."""

    if effective_batch_size < 1:
        raise ValueError("effective batch size must be positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accumulated_patients = 0
    sample_count = 0
    optimizer_steps = 0
    loss_sum = 0.0

    def apply_step(patient_count: int) -> None:
        nonlocal optimizer_steps
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(patient_count)
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_steps += 1

    for batch in loader:
        if not isinstance(batch, (tuple, list)) or len(batch) < 2:
            raise ValueError("V1 batch must contain features and targets")
        features = batch[0].to(device)
        targets = batch[1].to(device)
        batch_size = int(features.shape[0])
        if batch_size > effective_batch_size:
            raise ValueError("micro batch exceeds the frozen effective batch")
        if accumulated_patients + batch_size > effective_batch_size:
            raise ValueError("micro batches do not align to effective batch four")
        loss = public_training_loss(
            model,
            features,
            targets,
            task_kind=task_kind,
            num_classes=num_classes,
        )
        (loss * batch_size).backward()
        loss_sum += float(loss.detach()) * batch_size
        sample_count += batch_size
        accumulated_patients += batch_size
        if accumulated_patients == effective_batch_size:
            apply_step(accumulated_patients)
            accumulated_patients = 0

    if sample_count == 0:
        raise ValueError("V1 training loader is empty")
    if accumulated_patients:
        apply_step(accumulated_patients)
    return {
        "mean_loss": loss_sum / sample_count,
        "sample_count": sample_count,
        "optimizer_steps": optimizer_steps,
        "effective_batch_size": effective_batch_size,
        "contains_identifiers": False,
    }


def prepare_v1_output_directory(output_dir: str | Path, run_metadata: dict) -> Path:
    """Create a new run directory and refuse every overwrite or resume ambiguity."""

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    _json_dump(output / "RUN_STARTED.json", {
        **run_metadata,
        "protocol": PUBLIC_V1_PROTOCOL,
        "contains_identifiers": False,
    })
    return output


def fit_public_v1_development(
    model: nn.Module,
    train_loader: Iterable,
    development_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    *,
    output_dir: str | Path,
    device: torch.device,
    task_kind: str,
    num_classes: int,
    epochs: int,
    patience: int,
    effective_batch_size: int = PUBLIC_V1_EFFECTIVE_BATCH,
) -> dict:
    """Fit and select on development only; no official validation loader exists here."""

    if epochs < 1 or epochs > PUBLIC_V1_EPOCH_CAP:
        raise ValueError(f"epochs must lie in [1, {PUBLIC_V1_EPOCH_CAP}]")
    output = Path(output_dir).expanduser().resolve()
    if not (output / "RUN_STARTED.json").is_file():
        raise RuntimeError("V1 output directory was not initialized by its guard")
    checkpoint = output / "best_development_checkpoint.pt"
    selector = EarliestBestCheckpoint(patience=patience)
    history = []
    for epoch in range(1, epochs + 1):
        training = train_public_v1_epoch(
            model,
            train_loader,
            optimizer,
            device=device,
            task_kind=task_kind,
            num_classes=num_classes,
            effective_batch_size=effective_batch_size,
        )
        metrics = evaluate_public_feature_model(
            model,
            development_loader,
            device=device,
            task_kind=task_kind,
            num_classes=num_classes,
        )
        score = float(metrics["checkpoint_score"])
        improved = selector.consider(epoch, score)
        if improved:
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(model.state_dict(), temporary)
            temporary.replace(checkpoint)
        history.append({
            "epoch": epoch,
            "training": training,
            "development_metrics": metrics,
            "selected": improved,
        })
        if selector.should_stop:
            break
    if not checkpoint.is_file():
        raise RuntimeError("development fitting produced no checkpoint")
    _json_dump(output / "development_history.json", {
        "epochs": history,
        "selection": selector.aggregate_state(),
        "official_validation_accessed": False,
        "contains_identifiers": False,
    })
    summary = {
        **selector.aggregate_state(),
        "epochs_completed": len(history),
        "checkpoint_sha256": _sha256_file(checkpoint),
        "official_validation_accessed": False,
        "contains_identifiers": False,
    }
    _json_dump(output / "DEVELOPMENT_COMPLETED.json", summary)
    return summary


def validate_official_validation_authorization(
    authorization_path: str | Path,
    *,
    dataset_name: str,
) -> dict:
    """Validate the frozen-spec authorization without opening validation data."""

    path = Path(authorization_path).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    required_true = (
        "dataset_intake_complete",
        "final_model_spec_frozen",
        "official_validation_authorized",
    )
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported official-validation authorization schema")
    if payload.get("protocol") != PUBLIC_V1_PROTOCOL:
        raise ValueError("authorization protocol mismatch")
    if payload.get("dataset_name") != dataset_name:
        raise ValueError("authorization dataset mismatch")
    if any(payload.get(field) is not True for field in required_true):
        raise PermissionError("official validation prerequisites are incomplete")
    for field in ("dataset_intake_sha256", "final_model_spec_sha256"):
        if not _is_sha256(payload.get(field)):
            raise ValueError(f"authorization has invalid {field}")
    return {
        "authorization_sha256": _sha256_file(path),
        "dataset_name": dataset_name,
        "contains_identifiers": False,
    }


def evaluate_official_validation_once(
    model: nn.Module,
    loader_factory: Callable[[], Iterable],
    *,
    authorization_path: str | Path,
    output_dir: str | Path,
    dataset_name: str,
    run_signature: str,
    device: torch.device,
    task_kind: str,
    num_classes: int,
) -> dict:
    """Claim one-time access before constructing the official validation loader."""

    if not _is_sha256(run_signature):
        raise ValueError("run signature must be a SHA-256 digest")
    output = Path(output_dir).expanduser().resolve()
    if not (output / "DEVELOPMENT_COMPLETED.json").is_file():
        raise PermissionError("development fitting must complete before validation")
    authorization = validate_official_validation_authorization(
        authorization_path, dataset_name=dataset_name,
    )
    started = output / "OFFICIAL_VALIDATION_STARTED.json"
    with started.open("x", encoding="utf-8") as handle:
        json.dump({
            **authorization,
            "protocol": PUBLIC_V1_PROTOCOL,
            "run_signature": run_signature,
            "contains_identifiers": False,
        }, handle, indent=2, sort_keys=True)
    # The loader is intentionally created only after the exclusive claim exists.
    loader = loader_factory()
    metrics = evaluate_public_feature_model(
        model,
        loader,
        device=device,
        task_kind=task_kind,
        num_classes=num_classes,
    )
    _json_dump(output / "OFFICIAL_VALIDATION_COMPLETED.json", {
        "metrics": metrics,
        "run_signature": run_signature,
        "authorization_sha256": authorization["authorization_sha256"],
        "contains_identifiers": False,
    })
    return metrics


__all__ = [
    "EarliestBestCheckpoint",
    "PUBLIC_V1_DATASETS",
    "PUBLIC_V1_EFFECTIVE_BATCH",
    "PUBLIC_V1_EPOCH_CAP",
    "PUBLIC_V1_PATIENCE",
    "PUBLIC_V1_PROTOCOL",
    "PUBLIC_V1_SEEDS",
    "evaluate_official_validation_once",
    "fit_public_v1_development",
    "prepare_v1_output_directory",
    "train_public_v1_epoch",
    "validate_formal_v1_policy",
    "validate_official_validation_authorization",
]
