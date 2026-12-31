"""Aggregate engineering profiles for synthetic public-benchmark inputs."""

from __future__ import annotations

import time

import torch
from torch import nn

from ka_fusion_mil.evaluation.public_benchmark import classification_loss


def _extract_logits(output, *, expected_classes: int) -> torch.Tensor:
    logits = output[0] if isinstance(output, (tuple, list)) else output
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
        raise ValueError("model output must contain logits shaped [batch, classes]")
    if logits.shape[1] != expected_classes or not torch.isfinite(logits).all():
        raise ValueError("model logits do not match the configured finite output")
    return logits


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return exact total and trainable scalar parameter counts."""

    return {
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters()
            if parameter.requires_grad
        ),
    }


def profile_synthetic_training_step(
    model: nn.Module,
    *,
    device: torch.device,
    input_shape: tuple[int, int, int],
    task_kind: str,
    num_classes: int,
    warmup_steps: int = 2,
    measured_steps: int = 5,
) -> dict:
    """Measure a synthetic forward/backward step without reporting task results."""

    if len(input_shape) != 3 or any(size < 1 for size in input_shape):
        raise ValueError("input_shape must be positive [batch, instances, features]")
    if warmup_steps < 0 or measured_steps < 1:
        raise ValueError("profiling step counts are invalid")
    model = model.to(device)
    features = torch.randn(*input_shape, device=device)
    if task_kind == "multilabel":
        targets = torch.randint(
            0, 2, (input_shape[0], num_classes), device=device,
        ).float()
    else:
        targets = torch.arange(input_shape[0], device=device) % num_classes

    def step() -> None:
        model.zero_grad(set_to_none=True)
        if hasattr(model, "forward_training"):
            logits, auxiliary_logits, repeats = model.forward_training(features)
            repeated_targets = targets.repeat_interleave(repeats, dim=0)
            loss = classification_loss(logits, targets, task_kind=task_kind)
            loss = loss + classification_loss(
                auxiliary_logits, repeated_targets, task_kind=task_kind,
            )
        else:
            logits = _extract_logits(model(features), expected_classes=num_classes)
            loss = classification_loss(logits, targets, task_kind=task_kind)
        loss.backward()

    for _ in range(warmup_steps):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for _ in range(measured_steps):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started

    result = {
        **count_parameters(model),
        "input_shape": list(input_shape),
        "output_classes": num_classes,
        "mean_training_step_ms": elapsed * 1000.0 / measured_steps,
        "warmup_steps": warmup_steps,
        "measured_steps": measured_steps,
        "device_type": device.type,
        "synthetic_only": True,
        "contains_identifiers": False,
    }
    if device.type == "cuda":
        result["peak_allocated_memory_bytes"] = int(
            torch.cuda.max_memory_allocated(device)
        )
        result["device_name"] = torch.cuda.get_device_name(device)
    return result


__all__ = ["count_parameters", "profile_synthetic_training_step"]
