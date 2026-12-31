"""Aggregate-only metrics for frozen public chest CT benchmarks."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _expected_calibration_error(
    labels: np.ndarray,
    predictions: np.ndarray,
    confidence: np.ndarray,
    bins: int = 10,
) -> float:
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for index in range(bins):
        lower, upper = boundaries[index], boundaries[index + 1]
        selected = (confidence > lower) & (confidence <= upper)
        if index == 0:
            selected |= confidence == 0.0
        if np.any(selected):
            accuracy = np.mean(predictions[selected] == labels[selected])
            value += np.mean(selected) * abs(
                accuracy - np.mean(confidence[selected])
            )
    return float(value)


def _finite_matrix(values, *, name: str) -> np.ndarray:
    matrix = np.asarray(values)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional array")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains non-finite values")
    return matrix


def evaluate_single_label(
    labels,
    probabilities,
    *,
    num_classes: int,
) -> dict:
    """Return binary or multiclass aggregate metrics without row outputs."""

    if not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError("num_classes must be an integer greater than one")
    probabilities = _finite_matrix(probabilities, name="probabilities").astype(float)
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.shape[0] != probabilities.shape[0]:
        raise ValueError("labels must be one-dimensional and align with probabilities")
    if probabilities.shape[1] != num_classes:
        raise ValueError("probability width does not match num_classes")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must contain integer class indices")
    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError("labels contain an out-of-range class index")
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("probabilities must lie in [0, 1]")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("single-label probability rows must sum to one")
    if set(np.unique(labels).tolist()) != set(range(num_classes)):
        raise ValueError("evaluation labels must contain every configured class")

    predictions = probabilities.argmax(axis=1)
    if num_classes == 2:
        macro_roc_auc = roc_auc_score(labels, probabilities[:, 1])
    else:
        macro_roc_auc = roc_auc_score(
            labels, probabilities, average="macro", multi_class="ovr",
        )
    macro_f1 = f1_score(labels, predictions, average="macro", zero_division=0)
    one_hot = np.eye(num_classes, dtype=float)[labels]
    result = {
        "task_kind": "binary" if num_classes == 2 else "multiclass",
        "sample_count": int(labels.shape[0]),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(
            precision_score(labels, predictions, average="macro", zero_division=0),
        ),
        "macro_recall": float(
            recall_score(labels, predictions, average="macro", zero_division=0),
        ),
        "balanced_accuracy": float(
            recall_score(labels, predictions, average="macro", zero_division=0),
        ),
        "macro_f1": float(macro_f1),
        "macro_roc_auc": float(macro_roc_auc),
        "matthews_correlation_coefficient": float(
            matthews_corrcoef(labels, predictions),
        ),
        "multiclass_brier_score": float(
            np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)),
        ),
        "expected_calibration_error_10_bin": _expected_calibration_error(
            labels, predictions, probabilities.max(axis=1),
        ),
        "checkpoint_score": float((macro_f1 + macro_roc_auc) / 2.0),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=np.arange(num_classes),
        ).astype(int).tolist(),
        "contains_identifiers": False,
    }
    if num_classes == 2:
        result.update(
            {
                "roc_auc": float(macro_roc_auc),
                "average_precision": float(
                    average_precision_score(labels, probabilities[:, 1]),
                ),
                "sensitivity": float(
                    recall_score(labels, predictions, pos_label=1, zero_division=0),
                ),
                "specificity": float(
                    recall_score(labels, predictions, pos_label=0, zero_division=0),
                ),
                "binary_brier_score": float(
                    np.mean((probabilities[:, 1] - labels) ** 2),
                ),
            }
        )
    return result


def evaluate_multilabel(labels, probabilities, *, threshold: float = 0.5) -> dict:
    """Return aggregate multilabel metrics with the frozen 0.5 threshold."""

    labels = _finite_matrix(labels, name="labels")
    probabilities = _finite_matrix(probabilities, name="probabilities").astype(float)
    if labels.shape != probabilities.shape:
        raise ValueError("labels and probabilities must have identical shapes")
    if labels.shape[1] < 2:
        raise ValueError("multilabel tasks require at least two labels")
    if not np.all(np.equal(labels, labels.astype(bool))):
        raise ValueError("multilabel targets must contain only 0/1 values")
    labels = labels.astype(int)
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("probabilities must lie in [0, 1]")
    if threshold != 0.5:
        raise ValueError("the frozen public benchmark threshold is 0.5")
    positives = labels.sum(axis=0)
    if np.any(positives == 0) or np.any(positives == labels.shape[0]):
        raise ValueError("each evaluation label must contain positives and negatives")

    predictions = (probabilities >= threshold).astype(int)
    per_label_auc = [
        float(roc_auc_score(labels[:, index], probabilities[:, index]))
        for index in range(labels.shape[1])
    ]
    per_label_ap = [
        float(average_precision_score(labels[:, index], probabilities[:, index]))
        for index in range(labels.shape[1])
    ]
    macro_roc_auc = float(np.mean(per_label_auc))
    macro_average_precision = float(np.mean(per_label_ap))
    return {
        "task_kind": "multilabel",
        "sample_count": int(labels.shape[0]),
        "num_labels": int(labels.shape[1]),
        "macro_roc_auc": macro_roc_auc,
        "macro_average_precision": macro_average_precision,
        "macro_f1_at_0_5": float(
            f1_score(labels, predictions, average="macro", zero_division=0),
        ),
        "checkpoint_score": float(
            (macro_roc_auc + macro_average_precision) / 2.0
        ),
        "per_label_roc_auc": per_label_auc,
        "per_label_average_precision": per_label_ap,
        "contains_identifiers": False,
    }


def classification_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    task_kind: str,
    pos_weight: torch.Tensor | None = None,
    class_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the task-appropriate loss to a shared ``[batch, classes]`` head."""

    if logits.ndim != 2:
        raise ValueError("logits must have shape [batch, classes]")
    if task_kind in {"binary", "multiclass"}:
        if pos_weight is not None:
            raise ValueError("pos_weight is only valid for multilabel tasks")
        return F.cross_entropy(logits, targets.long(), weight=class_weight)
    if task_kind == "multilabel":
        if class_weight is not None:
            raise ValueError("class_weight is only valid for single-label tasks")
        if targets.shape != logits.shape:
            raise ValueError("multilabel targets must match the logits shape")
        return F.binary_cross_entropy_with_logits(
            logits, targets.to(dtype=logits.dtype), pos_weight=pos_weight,
        )
    raise ValueError(f"unsupported task kind: {task_kind}")


__all__ = [
    "classification_loss",
    "evaluate_multilabel",
    "evaluate_single_label",
]
