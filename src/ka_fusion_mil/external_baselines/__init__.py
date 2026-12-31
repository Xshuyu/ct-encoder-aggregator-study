"""Feature-level external MIL baselines used for auditable comparisons."""

from .abmil import GatedAttentionMIL
from .data import FeatureBagDataset, load_feature_index
from .public_runner import (
    MeanPoolingMIL,
    PUBLIC_METHOD_STATUS,
    build_public_feature_model,
    evaluate_public_feature_model,
    public_training_loss,
    train_public_feature_epoch,
)
from .pinned_public import PinnedDTFDMIL, PinnedTransMIL

__all__ = [
    "FeatureBagDataset",
    "GatedAttentionMIL",
    "MeanPoolingMIL",
    "PUBLIC_METHOD_STATUS",
    "PinnedDTFDMIL",
    "PinnedTransMIL",
    "build_public_feature_model",
    "evaluate_public_feature_model",
    "load_feature_index",
    "public_training_loss",
    "train_public_feature_epoch",
]
