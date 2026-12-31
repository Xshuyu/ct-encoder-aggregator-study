"""Low-capacity V13 fusion selected from training-only window diagnostics."""

from __future__ import annotations

import torch
from torch import nn

from ..external_baselines.abmil import GatedAttentionMIL


class AnchoredMediastinalMIL(nn.Module):
    """Fixed convex fusion of early-fusion and mediastinal AB-MIL evidence.

    The fusion contains no learned gating parameters. Both branches use the
    same encoder-matched AB-MIL architecture and are trained independently;
    the fixed mediastinal weight is registered as model state for provenance.
    """

    def __init__(self, mediastinal_weight: float = 0.20) -> None:
        super().__init__()
        if not 0.0 < mediastinal_weight < 1.0:
            raise ValueError("mediastinal_weight must be in (0, 1)")
        self.foundation = GatedAttentionMIL()
        self.mediastinal = GatedAttentionMIL()
        self.register_buffer(
            "mediastinal_weight", torch.tensor(float(mediastinal_weight)),
        )

    def load_branch_state_dicts(
        self,
        foundation_state: dict[str, torch.Tensor],
        mediastinal_state: dict[str, torch.Tensor],
    ) -> None:
        self.foundation.load_state_dict(foundation_state, strict=True)
        self.mediastinal.load_state_dict(mediastinal_state, strict=True)

    def forward(self, features: torch.Tensor, return_details: bool = False):
        if features.ndim != 4 or features.shape[2] != 4:
            raise ValueError(
                "Expected [batch, slices, 4 views, features], "
                f"received {tuple(features.shape)}"
            )
        foundation_logits, foundation_attention = self.foundation(features[:, :, 0])
        mediastinal_logits, mediastinal_attention = self.mediastinal(features[:, :, 2])
        weight = self.mediastinal_weight.to(dtype=foundation_logits.dtype)
        logits = (1.0 - weight) * foundation_logits + weight * mediastinal_logits
        if return_details:
            return logits, {
                "foundation_logits": foundation_logits,
                "mediastinal_logits": mediastinal_logits,
                "foundation_attention": foundation_attention,
                "mediastinal_attention": mediastinal_attention,
                "mediastinal_weight": weight,
            }
        return logits

