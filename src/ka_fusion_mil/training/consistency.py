"""Axial subbag consistency utilities for optimization V5."""

import torch
import torch.nn.functional as F


def contiguous_subbag_mask(batch_size, num_slices, drop_ratio, device=None):
    """Keep all but one randomly positioned contiguous axial interval."""
    if not 0.0 < drop_ratio < 1.0:
        raise ValueError("drop_ratio must lie strictly between zero and one")
    if num_slices < 3:
        raise ValueError("at least three slices are required")
    drop_count = min(num_slices - 1, max(1, round(num_slices * drop_ratio)))
    starts = torch.randint(0, num_slices - drop_count + 1, (batch_size,), device=device)
    positions = torch.arange(num_slices, device=device).unsqueeze(0)
    dropped = (positions >= starts.unsqueeze(1)) & (
        positions < (starts + drop_count).unsqueeze(1)
    )
    return ~dropped


def axial_subbag_consistency_loss(
    full_logits,
    subbag_logits,
    labels,
    subbag_ce_weight=0.5,
    consistency_weight=0.2,
    temperature=2.0,
):
    """Balanced supervised risk plus symmetric full/subbag consistency."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    full_ce = F.cross_entropy(full_logits, labels)
    subbag_ce = F.cross_entropy(subbag_logits, labels)
    full_prob = F.softmax(full_logits / temperature, dim=-1)
    subbag_prob = F.softmax(subbag_logits / temperature, dim=-1)
    mixture = 0.5 * (full_prob + subbag_prob)
    js = 0.5 * (
        F.kl_div(mixture.log(), full_prob, reduction="batchmean")
        + F.kl_div(mixture.log(), subbag_prob, reduction="batchmean")
    ) * (temperature ** 2)
    total = full_ce + subbag_ce_weight * subbag_ce + consistency_weight * js
    return total, {
        "full_ce": float(full_ce.detach()),
        "subbag_ce": float(subbag_ce.detach()),
        "consistency_js": float(js.detach()),
    }