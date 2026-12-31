"""Exponential moving averages for validation-stable model selection."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn


class ModelEMA:
    """Maintain a bias-warmed exponential average of model state."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError("EMA decay must be between zero and one")
        self.decay = float(decay)
        self.updates = 0
        self.model = copy.deepcopy(model).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        self.updates += 1
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        source = model.state_dict()
        for name, averaged in self.model.state_dict().items():
            current = source[name].detach()
            if averaged.is_floating_point():
                averaged.mul_(decay).add_(current, alpha=1.0 - decay)
            else:
                averaged.copy_(current)
        return decay
