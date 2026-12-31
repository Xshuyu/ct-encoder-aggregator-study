"""Semantic CT-window controls for revised public image-bag experiments."""

from __future__ import annotations

import torch


WINDOW_CHANNELS = {"lung": 0, "mediastinal": 1, "bone": 2}
INPUT_VIEWS = ("triwindow", "lung", "mediastinal", "bone")


def select_window_view(images: torch.Tensor, view: str) -> torch.Tensor:
    """Return pseudo-RGB input for a frozen semantic-window control.

    ``images`` may be ``[..., 3, H, W]``.  A single-window control replicates
    its semantic channel three times so the encoder architecture and parameter
    count remain unchanged.
    """

    if view not in INPUT_VIEWS:
        raise ValueError(f"unknown input view: {view}")
    if images.ndim < 3 or images.shape[-3] != 3:
        raise ValueError("images must have a three-channel dimension at axis -3")
    if view == "triwindow":
        return images
    channel = images.select(-3, WINDOW_CHANNELS[view]).unsqueeze(-3)
    return channel.expand(*channel.shape[:-3], 3, *channel.shape[-2:])


__all__ = ["INPUT_VIEWS", "WINDOW_CHANNELS", "select_window_view"]
