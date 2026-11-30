"""Small helpers shared by the training and evaluation entry points."""

from __future__ import annotations

from torch import nn


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying module of a (possibly) DDP-wrapped model."""
    return getattr(model, "module", model)


def model_state_dict(model: nn.Module) -> dict:
    """State dict of the underlying module, so checkpoints are wrapper-agnostic."""
    return unwrap_model(model).state_dict()
