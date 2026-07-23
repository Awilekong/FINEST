from __future__ import annotations

import torch


def squeeze_scalar_feature(values: torch.Tensor, *, name: str) -> torch.Tensor:
    """Remove the final singleton feature axis without hiding shape bugs."""
    if values.ndim == 0 or values.shape[-1] != 1:
        raise RuntimeError(
            f"{name} must have a trailing scalar feature dimension; "
            f"received shape={tuple(values.shape)}"
        )
    return values.squeeze(-1)
