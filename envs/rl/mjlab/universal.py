from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch.nn import functional as F


UNIVERSAL_POLICY_KEY = "universal_policy"
ONE_HOT_ENCODING = "one_hot"


def universal_policy_config(
    environment: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    value = environment.get(UNIVERSAL_POLICY_KEY)
    if not isinstance(value, Mapping) or not bool(value.get("enabled", False)):
        return None
    return value


def universal_asset_ids(environment: Mapping[str, Any]) -> tuple[str, ...]:
    universal = universal_policy_config(environment)
    if universal is None:
        return ()
    asset_ids = universal.get("asset_ids")
    if not isinstance(asset_ids, Sequence) or isinstance(asset_ids, (str, bytes)):
        raise ValueError("universal_policy.asset_ids must be a sequence")
    return tuple(str(asset_id) for asset_id in asset_ids)


def active_shape_index(environment: Mapping[str, Any]) -> int:
    universal = universal_policy_config(environment)
    if universal is None:
        raise ValueError("The environment does not enable a universal policy")
    if universal.get("encoding") != ONE_HOT_ENCODING:
        raise ValueError("Only one_hot universal-policy encoding is supported")
    asset_id = environment.get("asset_id")
    asset_ids = universal_asset_ids(environment)
    try:
        return asset_ids.index(str(asset_id))
    except ValueError as error:
        raise ValueError(
            f"Active asset {asset_id!r} is not in universal_policy.asset_ids"
        ) from error


def encode_shape_condition(
    value: int | Sequence[float] | torch.Tensor,
    *,
    condition_dim: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Encode either a shape index or a validated one-hot vector."""
    if condition_dim < 2:
        raise ValueError("condition_dim must be at least two")
    target = torch.device(device)
    if isinstance(value, int) and not isinstance(value, bool):
        if value < 0 or value >= condition_dim:
            raise ValueError(
                f"Shape index must be in [0, {condition_dim}), got {value}"
            )
        return F.one_hot(
            torch.tensor(value, device=target), num_classes=condition_dim
        ).to(torch.float32)
    vector = torch.as_tensor(value, device=target, dtype=torch.float32)
    if vector.shape != (condition_dim,):
        raise ValueError(
            f"Shape one-hot must have shape ({condition_dim},), "
            f"got {tuple(vector.shape)}"
        )
    if not bool(torch.isfinite(vector).all()):
        raise ValueError("Shape one-hot must contain finite values")
    if not bool(torch.all((vector == 0.0) | (vector == 1.0))):
        raise ValueError("Shape one-hot values must be exactly zero or one")
    if float(vector.sum().item()) != 1.0:
        raise ValueError("Shape one-hot must contain exactly one active entry")
    return vector


def shape_condition(
    environment: Mapping[str, Any],
    *,
    num_envs: int,
    device: torch.device | str,
) -> torch.Tensor | None:
    """Return the stable per-environment one-hot condition, if configured."""
    universal = universal_policy_config(environment)
    if universal is None:
        return None
    asset_ids = universal_asset_ids(environment)
    index = active_shape_index(environment)
    encoded = encode_shape_condition(
        index,
        condition_dim=len(asset_ids),
        device=device,
    )
    return encoded.unsqueeze(0).expand(int(num_envs), -1)


__all__ = [
    "ONE_HOT_ENCODING",
    "UNIVERSAL_POLICY_KEY",
    "active_shape_index",
    "encode_shape_condition",
    "shape_condition",
    "universal_asset_ids",
    "universal_policy_config",
]
