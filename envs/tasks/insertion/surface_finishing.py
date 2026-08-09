from __future__ import annotations

from .base import SingleArmInsertionEnv


class IndustrialSurfaceFinishingEnv(SingleArmInsertionEnv):
    """Descriptor for force-controlled sanding of a fixture-held metal panel."""

    ASSET_ID = "industrial_panel_sanding_v1"
    TASK_ID = "surface_finishing"
    TASK_VARIANT = "industrial_panel_sanding_v1"

    def __init__(self, *args, **kwargs):
        asset_id = kwargs.pop("asset_id", self.ASSET_ID)
        if asset_id != self.ASSET_ID:
            raise ValueError(
                f"{self.TASK_ID} requires asset_id={self.ASSET_ID!r}, "
                f"got {asset_id!r}"
            )
        kwargs.setdefault("gripper_hold_width", 0.0)
        kwargs.setdefault("gripper_stiffness", 7500.0)
        kwargs.setdefault("gripper_damping", 250.0)
        kwargs.setdefault("gripper_force_limit", 140.0)
        kwargs.setdefault("physics_profile", "soft_contact")
        kwargs.setdefault("safety_profile", "tail_safe")
        super().__init__(*args, asset_id=asset_id, **kwargs)


__all__ = ["IndustrialSurfaceFinishingEnv"]
