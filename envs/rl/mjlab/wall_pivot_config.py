from __future__ import annotations

import copy
import math
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field, model_validator


TASK_ID = "Mjlab-Manipulation-WallPivot-Panda"
TASK_CONTRACT_VERSION = "wall_pivot_v1.mjlab"
WANDB_PROJECT = "insertjoco-wall-pivot"
WANDB_TAGS = ("wall_pivot", "mjlab", "rsl_rl", "gpu_native_ppo")
REWARD_COMPONENT_KEYS = (
    "reward_reach",
    "reward_progress",
    "reward_delta_theta",
    "reward_effective_contact",
    "reward_success",
    "reward_force",
    "reward_contact_edge",
    "reward_contact_direction",
    "reward_wall_gap",
    "reward_box_y",
    "reward_action_smoothness",
)
DIAGNOSTIC_METRIC_KEYS = (
    "actual_invalid_envs",
    "batch_emergency_resets",
    "peer_truncations",
    "invalid_non_finite_state",
    "invalid_non_finite_reward",
    "invalid_box_fallen",
)


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class _WallPivotInput(_ConfigModel):
    task_id: str = "wall_pivot"
    asset_id: None = None
    max_episode_steps: int = Field(gt=0, default=900)
    position_action_scale: list[float] = Field(default_factory=lambda: [0.0008, 0.0003, 0.0008])
    position_action_min: list[float] = Field(default_factory=lambda: [-0.15, -0.005, -0.04])
    position_action_max: list[float] = Field(default_factory=lambda: [0.22, 0.005, 0.2])
    position_workspace_min_z: float = 1.0
    rotation_action_scale_deg: float = 0.5
    rotation_action_limit_deg: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    include_object_state: bool = True
    object_position_noise_std: float | list[float] = 0.004
    object_position_noise_clip: float | list[float] | None = 0.012
    object_position_noise_mode: str = "step"
    box_mass_scale: float = Field(gt=0.0, default=0.6)
    box_half_size: list[float] = Field(default_factory=lambda: [0.06, 0.04, 0.11])
    finger_friction: float = 1.2
    finger_contact_solref: list[float] = Field(default_factory=lambda: [0.004, 1.0])
    finger_contact_solimp: list[float] = Field(default_factory=lambda: [0.95, 0.99, 0.001])
    support_friction: float = 0.08
    gripper_kp: float = 2000.0
    gripper_force_limit: float = 100.0
    gripper_max_opening: float = 0.0001
    lock_gripper: bool = True
    initial_distance_range: list[float] = Field(default_factory=lambda: [0.136, 0.162])
    initial_height_offset_range: list[float] = Field(default_factory=lambda: [0.06, 0.07])
    initial_lateral_offset_range: list[float] = Field(default_factory=lambda: [-0.003, 0.003])
    initial_pitch_offset_deg: float = 20.0
    initial_box_angle_range_deg: list[float] = Field(default_factory=lambda: [89.0, 90.0])
    initial_box_yaw_range_deg: list[float] = Field(default_factory=lambda: [-15.0, 15.0])
    initial_box_lateral_offset_range: list[float] = Field(default_factory=lambda: [0.0, 0.0])
    initial_box_wall_gap_range: list[float] = Field(default_factory=lambda: [0.0, 0.01])
    fail_on_hand_box_contact: bool = True
    wall_gap_penalty_weight: float = 6.0
    box_y_penalty_weight: float = 3.0
    box_y_penalty_deadband: float = 0.015
    force_penalty_limit: float = 24.0
    force_penalty_weight: float = 0.14
    action_smoothness_weight: float = 0.0
    reach_reward_weight: float = 3.0
    reach_reward_min_theta_deg: float = 80.0
    progress_discount_factor: float = 1.0
    progress_linear_weight: float = 0.0
    progress_quadratic_weight: float = 0.0
    success_reward: float = 100.0
    contact_edge_margin: float = 0.016
    contact_edge_penalty_weight: float = 0.6
    contact_direction_reward_weight: float = 0.05
    contact_direction_penalty_weight: float = 0.03

    @model_validator(mode="after")
    def _validate_ranges(self) -> "_WallPivotInput":
        for key in (
            "position_action_scale",
            "position_action_min",
            "position_action_max",
            "rotation_action_limit_deg",
            "box_half_size",
            "finger_contact_solimp",
        ):
            value = getattr(self, key)
            if len(value) != 3 or not all(math.isfinite(item) for item in value):
                raise ValueError(f"{key} must contain three finite values")
        for key in (
            "finger_contact_solref",
            "initial_distance_range",
            "initial_height_offset_range",
            "initial_lateral_offset_range",
            "initial_box_angle_range_deg",
            "initial_box_yaw_range_deg",
            "initial_box_lateral_offset_range",
            "initial_box_wall_gap_range",
        ):
            value = getattr(self, key)
            if len(value) != 2 or not all(math.isfinite(item) for item in value):
                raise ValueError(f"{key} must contain two finite values")
            if value[0] > value[1]:
                raise ValueError(f"{key} lower bound must not exceed upper bound")
        if self.object_position_noise_mode not in {"episode", "step"}:
            raise ValueError("object_position_noise_mode must be episode or step")
        if self.task_id != "wall_pivot":
            raise ValueError("wall pivot MJLab config requires task_id=wall_pivot")
        for key in (
            "contact_edge_margin",
            "contact_edge_penalty_weight",
            "contact_direction_reward_weight",
            "contact_direction_penalty_weight",
        ):
            if getattr(self, key) < 0.0:
                raise ValueError(f"{key} must be non-negative")
        return self


POLICY_CONTRACT: dict[str, Any] = {
    "activation": "elu",
    "actor_layers": [512, 128, 64],
    "critic_layers": [512, 128, 64],
    "recurrent": {
        "enabled": True,
        "hidden_size": 1_024,
        "num_layers": 2,
        "layer_norm": True,
    },
    "asymmetric": {
        "enabled": False,
        "critic_state_order": [],
    },
}


def canonical_environment(value: Mapping[str, Any]) -> dict[str, Any]:
    parsed = _WallPivotInput.model_validate(value)
    result = parsed.model_dump()
    result["asset_id"] = None
    return result


def task_config(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "contract_version": TASK_CONTRACT_VERSION,
        "environment": copy.deepcopy(dict(config["environment"])),
        "policy": copy.deepcopy(POLICY_CONTRACT),
    }
