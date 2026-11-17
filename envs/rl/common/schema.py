"""Backend-neutral configuration schema for insertion environments."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from envs.tasks.insertion.contract import INSERTION_CONTRACT_V2


class ConfigModel(BaseModel):
    """Mutable strict schema shared by all RL-facing configuration models."""

    model_config = ConfigDict(extra="forbid", validate_default=True)


def _zeros3() -> list[float]:
    return [0.0, 0.0, 0.0]


def _zeros6() -> list[float]:
    return [0.0] * 6


CRITIC_STATE_FIELDS = INSERTION_CONTRACT_V2.critic_state_order


class NoiseFieldConfig(ConfigModel):
    enabled: bool = False
    episode_bias_std: list[float] = Field(default_factory=_zeros3)
    step_noise_std: list[float] = Field(default_factory=_zeros3)


class ObservationNoiseConfig(ConfigModel):
    enabled: bool = True
    socket_position: NoiseFieldConfig = Field(default_factory=NoiseFieldConfig)
    fingertip_position: NoiseFieldConfig = Field(default_factory=NoiseFieldConfig)
    fingertip_orientation: NoiseFieldConfig = Field(default_factory=NoiseFieldConfig)
    relative_yaw: NoiseFieldConfig = Field(
        default_factory=lambda: NoiseFieldConfig(
            enabled=True,
            episode_bias_std=[0.08726646259971647],
            step_noise_std=[0.0],
        )
    )
    linear_velocity: NoiseFieldConfig = Field(default_factory=NoiseFieldConfig)
    angular_velocity: NoiseFieldConfig = Field(default_factory=NoiseFieldConfig)
    previous_action: NoiseFieldConfig = Field(
        default_factory=lambda: NoiseFieldConfig(
            episode_bias_std=[0.0] * 6,
            step_noise_std=[0.0] * 6,
        )
    )
    wrist_wrench: NoiseFieldConfig = Field(
        default_factory=lambda: NoiseFieldConfig(
            enabled=True,
            episode_bias_std=_zeros6(),
            step_noise_std=[0.1, 0.1, 0.1, 0.01, 0.01, 0.01],
        )
    )


class WristWrenchConfig(ConfigModel):
    actor_observation_enabled: bool = True
    critic_state_enabled: bool = True
    tare_enabled: bool = True
    ema_alpha: float = 0.25


class PhaseObservationConfig(ConfigModel):
    phase_source: str = "peg"


class ForceLimitRewardConfig(ConfigModel):
    enabled: bool = True
    threshold_n: float = 30.0
    excess_squared_scale: float = 0.01


class OrientationRewardConfig(ConfigModel):
    enabled: bool = False
    mode: Literal[
        "none",
        "gear_local_phase",
        "squashed_phase_error",
    ] = "none"
    scale: float = Field(default=0.0, ge=0.0)
    dist_coef: list[float] = Field(default_factory=lambda: [50.0, 2.0])
    normalize_by_asset_tolerance: bool = False
    xy_gate_sharpness: float = Field(default=100.0, ge=0.0)
    axial_gate_start_m: float = Field(default=0.002, ge=0.0)
    axial_gate_full_depth_m: float = Field(default=0.004, ge=0.0)
    entry_gate_enabled: bool = False
    entry_gate_start_height_m: float = Field(default=0.005, ge=0.0)
    entry_gate_full_height_m: float = Field(default=0.001, ge=0.0)

    @model_validator(mode="after")
    def _consistent_mode(self) -> OrientationRewardConfig:
        if self.enabled == (self.mode == "none"):
            raise ValueError("enabled and mode are inconsistent")
        if len(self.dist_coef) != 2 or any(value <= 0.0 for value in self.dist_coef):
            raise ValueError("dist_coef must contain two positive values")
        if (
            self.entry_gate_enabled
            and self.entry_gate_full_height_m
            >= self.entry_gate_start_height_m
        ):
            raise ValueError(
                "entry_gate_full_height_m must be smaller than "
                "entry_gate_start_height_m"
            )
        return self


class PhaseGatingRewardConfig(ConfigModel):
    mode: Literal["periodic_smooth", "threshold"] = "periodic_smooth"
    z_gate_enabled: bool = True
    z_gate_periodic_sharpness: float = Field(default=1.0, ge=0.0)
    z_gate_threshold_deg: float = Field(default=5.0, ge=0.0)
    milestone_gate_enabled: bool = True
    milestone_gate_mode: Literal["threshold", "asset_tolerance"] = (
        "asset_tolerance"
    )
    milestone_threshold_deg: float = Field(default=3.0, ge=0.0)


class TacInsertRewardConfig(ConfigModel):
    enabled: bool = True
    xy_dist_coef: list[float] = Field(default_factory=lambda: [50.0, 2.0])
    xy_dist_scale: float = 2.0
    xy_progress_scale: float = 0.0
    z_dist_coef: list[float] = Field(default_factory=lambda: [20.0, 4.0])
    z_dist_scale: float = 2.5
    z_gate_sharpness: float = 100.0
    z_progress_scale: float = 0.0
    action_penalty_scale: float = 0.3
    action_gradient_penalty_scale: float = 0.6
    engage_half_fraction: float = 0.55
    engage_fraction: float = 0.90
    success_fraction: float = 0.04
    milestone_xy_threshold_m: float = 0.0025
    engage_half_scale: float = 1.0
    engage_scale: float = 1.0
    success_scale: float = 1.0
    strict_success_reward_enabled: bool = False
    force_limit: ForceLimitRewardConfig = Field(default_factory=ForceLimitRewardConfig)
    orientation: OrientationRewardConfig = Field(
        default_factory=OrientationRewardConfig
    )
    phase_gating: PhaseGatingRewardConfig = Field(
        default_factory=PhaseGatingRewardConfig
    )


class RewardConfig(ConfigModel):
    tacinsert: TacInsertRewardConfig = Field(default_factory=TacInsertRewardConfig)


class UniformRangeConfig(ConfigModel):
    enabled: bool = True
    low: list[float] = Field(default_factory=_zeros3)
    high: list[float] = Field(default_factory=_zeros3)


class ScalarRangeConfig(ConfigModel):
    enabled: bool = True
    low: float = 0.0
    high: float = 0.0


class ResetRandomizationConfig(ConfigModel):
    table_height: ScalarRangeConfig = Field(default_factory=ScalarRangeConfig)
    socket_position: UniformRangeConfig = Field(default_factory=UniformRangeConfig)
    socket_yaw: ScalarRangeConfig = Field(default_factory=ScalarRangeConfig)
    hand_position: UniformRangeConfig = Field(default_factory=UniformRangeConfig)
    hand_yaw: ScalarRangeConfig = Field(default_factory=ScalarRangeConfig)
    held_peg_position: UniformRangeConfig = Field(default_factory=UniformRangeConfig)


class VisualRandomizationConfig(ConfigModel):
    enabled: bool = False


class DynamicsRandomizationConfig(ConfigModel):
    enabled: bool = False
    mass_scale_range: list[float] = Field(default_factory=lambda: [0.75, 1.25])


class RandomizationConfig(ConfigModel):
    reset: ResetRandomizationConfig = Field(default_factory=ResetRandomizationConfig)
    visual: VisualRandomizationConfig = Field(default_factory=VisualRandomizationConfig)
    dynamics: DynamicsRandomizationConfig = Field(
        default_factory=DynamicsRandomizationConfig
    )


class EnvironmentConfig(ConfigModel):
    robot_id: Literal["panda", "flexiv_rizon4s_grav"] = "panda"
    task_id: str = "regular_insert"
    asset_id: str | None = None
    cameras: list[str] = Field(default_factory=lambda: ["front"])
    controller_mode: str = "mujoco_opspace"
    controller_preset: str = "current"
    gripper_hold_width: float = 0.0
    gripper_stiffness: float = 7500.0
    gripper_damping: float = 173.0
    gripper_force_limit: float = 40.0
    physics_profile: str = "current"
    safety_profile: str = "current"
    held_peg_mass: float | None = None
    randomization: RandomizationConfig = Field(default_factory=RandomizationConfig)
    observation_noise: ObservationNoiseConfig = Field(
        default_factory=ObservationNoiseConfig
    )
    wrist_wrench: WristWrenchConfig = Field(default_factory=WristWrenchConfig)
    phase_observation: PhaseObservationConfig = Field(
        default_factory=PhaseObservationConfig
    )
    reward: RewardConfig = Field(default_factory=RewardConfig)


__all__ = [
    "CRITIC_STATE_FIELDS",
    "ConfigModel",
    "EnvironmentConfig",
]
