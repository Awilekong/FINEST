"""Backend-neutral configuration schema for insertion environments."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from envs.tasks.insertion.contract import INSERTION_CONTRACT_V1

class ConfigModel(BaseModel):
    """Mutable strict schema shared by all RL-facing configuration models."""

    model_config = ConfigDict(extra="forbid", validate_default=True)


def _zeros3() -> list[float]:
    return [0.0, 0.0, 0.0]


def _zeros6() -> list[float]:
    return [0.0] * 6


CRITIC_STATE_FIELDS = INSERTION_CONTRACT_V1.critic_state_order


class NoiseFieldConfig(ConfigModel):
    enabled: bool = False
    episode_bias_std: list[float] = Field(default_factory=_zeros3)
    step_noise_std: list[float] = Field(default_factory=_zeros3)


class ObservationNoiseConfig(ConfigModel):
    enabled: bool = True
    socket_position: NoiseFieldConfig = Field(default_factory=NoiseFieldConfig)
    fingertip_position: NoiseFieldConfig = Field(default_factory=NoiseFieldConfig)
    fingertip_orientation: NoiseFieldConfig = Field(default_factory=NoiseFieldConfig)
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


class TacInsertObservationConfig(ConfigModel):
    relative_quaternion_enabled: bool = False


class ForceLimitRewardConfig(ConfigModel):
    enabled: bool = True
    threshold_n: float = 30.0
    excess_squared_scale: float = 0.01


class YawAlignmentRewardConfig(ConfigModel):
    enabled: bool = False
    mode: str = "gaussian_local"
    scale: float = 0.5
    sigma_deg: float = 10.0
    xy_gate_sigma_m: float = 0.005
    coef: list[float] = Field(default_factory=lambda: [50.0, 2.0])
    z_gate_enabled: bool = False
    z_gate_threshold_deg: float = 5.0
    milestone_gate_enabled: bool = False
    milestone_threshold_deg: float = 3.0
    axial_gate_start_m: float = 0.002
    axial_gate_full_depth_m: float = 0.004


class TacInsertRewardConfig(ConfigModel):
    enabled: bool = True
    xy_dist_coef: list[float] = Field(default_factory=lambda: [50.0, 2.0])
    xy_dist_scale: float = 2.0
    z_dist_coef: list[float] = Field(default_factory=lambda: [20.0, 4.0])
    z_dist_scale: float = 2.5
    z_gate_sharpness: float = 100.0
    action_penalty_scale: float = 0.3
    action_gradient_penalty_scale: float = 0.6
    engage_half_fraction: float = 0.55
    engage_fraction: float = 0.90
    success_fraction: float = 0.04
    milestone_xy_threshold_m: float = 0.0025
    engage_half_scale: float = 1.0
    engage_scale: float = 1.0
    success_scale: float = 1.0
    force_limit: ForceLimitRewardConfig = Field(default_factory=ForceLimitRewardConfig)
    yaw_alignment: YawAlignmentRewardConfig = Field(
        default_factory=YawAlignmentRewardConfig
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
    tacinsert_observation: TacInsertObservationConfig = Field(
        default_factory=TacInsertObservationConfig
    )
    reward: RewardConfig = Field(default_factory=RewardConfig)


__all__ = [
    "CRITIC_STATE_FIELDS",
    "ConfigModel",
    "EnvironmentConfig",
]
