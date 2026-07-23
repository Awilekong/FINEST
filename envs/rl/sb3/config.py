from __future__ import annotations

from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, Field

from envs.assets import load_insert_asset


CONFIG_DIR = (
    Path(__file__).resolve().parents[3]
    / "task_config"
    / "single_arm_insert"
    / "sb3"
    / "default"
)


class ConfigModel(BaseModel):
    """Mutable, strict schema shared by Hydra-facing configuration models."""

    model_config = ConfigDict(extra="forbid", validate_default=True)


def _zeros3() -> list[float]:
    return [0.0, 0.0, 0.0]


def _zeros6() -> list[float]:
    return [0.0] * 6


CRITIC_STATE_FIELDS = (
    "fingertip_pos",
    "fingertip_pos_rel_fixed",
    "fingertip_quat",
    "fingertip_quat_rel_fixed",
    "ee_linvel",
    "ee_angvel",
    "wrist_wrench",
    "joint_pos",
    "held_pos",
    "held_pos_rel_fixed",
    "held_quat",
    "fixed_pos",
    "fixed_quat",
    "task_prop_gains",
    "ema_factor",
    "pos_threshold",
    "rot_threshold",
    "held_peg_mass",
    "socket_mass",
    "previous_action",
)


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
    yaw_alignment: YawAlignmentRewardConfig = Field(default_factory=YawAlignmentRewardConfig)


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
    dynamics: DynamicsRandomizationConfig = Field(default_factory=DynamicsRandomizationConfig)


class EnvironmentConfig(ConfigModel):
    task_id: str = "bimanual_assembly_single"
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
    observation_noise: ObservationNoiseConfig = Field(default_factory=ObservationNoiseConfig)
    wrist_wrench: WristWrenchConfig = Field(default_factory=WristWrenchConfig)
    tacinsert_observation: TacInsertObservationConfig = Field(
        default_factory=TacInsertObservationConfig
    )
    reward: RewardConfig = Field(default_factory=RewardConfig)


class ExperimentConfig(ConfigModel):
    name: str = "default"


class RunConfig(ConfigModel):
    dir: str = "logs/single_arm_insert_sb3/default"
    resume: bool = False
    resume_checkpoint: str | None = None


class TrainingConfig(ConfigModel):
    total_timesteps: int = 50_000
    max_total_timesteps: int = 50_000
    num_envs: int = 8
    vec_env: str = "subproc"
    seed: int = 0
    device: str = "cpu"
    progress_bar: bool = False


class LearningRateScheduleConfig(ConfigModel):
    type: str = "kl_adaptive"
    kl_threshold: float = 0.008
    factor: float = 1.5
    min_learning_rate: float = 1.0e-5
    max_learning_rate: float = 3.0e-4


class AlgorithmConfig(ConfigModel):
    n_steps: int = 128
    batch_size: int = 512
    n_epochs: int = 4
    learning_rate: float = 1.0e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    clip_range_vf: float | None = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 1.0
    max_grad_norm: float = 1.0
    target_kl: float | None = None
    lr_schedule: LearningRateScheduleConfig = Field(default_factory=LearningRateScheduleConfig)


class RecurrentPolicyConfig(ConfigModel):
    enabled: bool = True
    hidden_size: int = 1024
    num_layers: int = 2
    layer_norm: bool = True


class AsymmetricPolicyConfig(ConfigModel):
    enabled: bool = True
    critic_state_order: list[str] = Field(default_factory=lambda: list(CRITIC_STATE_FIELDS))


class PolicyConfig(ConfigModel):
    activation: str = "elu"
    actor_layers: list[int] = Field(default_factory=lambda: [512, 128, 64])
    critic_layers: list[int] = Field(default_factory=lambda: [512, 128, 64])
    log_std_init: float = 0.0
    use_sde: bool = False
    recurrent: RecurrentPolicyConfig = Field(default_factory=RecurrentPolicyConfig)
    asymmetric: AsymmetricPolicyConfig = Field(default_factory=AsymmetricPolicyConfig)


class NormalizationConfig(ConfigModel):
    norm_obs: bool = True
    norm_reward: bool = True
    clip_obs: float = 5.0
    clip_reward: float = float("inf")


class CheckpointConfig(ConfigModel):
    every_timesteps: int = 25_000


class EvalVideoConfig(ConfigModel):
    enabled: bool = False
    evaluations_per_training: int = 5
    episodes: int = 1
    max_steps: int = 500
    cameras: list[str] = Field(default_factory=lambda: ["front", "wrist"])
    seed: int = 100_000
    device: str = "cpu"
    compare_random: bool = False
    overlay_enabled: bool = True


class WandbConfig(ConfigModel):
    mode: str = "offline"
    project: str = "insertjoco-single-arm"
    entity: str | None = None
    name: str | None = None
    group: str | None = None
    tags: list[str] = Field(default_factory=list)
    dir: str | None = None


class TrainRootConfig(ConfigModel):
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    run: RunConfig = Field(default_factory=RunConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    algorithm: AlgorithmConfig = Field(default_factory=AlgorithmConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    normalization: NormalizationConfig = Field(default_factory=NormalizationConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    eval_video: EvalVideoConfig = Field(default_factory=EvalVideoConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)


class EvaluationOptions(ConfigModel):
    run_dir: str = ""
    output_dir: str | None = None
    episodes: int = 3
    max_steps: int | None = None
    cameras: list[str] = Field(default_factory=lambda: ["front", "wrist"])
    seed: int = 0
    device: str = "cpu"
    compare_random: bool = True
    overlay_enabled: bool = True


class MatrixOptions(ConfigModel):
    run_dir: str = ""
    checkpoint: str | None = None
    output_dir: str | None = None
    episodes: int = 9
    rows: int = 3
    cols: int = 3
    max_steps: int = 500
    seed: int = 200_000
    cameras: list[str] = Field(default_factory=lambda: ["front", "wrist"])
    cell_size: int = 320
    device: str = "cpu"
    plot_wrist_force: bool = False
    force_mode: str = "raw"
    force_plot_height: int = 224


class SweepOptions(ConfigModel):
    output_dir: str = "logs/single_arm_insert_controller_sweep"
    episodes: int = 1
    steps: int = 100
    seeds: list[int] = Field(default_factory=lambda: [0])
    policies: list[str] = Field(default_factory=lambda: ["zero", "scripted"])
    controller_modes: list[str] = Field(default_factory=lambda: ["mujoco_opspace", "isaaclab_jt"])
    controller_presets: list[str] = Field(default_factory=lambda: ["current", "isaaclab_default"])
    gripper_hold_widths: list[float] = Field(default_factory=lambda: [0.0, 0.006])
    cameras: list[str] = Field(default_factory=lambda: ["front"])


class DiagnosticsOptions(ConfigModel):
    output_dir: str = "logs/single_arm_insert_diagnostics"
    doc_path: str | None = None
    phases: list[str] = Field(default_factory=lambda: ["A", "B", "C", "D"])
    episodes: int = 3
    steps: int = 200
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])
    policies: list[str] = Field(default_factory=lambda: ["zero", "random", "scripted"])
    parallel_workers: int = 1
    max_hours: float = 20.0
    resume: bool = False
    phase_e_candidates: int = 2
    phase_e_eval_episodes: int = 20
    phase_e_eval_steps: int = 500
    phase_e_eval_seed: int = 50_000


class PhaseETrainOptions(ConfigModel):
    total_timesteps: int = 250_000
    num_envs: int = 16
    n_steps: int = 128
    batch_size: int = 512
    vec_env: str = "subproc"
    device: str = "cpu"


class EvalRootConfig(ConfigModel):
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    eval: EvaluationOptions = Field(default_factory=EvaluationOptions)
    matrix_eval: MatrixOptions = Field(default_factory=MatrixOptions)
    sweep: SweepOptions = Field(default_factory=SweepOptions)
    diagnostics: DiagnosticsOptions = Field(default_factory=DiagnosticsOptions)
    phase_e_train: PhaseETrainOptions = Field(default_factory=PhaseETrainOptions)


_SCHEMAS = {
    "train": TrainRootConfig,
    "eval": EvalRootConfig,
}


def compose_single_arm_config(config_name: str, overrides: list[str] | None = None) -> DictConfig:
    if config_name not in _SCHEMAS:
        raise ValueError(f"Unknown single-arm config: {config_name}")
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        yaml_cfg = compose(config_name=config_name, overrides=overrides or [])
    return structure_single_arm_config(config_name, yaml_cfg)


def structure_single_arm_config(config_name: str, source: DictConfig) -> DictConfig:
    if config_name not in _SCHEMAS:
        raise ValueError(f"Unknown single-arm config: {config_name}")
    if config_name == "train":
        # Existing run params used an absolute interval plus a separate cap.
        # They are runtime-only fields, so canonicalize them to the new
        # budget-fraction schedule before applying the strict schema.
        value = OmegaConf.to_container(source, resolve=False)
        if not isinstance(value, dict):
            raise TypeError("Expected a mapping configuration.")
        eval_video = value.get("eval_video")
        if isinstance(eval_video, dict):
            eval_video.pop("every_timesteps", None)
            eval_video.pop("max_evaluations", None)
            eval_video.setdefault("evaluations_per_training", 5)
        source = OmegaConf.create(value)
    schema = _SCHEMAS[config_name]
    defaults = OmegaConf.create(schema().model_dump(mode="python"))
    cfg = OmegaConf.merge(defaults, source)
    validate_config(config_name, cfg)
    OmegaConf.set_struct(cfg, True)
    return cfg


def resolved_config(cfg: DictConfig) -> dict[str, Any]:
    value = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(value, dict):
        raise TypeError("Expected a mapping configuration.")
    return value


def _validate_vector(name: str, values: list[float], size: int) -> None:
    if len(values) != size:
        raise ValueError(f"{name} must contain {size} values, got {len(values)}")
    if any(float(value) < 0.0 for value in values):
        raise ValueError(f"{name} values must be non-negative")


def _validate_environment(cfg: DictConfig) -> None:
    task_assets = {
        "charger_insertion_single": "charger_z_v1",
        "gear_insertion_single": "native_z_involute_gear_recess_v1",
    }
    valid_task_ids = {"bimanual_assembly_single", *task_assets}
    task_id = str(cfg.task_id)
    if task_id not in valid_task_ids:
        valid = ", ".join(sorted(valid_task_ids))
        raise ValueError(f"environment.task_id must be one of: {valid}")
    asset_id = cfg.asset_id
    required_asset_id = task_assets.get(task_id)
    if required_asset_id is not None and asset_id != required_asset_id:
        raise ValueError(
            f"environment.task_id={task_id!r} requires "
            f"asset_id={required_asset_id!r}"
        )
    if asset_id is not None:
        asset = load_insert_asset(str(asset_id))
        if not asset.supports_backend("cpu_sb3"):
            raise ValueError(
                f"environment.asset_id={asset.asset_id!r} does not support CPU/SB3"
            )
        if asset.required_task_id and asset.required_task_id != task_id:
            raise ValueError(
                f"environment.asset_id={asset.asset_id!r} requires "
                f"task_id={asset.required_task_id!r}"
            )
    fields = {
        "socket_position": 3,
        "fingertip_position": 3,
        "fingertip_orientation": 3,
        "linear_velocity": 3,
        "angular_velocity": 3,
        "previous_action": 6,
        "wrist_wrench": 6,
    }
    for name, size in fields.items():
        noise = cfg.observation_noise[name]
        _validate_vector(f"{name}.episode_bias_std", noise.episode_bias_std, size)
        _validate_vector(f"{name}.step_noise_std", noise.step_noise_std, size)
    if not 0.0 < float(cfg.wrist_wrench.ema_alpha) <= 1.0:
        raise ValueError("wrist_wrench.ema_alpha must be in (0, 1]")
    reward = cfg.reward.tacinsert
    for name in ("xy_dist_coef", "z_dist_coef"):
        values = reward[name]
        if len(values) != 2 or any(float(value) <= 0.0 for value in values):
            raise ValueError(f"reward.tacinsert.{name} must contain two positive values")
    non_negative_reward_fields = (
        "xy_dist_scale",
        "z_dist_scale",
        "z_gate_sharpness",
        "action_penalty_scale",
        "action_gradient_penalty_scale",
        "milestone_xy_threshold_m",
        "engage_half_scale",
        "engage_scale",
        "success_scale",
    )
    if any(float(reward[name]) < 0.0 for name in non_negative_reward_fields):
        raise ValueError("reward.tacinsert scales and thresholds must be non-negative")
    for name in ("engage_half_fraction", "engage_fraction", "success_fraction"):
        if not 0.0 <= float(reward[name]) <= 1.0:
            raise ValueError(f"reward.tacinsert.{name} must be in [0, 1]")
    if float(reward.force_limit.threshold_n) < 0.0:
        raise ValueError("reward.tacinsert.force_limit.threshold_n must be non-negative")
    if float(reward.force_limit.excess_squared_scale) < 0.0:
        raise ValueError("reward.tacinsert.force_limit.excess_squared_scale must be non-negative")
    if float(reward.yaw_alignment.scale) < 0.0:
        raise ValueError("reward.tacinsert.yaw_alignment.scale must be non-negative")
    yaw_modes = {
        "gaussian_local",
        "tacinsert_squashing",
        "periodic_cosine_axial_gate",
    }
    if str(reward.yaw_alignment.mode) not in yaw_modes:
        raise ValueError(
            "reward.tacinsert.yaw_alignment.mode must be gaussian_local, "
            "tacinsert_squashing, or periodic_cosine_axial_gate"
        )
    for name in ("sigma_deg", "xy_gate_sigma_m"):
        if float(reward.yaw_alignment[name]) <= 0.0:
            raise ValueError(f"reward.tacinsert.yaw_alignment.{name} must be positive")
    yaw_coef = reward.yaw_alignment.coef
    if len(yaw_coef) != 2 or any(float(value) <= 0.0 for value in yaw_coef):
        raise ValueError("reward.tacinsert.yaw_alignment.coef must contain two positive values")
    for name in ("z_gate_threshold_deg", "milestone_threshold_deg"):
        if float(reward.yaw_alignment[name]) <= 0.0:
            raise ValueError(f"reward.tacinsert.yaw_alignment.{name} must be positive")
    for name in ("axial_gate_start_m", "axial_gate_full_depth_m"):
        if float(reward.yaw_alignment[name]) < 0.0:
            raise ValueError(
                f"reward.tacinsert.yaw_alignment.{name} must be non-negative"
            )
    if float(reward.yaw_alignment.axial_gate_full_depth_m) == 0.0:
        raise ValueError(
            "reward.tacinsert.yaw_alignment.axial_gate_full_depth_m must be positive"
        )
    mass_range = cfg.randomization.dynamics.mass_scale_range
    if len(mass_range) != 2 or mass_range[0] <= 0 or mass_range[0] > mass_range[1]:
        raise ValueError("dynamics.mass_scale_range must be two positive ordered values")
    reset = cfg.randomization.reset
    for name in ("table_height", "socket_yaw", "hand_yaw"):
        value = reset[name]
        if float(value.low) > float(value.high):
            raise ValueError(f"{name} low must not exceed high")
    for name in ("socket_position", "hand_position", "held_peg_position"):
        value = reset[name]
        if len(value.low) != 3 or len(value.high) != 3:
            raise ValueError(f"{name} bounds must contain three values")
        if any(float(low) > float(high) for low, high in zip(value.low, value.high)):
            raise ValueError(f"{name} low must not exceed high")


def validate_config(config_name: str, cfg: DictConfig) -> None:
    try:
        schema = _SCHEMAS[config_name]
    except KeyError as error:
        raise ValueError(f"Unknown single-arm config: {config_name}") from error
    schema.model_validate(resolved_config(cfg))
    _validate_environment(cfg.environment)
    if config_name == "train":
        rollout_size = int(cfg.training.num_envs) * int(cfg.algorithm.n_steps)
        if rollout_size <= 0 or rollout_size % int(cfg.algorithm.batch_size) != 0:
            raise ValueError("algorithm.batch_size must divide num_envs * n_steps")
        if cfg.training.total_timesteps <= 0 or cfg.training.total_timesteps > cfg.training.max_total_timesteps:
            raise ValueError("training.total_timesteps must be positive and not exceed max_total_timesteps")
        lr_schedule = cfg.algorithm.lr_schedule
        if str(lr_schedule.type) not in {"constant", "kl_adaptive"}:
            raise ValueError("algorithm.lr_schedule.type must be constant or kl_adaptive")
        if float(cfg.algorithm.learning_rate) <= 0.0:
            raise ValueError("algorithm.learning_rate must be positive")
        if str(lr_schedule.type) == "kl_adaptive":
            if float(lr_schedule.kl_threshold) <= 0.0:
                raise ValueError("algorithm.lr_schedule.kl_threshold must be positive")
            if float(lr_schedule.factor) <= 1.0:
                raise ValueError("algorithm.lr_schedule.factor must exceed 1")
            if not 0.0 < float(lr_schedule.min_learning_rate) <= float(
                cfg.algorithm.learning_rate
            ) <= float(lr_schedule.max_learning_rate):
                raise ValueError(
                    "algorithm.lr_schedule learning-rate bounds must contain learning_rate"
                )
        if cfg.algorithm.target_kl is not None and float(cfg.algorithm.target_kl) <= 0.0:
            raise ValueError("algorithm.target_kl must be positive or null")
        if cfg.algorithm.clip_range_vf is not None and float(cfg.algorithm.clip_range_vf) <= 0.0:
            raise ValueError("algorithm.clip_range_vf must be positive or null")
        if float(cfg.algorithm.ent_coef) < 0.0 or float(cfg.algorithm.vf_coef) < 0.0:
            raise ValueError("algorithm loss coefficients must be non-negative")
        if float(cfg.algorithm.max_grad_norm) <= 0.0:
            raise ValueError("algorithm.max_grad_norm must be positive")
        if str(cfg.policy.activation).lower() not in {"elu", "relu", "tanh"}:
            raise ValueError("policy.activation must be elu, relu, or tanh")
        for name in ("actor_layers", "critic_layers"):
            layers = list(cfg.policy[name])
            if not layers or any(int(size) <= 0 for size in layers):
                raise ValueError(f"policy.{name} must contain positive layer sizes")
        if int(cfg.policy.recurrent.hidden_size) <= 0:
            raise ValueError("policy.recurrent.hidden_size must be positive")
        if int(cfg.policy.recurrent.num_layers) <= 0:
            raise ValueError("policy.recurrent.num_layers must be positive")
        critic_state_order = list(cfg.policy.asymmetric.critic_state_order)
        if not critic_state_order or len(set(critic_state_order)) != len(critic_state_order):
            raise ValueError("policy.asymmetric.critic_state_order must be non-empty and unique")
        unknown_fields = sorted(set(critic_state_order) - set(CRITIC_STATE_FIELDS))
        if unknown_fields:
            raise ValueError(f"policy.asymmetric.critic_state_order contains unknown fields: {unknown_fields}")
        if str(cfg.wandb.mode) not in {"online", "offline", "disabled"}:
            raise ValueError("wandb.mode must be online, offline, or disabled")
        if int(cfg.eval_video.evaluations_per_training) <= 0:
            raise ValueError("eval_video.evaluations_per_training must be positive")
        if (
            cfg.eval_video.enabled
            and int(cfg.eval_video.evaluations_per_training)
            > int(cfg.training.total_timesteps)
        ):
            raise ValueError(
                "eval_video.evaluations_per_training must not exceed total_timesteps"
            )


def core_training_config(cfg: DictConfig) -> dict[str, Any]:
    data = resolved_config(cfg)
    training = dict(data["training"])
    for key in ("total_timesteps", "max_total_timesteps", "device", "progress_bar"):
        training.pop(key, None)
    return {
        "experiment": data["experiment"],
        "training": training,
        "algorithm": data["algorithm"],
        "policy": data["policy"],
        "normalization": data["normalization"],
        "environment": data["environment"],
    }
