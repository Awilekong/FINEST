from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from omegaconf import DictConfig, OmegaConf
from pydantic import Field

from finest_runtime import output_root

from envs.rl.common.profile import compose_profile
from envs.rl.common.schema import CRITIC_STATE_FIELDS, ConfigModel, EnvironmentConfig
from envs.tasks import BackendId, resolve_task

CONFIG_DIR = (
    Path(__file__).resolve().parents[3]
    / "config"
    / "regular_insert"
    / "sb3"
    / "default"
)


class ExperimentConfig(ConfigModel):
    name: str = "default"


class RunConfig(ConfigModel):
    dir: str = Field(
        default_factory=lambda: str(output_root() / "logs/single_arm_insert_sb3/default")
    )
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
    lr_schedule: LearningRateScheduleConfig = Field(
        default_factory=LearningRateScheduleConfig
    )


class RecurrentPolicyConfig(ConfigModel):
    enabled: bool = True
    hidden_size: int = 1024
    num_layers: int = 2
    layer_norm: bool = True


class AsymmetricPolicyConfig(ConfigModel):
    enabled: bool = True
    critic_state_order: list[str] = Field(
        default_factory=lambda: list(CRITIC_STATE_FIELDS)
    )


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
    project: str = "finest-single-arm"
    entity: str | None = None
    name: str | None = None
    group: str | None = None
    tags: list[str] = Field(default_factory=list)
    dir: str | None = None


class TrainRootConfig(ConfigModel):
    task_mode: Literal["insert_only", "grasp_then_insert"] = "insert_only"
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
    output_dir: str = Field(
        default_factory=lambda: str(output_root() / "logs/single_arm_insert_controller_sweep")
    )
    episodes: int = 1
    steps: int = 100
    seeds: list[int] = Field(default_factory=lambda: [0])
    policies: list[str] = Field(default_factory=lambda: ["zero", "scripted"])
    controller_modes: list[str] = Field(
        default_factory=lambda: ["mujoco_opspace", "isaaclab_jt"]
    )
    controller_presets: list[str] = Field(
        default_factory=lambda: ["current", "isaaclab_default"]
    )
    gripper_hold_widths: list[float] = Field(default_factory=lambda: [0.0, 0.006])
    cameras: list[str] = Field(default_factory=lambda: ["front"])


class DiagnosticsOptions(ConfigModel):
    output_dir: str = Field(
        default_factory=lambda: str(output_root() / "logs/single_arm_insert_diagnostics")
    )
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
    task_mode: Literal["insert_only", "grasp_then_insert"] = "insert_only"
    # These two sections belong to the platform's post-training policy
    # evaluator.  They are carried by the same runnable profile, but are not
    # consumed by SB3's own evaluation workflows.
    policy_endpoint: dict[str, Any] = Field(default_factory=dict)
    policy_evaluation: dict[str, Any] = Field(default_factory=dict)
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


def compose_single_arm_config(
    config_name: str, overrides: list[str] | None = None
) -> DictConfig:
    if config_name not in _SCHEMAS:
        raise ValueError(f"Unknown single-arm config: {config_name}")
    _, yaml_cfg = compose_profile(
        CONFIG_DIR / f"{config_name}.yaml",
        overrides=overrides or (),
        expected_mode=config_name,
    )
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
    if source.get("task_mode", "insert_only") != "insert_only" and source.get("environment", {}).get("robot_id", "panda") != "panda":
        raise ValueError("Flexiv currently supports insert_only RL")
    schema = _SCHEMAS[config_name]
    defaults = OmegaConf.create(schema().model_dump(mode="python"))
    cfg = OmegaConf.merge(defaults, source)
    if cfg.environment.get("robot_id", "panda") != "panda":
        from envs.robots import get_robot

        robot = get_robot(cfg.environment.robot_id)
        for key, value in zip(
            ("gripper_stiffness", "gripper_damping", "gripper_force_limit"), robot.gripper_pd
        ):
            cfg.environment[key] = value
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
    task_id = str(cfg.task_id)
    asset_id = cfg.asset_id
    resolve_task(
        task_id, None if asset_id is None else str(asset_id), BackendId.CPU_SB3
    )
    fields = {
        "socket_position": 3,
        "fingertip_position": 3,
        "fingertip_orientation": 3,
        "relative_yaw": 1,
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
    for name in ("xy_dist_coef", "z_dist_coef", "orientation.dist_coef"):
        if "." in name:
            section, field = name.split(".", maxsplit=1)
            values = reward[section][field]
        else:
            values = reward[name]
        if len(values) != 2 or any(float(value) <= 0.0 for value in values):
            raise ValueError(
                f"reward.tacinsert.{name} must contain two positive values"
            )
    non_negative_reward_fields = (
        "xy_dist_scale",
        "xy_progress_scale",
        "z_dist_scale",
        "z_gate_sharpness",
        "z_progress_scale",
        "action_penalty_scale",
        "action_gradient_penalty_scale",
        "milestone_xy_threshold_m",
        "engage_half_scale",
        "engage_scale",
        "success_scale",
        "orientation.scale",
        "orientation.xy_gate_sharpness",
        "orientation.axial_gate_start_m",
        "orientation.axial_gate_full_depth_m",
        "orientation.entry_gate_start_height_m",
        "orientation.entry_gate_full_height_m",
        "phase_gating.z_gate_threshold_deg",
        "phase_gating.milestone_threshold_deg",
    )
    def reward_value(path: str) -> float:
        value = reward
        for part in path.split("."):
            value = value[part]
        return float(value)

    if any(reward_value(name) < 0.0 for name in non_negative_reward_fields):
        raise ValueError("reward.tacinsert scales and thresholds must be non-negative")
    if str(reward.orientation.mode) not in {
        "none",
        "gear_local_phase",
        "squashed_phase_error",
    }:
        raise ValueError(
            "reward.tacinsert.orientation.mode must be none, "
            "gear_local_phase, or squashed_phase_error"
        )
    if bool(reward.orientation.enabled) == (
        str(reward.orientation.mode) == "none"
    ):
        raise ValueError(
            "reward.tacinsert.orientation.enabled and mode are inconsistent"
        )
    if (
        bool(reward.orientation.entry_gate_enabled)
        and float(reward.orientation.entry_gate_full_height_m)
        >= float(reward.orientation.entry_gate_start_height_m)
    ):
        raise ValueError(
            "reward.tacinsert.orientation.entry_gate_full_height_m must be "
            "smaller than entry_gate_start_height_m"
        )
    if str(reward.phase_gating.mode) not in {"periodic_smooth", "threshold"}:
        raise ValueError(
            "reward.tacinsert.phase_gating.mode must be periodic_smooth or threshold"
        )
    if str(reward.phase_gating.milestone_gate_mode) not in {
        "threshold",
        "asset_tolerance",
    }:
        raise ValueError(
            "reward.tacinsert.phase_gating.milestone_gate_mode must be "
            "threshold or asset_tolerance"
        )
    if float(reward.phase_gating.z_gate_periodic_sharpness) < 0.0:
        raise ValueError(
            "reward.tacinsert.phase_gating.z_gate_periodic_sharpness "
            "must be non-negative"
        )
    for name in ("engage_half_fraction", "engage_fraction", "success_fraction"):
        if not 0.0 <= float(reward[name]) <= 1.0:
            raise ValueError(f"reward.tacinsert.{name} must be in [0, 1]")
    if float(reward.force_limit.threshold_n) < 0.0:
        raise ValueError(
            "reward.tacinsert.force_limit.threshold_n must be non-negative"
        )
    if float(reward.force_limit.excess_squared_scale) < 0.0:
        raise ValueError(
            "reward.tacinsert.force_limit.excess_squared_scale must be non-negative"
        )
    if str(cfg.phase_observation.phase_source) not in {"peg", "fingertip"}:
        raise ValueError(
            "phase_observation.phase_source must be 'peg' or 'fingertip'"
        )
    mass_range = cfg.randomization.dynamics.mass_scale_range
    if len(mass_range) != 2 or mass_range[0] <= 0 or mass_range[0] > mass_range[1]:
        raise ValueError(
            "dynamics.mass_scale_range must be two positive ordered values"
        )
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
        if (
            cfg.training.total_timesteps <= 0
            or cfg.training.total_timesteps > cfg.training.max_total_timesteps
        ):
            raise ValueError(
                "training.total_timesteps must be positive and not exceed max_total_timesteps"
            )
        lr_schedule = cfg.algorithm.lr_schedule
        if str(lr_schedule.type) not in {"constant", "kl_adaptive"}:
            raise ValueError(
                "algorithm.lr_schedule.type must be constant or kl_adaptive"
            )
        if float(cfg.algorithm.learning_rate) <= 0.0:
            raise ValueError("algorithm.learning_rate must be positive")
        if str(lr_schedule.type) == "kl_adaptive":
            if float(lr_schedule.kl_threshold) <= 0.0:
                raise ValueError("algorithm.lr_schedule.kl_threshold must be positive")
            if float(lr_schedule.factor) <= 1.0:
                raise ValueError("algorithm.lr_schedule.factor must exceed 1")
            if (
                not 0.0
                < float(lr_schedule.min_learning_rate)
                <= float(cfg.algorithm.learning_rate)
                <= float(lr_schedule.max_learning_rate)
            ):
                raise ValueError(
                    "algorithm.lr_schedule learning-rate bounds must contain learning_rate"
                )
        if (
            cfg.algorithm.target_kl is not None
            and float(cfg.algorithm.target_kl) <= 0.0
        ):
            raise ValueError("algorithm.target_kl must be positive or null")
        if (
            cfg.algorithm.clip_range_vf is not None
            and float(cfg.algorithm.clip_range_vf) <= 0.0
        ):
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
        if not critic_state_order or len(set(critic_state_order)) != len(
            critic_state_order
        ):
            raise ValueError(
                "policy.asymmetric.critic_state_order must be non-empty and unique"
            )
        unknown_fields = sorted(set(critic_state_order) - set(CRITIC_STATE_FIELDS))
        if unknown_fields:
            raise ValueError(
                f"policy.asymmetric.critic_state_order contains unknown fields: {unknown_fields}"
            )
        if str(cfg.wandb.mode) not in {"online", "offline", "disabled"}:
            raise ValueError("wandb.mode must be online, offline, or disabled")
        if int(cfg.eval_video.evaluations_per_training) <= 0:
            raise ValueError("eval_video.evaluations_per_training must be positive")
        if cfg.eval_video.enabled and int(
            cfg.eval_video.evaluations_per_training
        ) > int(cfg.training.total_timesteps):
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
