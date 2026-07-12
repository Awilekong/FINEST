from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf


CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "single_arm_insert"


def _zeros3() -> list[float]:
    return [0.0, 0.0, 0.0]


@dataclass
class NoiseFieldConfig:
    enabled: bool = False
    episode_bias_std: list[float] = field(default_factory=_zeros3)
    step_noise_std: list[float] = field(default_factory=_zeros3)


@dataclass
class ObservationNoiseConfig:
    enabled: bool = True
    socket_position: NoiseFieldConfig = field(default_factory=NoiseFieldConfig)
    fingertip_position: NoiseFieldConfig = field(default_factory=NoiseFieldConfig)
    fingertip_orientation: NoiseFieldConfig = field(default_factory=NoiseFieldConfig)
    linear_velocity: NoiseFieldConfig = field(default_factory=NoiseFieldConfig)
    angular_velocity: NoiseFieldConfig = field(default_factory=NoiseFieldConfig)
    previous_action: NoiseFieldConfig = field(
        default_factory=lambda: NoiseFieldConfig(
            episode_bias_std=[0.0] * 6,
            step_noise_std=[0.0] * 6,
        )
    )


@dataclass
class UniformRangeConfig:
    enabled: bool = True
    low: list[float] = field(default_factory=_zeros3)
    high: list[float] = field(default_factory=_zeros3)


@dataclass
class ScalarRangeConfig:
    enabled: bool = True
    low: float = 0.0
    high: float = 0.0


@dataclass
class ResetRandomizationConfig:
    table_height: ScalarRangeConfig = field(default_factory=ScalarRangeConfig)
    socket_position: UniformRangeConfig = field(default_factory=UniformRangeConfig)
    socket_yaw: ScalarRangeConfig = field(default_factory=ScalarRangeConfig)
    hand_position: UniformRangeConfig = field(default_factory=UniformRangeConfig)
    hand_yaw: ScalarRangeConfig = field(default_factory=ScalarRangeConfig)
    held_peg_position: UniformRangeConfig = field(default_factory=UniformRangeConfig)


@dataclass
class VisualRandomizationConfig:
    enabled: bool = False


@dataclass
class DynamicsRandomizationConfig:
    enabled: bool = False
    mass_scale_range: list[float] = field(default_factory=lambda: [0.75, 1.25])


@dataclass
class RandomizationConfig:
    reset: ResetRandomizationConfig = field(default_factory=ResetRandomizationConfig)
    visual: VisualRandomizationConfig = field(default_factory=VisualRandomizationConfig)
    dynamics: DynamicsRandomizationConfig = field(default_factory=DynamicsRandomizationConfig)


@dataclass
class EnvironmentConfig:
    task_id: str = "bimanual_assembly_single"
    cameras: list[str] = field(default_factory=lambda: ["front"])
    controller_mode: str = "mujoco_opspace"
    controller_preset: str = "current"
    gripper_hold_width: float = 0.0
    gripper_stiffness: float = 7500.0
    gripper_damping: float = 173.0
    gripper_force_limit: float = 40.0
    physics_profile: str = "current"
    safety_profile: str = "current"
    held_peg_mass: float | None = None
    randomization: RandomizationConfig = field(default_factory=RandomizationConfig)
    observation_noise: ObservationNoiseConfig = field(default_factory=ObservationNoiseConfig)


@dataclass
class ExperimentConfig:
    name: str = "default"


@dataclass
class RunConfig:
    dir: str = "logs/single_arm_insert_sb3/default"
    resume: bool = False
    resume_checkpoint: str | None = None


@dataclass
class TrainingConfig:
    algo: str = "ppo"
    total_timesteps: int = 50_000
    max_total_timesteps: int = 50_000
    num_envs: int = 8
    vec_env: str = "subproc"
    seed: int = 0
    device: str = "cpu"
    progress_bar: bool = False


@dataclass
class AlgorithmConfig:
    n_steps: int = 128
    batch_size: int = 512
    n_epochs: int = 4
    learning_rate: float = 1.0e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    target_kl: float = 0.008


@dataclass
class PolicyConfig:
    activation: str = "elu"
    actor_layers: list[int] = field(default_factory=lambda: [512, 128, 64])
    critic_layers: list[int] = field(default_factory=lambda: [512, 128, 64])


@dataclass
class NormalizationConfig:
    norm_obs: bool = True
    norm_reward: bool = True
    clip_obs: float = 5.0
    clip_reward: float = float("inf")


@dataclass
class CheckpointConfig:
    every_timesteps: int = 25_000


@dataclass
class EvalVideoConfig:
    enabled: bool = False
    every_timesteps: int = 5_000
    max_evaluations: int = 10
    episodes: int = 1
    max_steps: int = 500
    cameras: list[str] = field(default_factory=lambda: ["front", "wrist"])
    seed: int = 100_000
    device: str = "cpu"
    compare_random: bool = False


@dataclass
class WandbConfig:
    mode: str = "offline"
    project: str = "insertjoco-single-arm"
    entity: str | None = None
    name: str | None = None
    group: str | None = None
    tags: list[str] = field(default_factory=list)
    dir: str | None = None


@dataclass
class TrainRootConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    run: RunConfig = field(default_factory=RunConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    eval_video: EvalVideoConfig = field(default_factory=EvalVideoConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)


@dataclass
class EvaluationOptions:
    run_dir: str = ""
    output_dir: str | None = None
    episodes: int = 3
    max_steps: int | None = None
    cameras: list[str] = field(default_factory=lambda: ["front", "wrist"])
    seed: int = 0
    device: str = "cpu"
    compare_random: bool = True


@dataclass
class EvalRootConfig:
    eval: EvaluationOptions = field(default_factory=EvaluationOptions)


@dataclass
class MatrixOptions:
    run_dir: str = ""
    checkpoint: str | None = None
    output_dir: str | None = None
    episodes: int = 9
    rows: int = 3
    cols: int = 3
    max_steps: int = 500
    seed: int = 200_000
    cameras: list[str] = field(default_factory=lambda: ["front", "wrist"])
    cell_size: int = 320
    device: str = "cpu"
    plot_wrist_force: bool = False
    force_mode: str = "raw"
    force_plot_height: int = 224


@dataclass
class MatrixRootConfig:
    matrix_eval: MatrixOptions = field(default_factory=MatrixOptions)


@dataclass
class SweepOptions:
    output_dir: str = "logs/single_arm_insert_controller_sweep"
    episodes: int = 1
    steps: int = 100
    seeds: list[int] = field(default_factory=lambda: [0])
    policies: list[str] = field(default_factory=lambda: ["zero", "scripted"])
    controller_modes: list[str] = field(default_factory=lambda: ["mujoco_opspace", "isaaclab_jt"])
    controller_presets: list[str] = field(default_factory=lambda: ["current", "isaaclab_default"])
    gripper_hold_widths: list[float] = field(default_factory=lambda: [0.0, 0.006])
    cameras: list[str] = field(default_factory=lambda: ["front"])


@dataclass
class SweepRootConfig:
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    sweep: SweepOptions = field(default_factory=SweepOptions)


@dataclass
class DiagnosticsOptions:
    output_dir: str = "logs/single_arm_insert_diagnostics"
    doc_path: str | None = None
    phases: list[str] = field(default_factory=lambda: ["A", "B", "C", "D"])
    episodes: int = 3
    steps: int = 200
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    policies: list[str] = field(default_factory=lambda: ["zero", "random", "scripted"])
    parallel_workers: int = 1
    max_hours: float = 20.0
    resume: bool = False
    phase_e_candidates: int = 2
    phase_e_eval_episodes: int = 20
    phase_e_eval_steps: int = 500
    phase_e_eval_seed: int = 50_000


@dataclass
class DiagnosticsRootConfig:
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    diagnostics: DiagnosticsOptions = field(default_factory=DiagnosticsOptions)
    phase_e_train: "PhaseETrainOptions" = field(default_factory=lambda: PhaseETrainOptions())


@dataclass
class PhaseETrainOptions:
    total_timesteps: int = 250_000
    num_envs: int = 16
    n_steps: int = 128
    batch_size: int = 512
    vec_env: str = "subproc"
    device: str = "cpu"


_SCHEMAS = {
    "train": TrainRootConfig,
    "eval": EvalRootConfig,
    "matrix_eval": MatrixRootConfig,
    "controller_sweep": SweepRootConfig,
    "diagnostics": DiagnosticsRootConfig,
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
    cfg = OmegaConf.merge(OmegaConf.structured(_SCHEMAS[config_name]), source)
    OmegaConf.set_struct(cfg, True)
    validate_config(config_name, cfg)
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
    fields = {
        "socket_position": 3,
        "fingertip_position": 3,
        "fingertip_orientation": 3,
        "linear_velocity": 3,
        "angular_velocity": 3,
        "previous_action": 6,
    }
    for name, size in fields.items():
        noise = cfg.observation_noise[name]
        _validate_vector(f"{name}.episode_bias_std", noise.episode_bias_std, size)
        _validate_vector(f"{name}.step_noise_std", noise.step_noise_std, size)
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
    if config_name == "train":
        _validate_environment(cfg.environment)
        rollout_size = int(cfg.training.num_envs) * int(cfg.algorithm.n_steps)
        if rollout_size <= 0 or rollout_size % int(cfg.algorithm.batch_size) != 0:
            raise ValueError("algorithm.batch_size must divide num_envs * n_steps")
        if cfg.training.total_timesteps <= 0 or cfg.training.total_timesteps > cfg.training.max_total_timesteps:
            raise ValueError("training.total_timesteps must be positive and not exceed max_total_timesteps")
        if str(cfg.policy.activation).lower() not in {"elu", "relu", "tanh"}:
            raise ValueError("policy.activation must be elu, relu, or tanh")
        if str(cfg.wandb.mode) not in {"online", "offline", "disabled"}:
            raise ValueError("wandb.mode must be online, offline, or disabled")
        if cfg.eval_video.enabled and int(cfg.eval_video.every_timesteps) <= 0:
            raise ValueError("eval_video.every_timesteps must be positive")
        if int(cfg.eval_video.max_evaluations) <= 0:
            raise ValueError("eval_video.max_evaluations must be positive")
    elif config_name in {"controller_sweep", "diagnostics"}:
        _validate_environment(cfg.environment)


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
