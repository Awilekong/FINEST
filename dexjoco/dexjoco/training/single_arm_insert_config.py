from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf


CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "single_arm_insert"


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
    wrist_wrench: NoiseFieldConfig = field(
        default_factory=lambda: NoiseFieldConfig(
            enabled=True,
            episode_bias_std=_zeros6(),
            step_noise_std=[0.1, 0.1, 0.1, 0.01, 0.01, 0.01],
        )
    )


@dataclass
class WristWrenchConfig:
    actor_observation_enabled: bool = True
    critic_state_enabled: bool = True
    tare_enabled: bool = True
    ema_alpha: float = 0.25


@dataclass
class TacInsertObservationConfig:
    relative_quaternion_enabled: bool = False


@dataclass
class ForceLimitRewardConfig:
    enabled: bool = True
    threshold_n: float = 30.0
    excess_squared_scale: float = 0.01


@dataclass
class TacInsertRewardConfig:
    enabled: bool = True
    xy_dist_coef: list[float] = field(default_factory=lambda: [50.0, 2.0])
    xy_dist_scale: float = 2.0
    z_dist_coef: list[float] = field(default_factory=lambda: [20.0, 4.0])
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
    force_limit: ForceLimitRewardConfig = field(default_factory=ForceLimitRewardConfig)


@dataclass
class RewardConfig:
    tacinsert: TacInsertRewardConfig = field(default_factory=TacInsertRewardConfig)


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
    wrist_wrench: WristWrenchConfig = field(default_factory=WristWrenchConfig)
    tacinsert_observation: TacInsertObservationConfig = field(
        default_factory=TacInsertObservationConfig
    )
    reward: RewardConfig = field(default_factory=RewardConfig)


@dataclass
class CpuSimulationConfig:
    trainer: str = "sb3"


@dataclass
class GpuPhysicsConfig:
    noslip_iterations: int = 0
    naconmax: int = 2048
    naccdmax: int = 1024
    njmax: int = 512


@dataclass
class GpuSimulationConfig:
    impl: str = "warp"
    trainer: str = "rsl_rl"
    num_envs_per_device: int = 4096
    num_devices: int = 4
    num_mini_batches: int = 8
    kernel_cache_dir: str = "/tmp/dexjoco_mjx_warp_cache"
    physics: GpuPhysicsConfig = field(default_factory=GpuPhysicsConfig)


@dataclass
class SimulationConfig:
    backend: str = "mujoco_cpu"
    cpu: CpuSimulationConfig = field(default_factory=CpuSimulationConfig)
    gpu: GpuSimulationConfig = field(default_factory=GpuSimulationConfig)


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
    total_timesteps: int = 50_000
    max_total_timesteps: int = 50_000
    num_envs: int = 8
    vec_env: str = "subproc"
    seed: int = 0
    device: str = "cpu"
    progress_bar: bool = False


@dataclass
class LearningRateScheduleConfig:
    type: str = "kl_adaptive"
    kl_threshold: float = 0.008
    factor: float = 1.5
    min_learning_rate: float = 1.0e-5
    max_learning_rate: float = 3.0e-4


@dataclass
class AlgorithmConfig:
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
    lr_schedule: LearningRateScheduleConfig = field(default_factory=LearningRateScheduleConfig)


@dataclass
class RecurrentPolicyConfig:
    enabled: bool = True
    hidden_size: int = 1024
    num_layers: int = 2
    layer_norm: bool = True


@dataclass
class AsymmetricPolicyConfig:
    enabled: bool = True
    critic_state_order: list[str] = field(default_factory=lambda: list(CRITIC_STATE_FIELDS))


@dataclass
class PolicyConfig:
    activation: str = "elu"
    actor_layers: list[int] = field(default_factory=lambda: [512, 128, 64])
    critic_layers: list[int] = field(default_factory=lambda: [512, 128, 64])
    log_std_init: float = 0.0
    use_sde: bool = False
    recurrent: RecurrentPolicyConfig = field(default_factory=RecurrentPolicyConfig)
    asymmetric: AsymmetricPolicyConfig = field(default_factory=AsymmetricPolicyConfig)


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
    render_episodes: int = 1
    max_steps: int = 500
    cameras: list[str] = field(default_factory=lambda: ["front", "wrist"])
    seed: int = 100_000
    device: str = "auto"
    compare_random: bool = False
    overlay_enabled: bool = True
    asynchronous: bool = True
    worker_count: int = 1
    drain_on_exit: bool = True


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
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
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
    overlay_enabled: bool = True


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
class PhaseETrainOptions:
    total_timesteps: int = 250_000
    num_envs: int = 16
    n_steps: int = 128
    batch_size: int = 512
    vec_env: str = "subproc"
    device: str = "cpu"


@dataclass
class CpuVerificationOptions:
    enabled: bool = True
    episodes: int = 20
    max_success_gap_percentage_points: float = 10.0


@dataclass
class GpuEvaluationOptions:
    run_dir: str = ""
    checkpoint: str | None = None
    output_dir: str | None = None
    episodes: int = 256
    num_envs: int = 256
    max_steps: int = 500
    seed: int = 300_000
    render_episodes: int = 1
    cameras: list[str] = field(default_factory=lambda: ["front", "wrist"])
    cpu_verification: CpuVerificationOptions = field(default_factory=CpuVerificationOptions)


@dataclass
class GpuReleaseQualityGates:
    quick_success_gap_percentage_points: float = 15.0
    quick_return_fraction: float = 0.80
    success_noninferiority_percentage_points: float = 5.0
    invalid_physics_increase_percentage_points: float = 1.0
    confidence: float = 0.95
    bootstrap_resamples: int = 10_000


@dataclass
class GpuReleaseBenchmarkOptions:
    cpu_num_envs: int = 64
    gpu_num_envs_per_device: int = 4096
    gpu_device_counts: list[int] = field(default_factory=lambda: [1, 4])
    warmup_iterations: int = 2
    measured_seconds: int = 300
    repeats: int = 3
    four_gpu_full_service_min_speedup: float = 5.0


@dataclass
class GpuReleaseOptions:
    output_dir: str = "logs/single_arm_insert_gpu_release"
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    quick_timesteps: int = 3_000_000
    full_timesteps: int = 30_000_000
    evaluation_episodes: int = 256
    evaluation_seed: int = 300_000
    quality_gpu_num_envs_per_device: int = 1024
    dry_run: bool = False
    quality: GpuReleaseQualityGates = field(default_factory=GpuReleaseQualityGates)
    benchmark: GpuReleaseBenchmarkOptions = field(
        default_factory=GpuReleaseBenchmarkOptions
    )


@dataclass
class EvalRootConfig:
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    eval: EvaluationOptions = field(default_factory=EvaluationOptions)
    gpu_eval: GpuEvaluationOptions = field(default_factory=GpuEvaluationOptions)
    matrix_eval: MatrixOptions = field(default_factory=MatrixOptions)
    sweep: SweepOptions = field(default_factory=SweepOptions)
    diagnostics: DiagnosticsOptions = field(default_factory=DiagnosticsOptions)
    phase_e_train: PhaseETrainOptions = field(default_factory=PhaseETrainOptions)
    gpu_release: GpuReleaseOptions = field(default_factory=GpuReleaseOptions)


_SCHEMAS = {
    "train": TrainRootConfig,
    "eval": EvalRootConfig,
}


def resolve_eval_video_device(
    simulation_backend: str, configured_device: str
) -> str:
    if configured_device != "auto":
        return configured_device
    resolved_devices = {
        "mujoco_cpu": "cpu",
        "mjx_warp": "cuda:0",
    }
    try:
        return resolved_devices[simulation_backend]
    except KeyError as exc:
        raise ValueError(
            f"Unknown simulation backend for eval video: {simulation_backend}"
        ) from exc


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
    _validate_environment(cfg.environment)
    if str(cfg.simulation.backend) not in {"mujoco_cpu", "mjx_warp"}:
        raise ValueError("simulation.backend must be mujoco_cpu or mjx_warp")
    if str(cfg.simulation.cpu.trainer) != "sb3":
        raise ValueError("simulation.cpu.trainer must be sb3")
    gpu = cfg.simulation.gpu
    if str(gpu.impl) != "warp":
        raise ValueError("simulation.gpu.impl must be warp for the current contact geometry")
    if str(gpu.trainer) != "rsl_rl":
        raise ValueError("simulation.gpu.trainer must be rsl_rl")
    for name in ("num_envs_per_device", "num_devices", "num_mini_batches"):
        if int(gpu[name]) <= 0:
            raise ValueError(f"simulation.gpu.{name} must be positive")
    if int(gpu.physics.noslip_iterations) != 0:
        raise ValueError("simulation.gpu.physics.noslip_iterations must be 0 because MJX-Warp has no noslip solver")
    for name in ("naconmax", "naccdmax", "njmax"):
        if int(gpu.physics[name]) <= 0:
            raise ValueError(f"simulation.gpu.physics.{name} must be positive")
    if str(cfg.simulation.backend) == "mjx_warp":
        if str(cfg.environment.controller_mode) != "mujoco_opspace":
            raise ValueError(
                "environment.controller_mode must be mujoco_opspace for the MJX-Warp release contract"
            )
        if bool(cfg.environment.randomization.visual.enabled):
            raise ValueError(
                "environment.randomization.visual is not supported by the MJX-Warp release contract"
            )
        if bool(cfg.environment.randomization.dynamics.enabled):
            raise ValueError(
                "environment.randomization.dynamics is not supported by the MJX-Warp release contract"
            )
        if str(cfg.environment.physics_profile) != "soft_contact":
            raise ValueError(
                "environment.physics_profile must be soft_contact for the MJX-Warp release contract"
            )
        if str(cfg.environment.safety_profile) != "tail_safe":
            raise ValueError(
                "environment.safety_profile must be tail_safe for the MJX-Warp release contract"
            )
        if not bool(cfg.environment.reward.tacinsert.enabled):
            raise ValueError(
                "TacInsert reward must be enabled for the MJX-Warp release contract"
            )
        if not bool(cfg.environment.wrist_wrench.tare_enabled):
            raise ValueError(
                "wrist tare must be enabled for the MJX-Warp release contract"
            )
        supported_noise = {"socket_position"}
        for name, noise in cfg.environment.observation_noise.items():
            if name == "enabled":
                continue
            if name in supported_noise or not bool(noise.enabled):
                continue
            values = (*noise.episode_bias_std, *noise.step_noise_std)
            if any(float(value) != 0.0 for value in values):
                raise ValueError(
                    f"environment observation noise {name} is not supported by "
                    "the MJX-Warp release contract"
                )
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
        if cfg.eval_video.enabled and int(cfg.eval_video.every_timesteps) <= 0:
            raise ValueError("eval_video.every_timesteps must be positive")
        if int(cfg.eval_video.max_evaluations) <= 0:
            raise ValueError("eval_video.max_evaluations must be positive")
        if int(cfg.eval_video.episodes) <= 0:
            raise ValueError("eval_video.episodes must be positive")
        if int(cfg.eval_video.render_episodes) <= 0:
            raise ValueError("eval_video.render_episodes must be positive")
        if int(cfg.eval_video.render_episodes) > int(cfg.eval_video.episodes):
            raise ValueError("eval_video.render_episodes must not exceed eval_video.episodes")
        if str(cfg.eval_video.device) not in {"auto", "cpu", "cuda:0"}:
            raise ValueError("eval_video.device must be auto, cpu, or cuda:0")
        if (
            cfg.eval_video.enabled
            and str(cfg.simulation.backend) == "mjx_warp"
            and str(cfg.eval_video.device) == "cpu"
        ):
            raise ValueError("GPU eval video cannot use CPU rollout")
        if cfg.eval_video.enabled and (
            not bool(cfg.eval_video.asynchronous)
            or int(cfg.eval_video.worker_count) != 1
            or not bool(cfg.eval_video.drain_on_exit)
        ):
            raise ValueError(
                "GPU training videos require one asynchronous worker and drain_on_exit"
            )
        gpu_rollout_size = int(gpu.num_envs_per_device) * int(cfg.algorithm.n_steps)
        if gpu_rollout_size % int(gpu.num_mini_batches) != 0:
            raise ValueError("simulation.gpu per-device rollout must divide evenly across num_mini_batches")
    else:
        if int(cfg.gpu_eval.episodes) <= 0 or int(cfg.gpu_eval.num_envs) <= 0:
            raise ValueError("gpu_eval episodes and num_envs must be positive")
        if int(cfg.gpu_eval.max_steps) <= 0:
            raise ValueError("gpu_eval.max_steps must be positive")
        verification = cfg.gpu_eval.cpu_verification
        if int(verification.episodes) <= 0:
            raise ValueError("gpu_eval.cpu_verification.episodes must be positive")
        if not 0.0 <= float(verification.max_success_gap_percentage_points) <= 100.0:
            raise ValueError(
                "gpu_eval.cpu_verification.max_success_gap_percentage_points must be in [0, 100]"
            )
        release = cfg.gpu_release
        if len(release.seeds) != 3 or len(set(release.seeds)) != 3:
            raise ValueError("gpu_release.seeds must contain three unique seeds")
        if int(release.quick_timesteps) <= 0 or int(release.full_timesteps) < int(
            release.quick_timesteps
        ):
            raise ValueError("gpu_release timestep stages must be positive and ordered")
        if int(release.evaluation_episodes) <= 0:
            raise ValueError("gpu_release.evaluation_episodes must be positive")
        if int(release.quality_gpu_num_envs_per_device) <= 0:
            raise ValueError("gpu_release.quality_gpu_num_envs_per_device must be positive")
        if int(release.quality.bootstrap_resamples) <= 0:
            raise ValueError("gpu_release.quality.bootstrap_resamples must be positive")
        if not 0.0 < float(release.quality.confidence) < 1.0:
            raise ValueError("gpu_release.quality.confidence must be in (0, 1)")
        benchmark = release.benchmark
        if list(benchmark.gpu_device_counts) != [1, 4]:
            raise ValueError("gpu_release.benchmark.gpu_device_counts must be [1, 4]")
        if int(benchmark.repeats) < 3 or int(benchmark.measured_seconds) < 300:
            raise ValueError("gpu_release benchmark requires three five-minute repeats")


def core_training_config(cfg: DictConfig) -> dict[str, Any]:
    data = resolved_config(cfg)
    training = dict(data["training"])
    for key in ("total_timesteps", "max_total_timesteps", "device", "progress_bar"):
        training.pop(key, None)
    return {
        "experiment": data["experiment"],
        "simulation": data["simulation"],
        "training": training,
        "algorithm": data["algorithm"],
        "policy": data["policy"],
        "normalization": data["normalization"],
        "environment": data["environment"],
    }
