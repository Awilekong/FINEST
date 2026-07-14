# ruff: noqa: E402

import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import ConfigAttributeError


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.training.single_arm_insert_config import (
    CONFIG_DIR,
    EvalVideoConfig,
    TacInsertObservationConfig,
    compose_single_arm_config,
    core_training_config,
    resolved_config,
    validate_config,
)
import dexjoco.training.single_arm_insert_config as config_module


def test_structured_tacinsert_observation_defaults_to_release_contract():
    assert TacInsertObservationConfig().relative_quaternion_enabled is False


def test_train_composes_single_arm_ppo_defaults():
    cfg = compose_single_arm_config("train")

    assert cfg.experiment.name == "2mm_std_episode_noise"
    assert cfg.training.total_timesteps == 30_000_000
    assert cfg.training.num_envs == 64
    assert cfg.algorithm.batch_size == 512
    assert cfg.algorithm.learning_rate == 1.0e-4
    assert cfg.algorithm.target_kl is None
    assert cfg.algorithm.clip_range_vf == 0.2
    assert cfg.algorithm.vf_coef == 1.0
    assert cfg.algorithm.ent_coef == 0.0
    assert cfg.algorithm.max_grad_norm == 1.0
    assert cfg.algorithm.lr_schedule.type == "kl_adaptive"
    assert cfg.algorithm.lr_schedule.kl_threshold == 0.008
    assert cfg.algorithm.lr_schedule.factor == 1.5
    assert cfg.algorithm.lr_schedule.min_learning_rate == 1.0e-5
    assert cfg.algorithm.lr_schedule.max_learning_rate == 3.0e-4
    assert cfg.environment.physics_profile == "soft_contact"
    assert cfg.environment.safety_profile == "tail_safe"
    assert cfg.environment.held_peg_mass == 0.064125
    assert cfg.environment.observation_noise.socket_position.episode_bias_std == [0.002, 0.002, 0.002]
    assert cfg.environment.observation_noise.socket_position.step_noise_std == [0.0, 0.0, 0.0]
    assert cfg.environment.wrist_wrench.actor_observation_enabled is True
    assert cfg.environment.wrist_wrench.critic_state_enabled is True
    assert cfg.environment.wrist_wrench.ema_alpha == 0.25
    assert cfg.environment.tacinsert_observation.relative_quaternion_enabled is False
    assert cfg.environment.reward.tacinsert.enabled is True
    assert cfg.environment.reward.tacinsert.force_limit.enabled is True
    assert cfg.environment.reward.tacinsert.force_limit.threshold_n == 30.0
    assert cfg.policy.recurrent.enabled is True
    assert cfg.policy.recurrent.hidden_size == 1024
    assert cfg.policy.recurrent.num_layers == 2
    assert cfg.policy.recurrent.layer_norm is True
    assert cfg.policy.asymmetric.enabled is True
    assert len(cfg.policy.asymmetric.critic_state_order) == 20
    assert cfg.policy.log_std_init == 0.0
    assert cfg.policy.use_sde is False
    assert "algo" not in cfg.training
    assert cfg.eval_video.every_timesteps == 1_000_000
    assert cfg.eval_video.max_evaluations == 30
    assert cfg.eval_video.overlay_enabled is True
    assert cfg.wandb.mode == "offline"


def test_train_eval_video_defaults_define_backend_and_render_count():
    cfg = compose_single_arm_config("train")
    defaults = EvalVideoConfig()

    assert defaults.device == cfg.eval_video.device == "auto"
    assert defaults.render_episodes == cfg.eval_video.render_episodes == 1


@pytest.mark.parametrize(
    ("simulation_backend", "expected"),
    [("mujoco_cpu", "cpu"), ("mjx_warp", "cuda:0")],
)
def test_resolve_eval_video_auto_device_uses_simulation_backend(
    simulation_backend, expected
):
    assert (
        config_module.resolve_eval_video_device(simulation_backend, "auto")
        == expected
    )


def test_resolve_eval_video_explicit_device_is_unchanged():
    assert config_module.resolve_eval_video_device("mujoco_cpu", "cuda:0") == "cuda:0"


def test_resolve_eval_video_device_rejects_unknown_backend():
    with pytest.raises(ValueError, match="simulation backend"):
        config_module.resolve_eval_video_device("unknown", "auto")


def test_config_directory_contains_only_three_yaml_files():
    yaml_files = sorted(path.relative_to(CONFIG_DIR).as_posix() for path in CONFIG_DIR.rglob("*.yaml"))

    assert yaml_files == ["environment.yaml", "eval.yaml", "train.yaml"]


@pytest.mark.parametrize("config_name", ["train", "eval"])
def test_all_hydra_entrypoint_configs_compose(config_name):
    cfg = compose_single_arm_config(config_name)
    validate_config(config_name, cfg)
    assert resolved_config(cfg)


def test_eval_config_contains_all_non_training_workflows():
    cfg = compose_single_arm_config("eval")

    assert cfg.environment.task_id == "bimanual_assembly_single"
    assert cfg.eval.overlay_enabled is True
    assert cfg.matrix_eval.rows == 3
    assert cfg.sweep.episodes == 1
    assert cfg.diagnostics.phases == ["A", "B", "C", "D"]
    assert cfg.phase_e_train.total_timesteps == 250_000


def test_config_is_structured_and_rejects_unknown_keys():
    cfg = compose_single_arm_config("train")

    with pytest.raises(ConfigAttributeError):
        OmegaConf.update(cfg, "training.unknown_option", 1)


def test_core_training_config_excludes_allowed_resume_changes():
    cfg = compose_single_arm_config("train")
    baseline = core_training_config(cfg)
    changed = OmegaConf.create(resolved_config(cfg))
    changed.training.total_timesteps = 1_000_000
    changed.training.device = "cpu"
    changed.eval_video.episodes = 5
    changed.checkpoint.every_timesteps = 10_000

    assert core_training_config(changed) == baseline


def test_validation_rejects_wrong_noise_vector_length():
    cfg = compose_single_arm_config("train")
    OmegaConf.set_struct(cfg, False)
    cfg.environment.observation_noise.linear_velocity.step_noise_std = [0.1, 0.1]

    with pytest.raises(ValueError, match="linear_velocity.step_noise_std"):
        validate_config("train", cfg)


def test_validation_rejects_wrong_wrist_wrench_noise_vector_length():
    cfg = compose_single_arm_config("train")
    OmegaConf.set_struct(cfg, False)
    cfg.environment.observation_noise.wrist_wrench.step_noise_std = [0.1] * 5

    with pytest.raises(ValueError, match="wrist_wrench.step_noise_std"):
        validate_config("train", cfg)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("environment.randomization.reset.table_height.high", -0.1, "table_height"),
        ("wandb.mode", "sometimes", "wandb.mode"),
        ("eval_video.every_timesteps", 0, "eval_video.every_timesteps"),
        ("eval_video.episodes", 0, "eval_video.episodes"),
        ("eval_video.render_episodes", 0, "eval_video.render_episodes"),
        ("eval_video.device", "cuda", "eval_video.device"),
        ("policy.activation", "sigmoid", "policy.activation"),
        ("environment.wrist_wrench.ema_alpha", 1.1, "ema_alpha"),
        ("environment.reward.tacinsert.force_limit.threshold_n", -1.0, "threshold_n"),
        ("policy.recurrent.hidden_size", 0, "hidden_size"),
        ("policy.recurrent.num_layers", 0, "num_layers"),
        ("policy.actor_layers", [], "actor_layers"),
        ("policy.critic_layers", [64, 0], "critic_layers"),
        ("policy.asymmetric.critic_state_order", ["fingertip_pos", "fingertip_pos"], "critic_state_order"),
        ("algorithm.lr_schedule.type", "cosine", "lr_schedule.type"),
        ("algorithm.lr_schedule.kl_threshold", 0.0, "kl_threshold"),
        ("algorithm.lr_schedule.factor", 1.0, "factor"),
        ("algorithm.lr_schedule.min_learning_rate", 0.001, "learning-rate bounds"),
    ],
)
def test_train_validation_rejects_invalid_config_values(path, value, message):
    cfg = compose_single_arm_config("train")
    OmegaConf.update(cfg, path, value)

    with pytest.raises(ValueError, match=message):
        validate_config("train", cfg)


def test_constant_learning_rate_ignores_adaptive_only_bounds():
    cfg = compose_single_arm_config("train")
    OmegaConf.set_readonly(cfg, False)
    cfg.algorithm.learning_rate = 1.0e-3
    cfg.algorithm.lr_schedule.type = "constant"
    cfg.algorithm.lr_schedule.kl_threshold = 0.0
    cfg.algorithm.lr_schedule.factor = 1.0
    validate_config("train", cfg)


def test_train_validation_rejects_more_render_episodes_than_eval_episodes():
    cfg = compose_single_arm_config("train")
    OmegaConf.update(cfg, "eval_video.episodes", 2)
    OmegaConf.update(cfg, "eval_video.render_episodes", 3)

    with pytest.raises(ValueError, match="render_episodes"):
        validate_config("train", cfg)


def test_train_validation_allows_rendering_every_eval_episode():
    cfg = compose_single_arm_config("train")
    cfg.eval_video.episodes = 2
    cfg.eval_video.render_episodes = 2

    validate_config("train", cfg)


def test_cpu_eval_video_allows_explicit_cpu_device():
    cfg = compose_single_arm_config("train")
    cfg.eval_video.enabled = True
    cfg.eval_video.device = "cpu"

    validate_config("train", cfg)
