import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import ConfigAttributeError


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.training.single_arm_insert_config import (
    CONFIG_DIR,
    compose_single_arm_config,
    core_training_config,
    resolved_config,
    validate_config,
)


def test_train_composes_single_arm_ppo_defaults():
    cfg = compose_single_arm_config("train")

    assert cfg.experiment.name == "single_arm_insert_ppo"
    assert cfg.training.total_timesteps == 30_000_000
    assert cfg.training.num_envs == 64
    assert cfg.algorithm.learning_rate == 1.0e-4
    assert cfg.environment.physics_profile == "soft_contact"
    assert cfg.environment.safety_profile == "tail_safe"
    assert cfg.environment.held_peg_mass == 0.064125
    assert cfg.environment.observation_noise.socket_position.episode_bias_std == [0.001, 0.001, 0.001]
    assert cfg.environment.observation_noise.socket_position.step_noise_std == [0.0, 0.0, 0.0]
    assert cfg.eval_video.every_timesteps == 1_000_000
    assert cfg.eval_video.max_evaluations == 30
    assert cfg.wandb.mode == "offline"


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


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("environment.randomization.reset.table_height.high", -0.1, "table_height"),
        ("wandb.mode", "sometimes", "wandb.mode"),
        ("eval_video.every_timesteps", 0, "eval_video.every_timesteps"),
        ("policy.activation", "sigmoid", "policy.activation"),
    ],
)
def test_train_validation_rejects_invalid_config_values(path, value, message):
    cfg = compose_single_arm_config("train")
    OmegaConf.update(cfg, path, value)

    with pytest.raises(ValueError, match=message):
        validate_config("train", cfg)
