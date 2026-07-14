import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.training.single_arm_insert_config import (  # noqa: E402
    CONFIG_DIR,
    compose_single_arm_config,
    validate_config,
)


def test_cpu_backend_remains_the_release_default():
    cfg = compose_single_arm_config("train")

    assert cfg.simulation.backend == "mujoco_cpu"
    assert cfg.simulation.cpu.trainer == "sb3"
    assert cfg.training.num_envs == 64


def test_gpu_backend_composes_with_warp_and_multi_gpu_defaults():
    cfg = compose_single_arm_config(
        "train",
        overrides=["simulation.backend=mjx_warp"],
    )

    assert cfg.simulation.gpu.impl == "warp"
    assert cfg.simulation.gpu.trainer == "rsl_rl"
    assert cfg.simulation.gpu.num_envs_per_device == 4096
    assert cfg.simulation.gpu.num_devices == 4
    assert cfg.simulation.gpu.num_mini_batches == 8
    assert cfg.simulation.gpu.physics.noslip_iterations == 0
    assert cfg.simulation.gpu.physics.naconmax >= 2048
    assert cfg.simulation.gpu.physics.naccdmax >= 1024


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("simulation.backend", "isaacgym", "simulation.backend"),
        ("simulation.gpu.impl", "jax", "simulation.gpu.impl"),
        ("simulation.gpu.num_envs_per_device", 0, "num_envs_per_device"),
        ("simulation.gpu.num_devices", 0, "num_devices"),
        ("simulation.gpu.num_mini_batches", 0, "num_mini_batches"),
        ("simulation.gpu.physics.noslip_iterations", 1, "noslip_iterations"),
    ],
)
def test_gpu_validation_rejects_unsupported_values(path, value, message):
    cfg = compose_single_arm_config("train")
    OmegaConf.update(cfg, path, value)

    with pytest.raises(ValueError, match=message):
        validate_config("train", cfg)


def test_gpu_rollout_must_split_evenly_across_minibatches():
    cfg = compose_single_arm_config("train")
    OmegaConf.update(cfg, "simulation.gpu.num_mini_batches", 7)

    with pytest.raises(ValueError, match="per-device rollout"):
        validate_config("train", cfg)


@pytest.mark.parametrize("field", ["visual", "dynamics"])
def test_gpu_backend_rejects_randomization_not_supported_by_release_contract(field):
    cfg = compose_single_arm_config(
        "train",
        overrides=["simulation.backend=mjx_warp"],
    )
    OmegaConf.update(cfg, f"environment.randomization.{field}.enabled", True)

    with pytest.raises(ValueError, match=f"randomization.{field}"):
        validate_config("train", cfg)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("environment.physics_profile", "current", "physics_profile"),
        ("environment.safety_profile", "current", "safety_profile"),
        ("environment.reward.tacinsert.enabled", False, "TacInsert reward"),
        ("environment.wrist_wrench.tare_enabled", False, "wrist tare"),
    ],
)
def test_gpu_backend_rejects_combinations_outside_active_release_contract(
    path, value, message
):
    cfg = compose_single_arm_config(
        "train", overrides=["simulation.backend=mjx_warp"]
    )
    OmegaConf.update(cfg, path, value)

    with pytest.raises(ValueError, match=message):
        validate_config("train", cfg)


def test_gpu_backend_rejects_unimplemented_nonzero_observation_noise():
    cfg = compose_single_arm_config(
        "train", overrides=["simulation.backend=mjx_warp"]
    )
    cfg.environment.observation_noise.fingertip_position.enabled = True
    cfg.environment.observation_noise.fingertip_position.step_noise_std = [
        0.001,
        0.0,
        0.0,
    ]

    with pytest.raises(ValueError, match="observation noise"):
        validate_config("train", cfg)


def test_gpu_eval_video_rejects_explicit_cpu_rollout():
    cfg = compose_single_arm_config("train")
    OmegaConf.update(cfg, "simulation.backend", "mjx_warp")
    OmegaConf.update(cfg, "eval_video.enabled", True)
    OmegaConf.update(cfg, "eval_video.device", "cpu")

    with pytest.raises(ValueError, match="GPU eval video cannot use CPU rollout"):
        validate_config("train", cfg)


def test_disabled_gpu_eval_video_allows_explicit_cpu_device():
    cfg = compose_single_arm_config("train")
    OmegaConf.update(cfg, "simulation.backend", "mjx_warp")
    OmegaConf.update(cfg, "eval_video.enabled", False)
    OmegaConf.update(cfg, "eval_video.device", "cpu")

    validate_config("train", cfg)


def test_eval_exposes_gpu_primary_and_cpu_verification_defaults():
    cfg = compose_single_arm_config(
        "eval",
        overrides=["simulation.backend=mjx_warp"],
    )

    assert cfg.gpu_eval.episodes == 256
    assert cfg.gpu_eval.num_envs == 256
    assert cfg.gpu_eval.cpu_verification.enabled is True
    assert cfg.gpu_eval.cpu_verification.episodes == 20
    assert cfg.gpu_eval.cpu_verification.max_success_gap_percentage_points == 10.0


def test_single_arm_config_directory_still_contains_exactly_three_yaml_files():
    yaml_files = sorted(path.name for path in CONFIG_DIR.glob("*.yaml"))

    assert yaml_files == ["environment.yaml", "eval.yaml", "train.yaml"]
