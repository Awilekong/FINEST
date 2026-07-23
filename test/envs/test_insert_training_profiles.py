from __future__ import annotations

# ruff: noqa: E402

import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.mjlab.config import resolved_config as resolve_mjlab_config
from envs.rl.sb3.config import structure_single_arm_config


REGULAR_PROFILES = {
    "circle_clearance_0p1mm_episode_noise_1mm_20m",
    "circle_clearance_0p1mm_episode_noise_2mm_20m",
    "circle_clearance_0p1mm_step_noise_4mm_20m",
    "circle_clearance_0p5mm_step_noise_4mm_20m",
    "circle_clearance_2mm_step_noise_4mm_20m",
    "octagon_clearance_2mm_step_noise_4mm_20m",
    "original_round_step_noise_4mm_20m",
    "pentagon_clearance_2mm_step_noise_4mm_20m",
    "square_clearance_2mm_step_noise_4mm_20m",
    "triangle_clearance_2mm_step_noise_4mm_20m",
}
CPU_CONNECTOR_PROFILES = {
    "type_c_reward_v1_yaw_only_step_noise_5m",
    "usb_a_reward_v1_p1_yaw_only_hidden_orientation_step_noise_5m",
    "usb_a_reward_v1_pregrasp_p0_step_noise_20m",
    "usb_a_reward_v1_pregrasp_p1_step_noise_5m",
    "usb_a_reward_v1_yaw_only_step_noise_5m",
    "usb_a_tacinsert_t1_step_noise_5m",
}
MJLAB_CONNECTOR_PROFILES = {"type_c_mjlab_5m", "usb_a_mjlab_5m"}


def _profile_dir(family: str, profile: str) -> Path:
    backend = "mjlab" if profile in MJLAB_CONNECTOR_PROFILES else "sb3"
    return ROOT / "task_config" / family / backend / profile


def _compose_cpu(profile_dir: Path, config_name: str):
    with initialize_config_dir(version_base="1.3", config_dir=str(profile_dir)):
        source = compose(config_name=config_name)
    return structure_single_arm_config(config_name, source)


def _compose_mjlab(profile_dir: Path, config_name: str) -> dict:
    with initialize_config_dir(version_base="1.3", config_dir=str(profile_dir)):
        source = compose(config_name=config_name)
    return resolve_mjlab_config(source, mode=config_name)


def test_profile_catalog_is_complete_and_each_profile_has_three_configs() -> None:
    expected = {
        "regular_shape_insert": REGULAR_PROFILES,
        "usb_a_insert": {
            profile
            for profile in CPU_CONNECTOR_PROFILES | MJLAB_CONNECTOR_PROFILES
            if profile.startswith("usb_a_")
        },
        "type_c_insert": {
            profile
            for profile in CPU_CONNECTOR_PROFILES | MJLAB_CONNECTOR_PROFILES
            if profile.startswith("type_c_")
        },
    }
    for family, profiles in expected.items():
        family_dir = ROOT / "task_config" / family
        actual = {
            path.name
            for backend in ("sb3", "mjlab")
            if (family_dir / backend).is_dir()
            for path in (family_dir / backend).iterdir()
            if path.is_dir()
        }
        assert actual == profiles
        for profile in profiles:
            yaml_files = {path.name for path in _profile_dir(family, profile).glob("*.yaml")}
            assert yaml_files == {"environment.yaml", "eval.yaml", "train.yaml"}


@pytest.mark.parametrize("profile", sorted(REGULAR_PROFILES))
def test_regular_shape_profiles_compose_for_training_and_evaluation(profile: str) -> None:
    profile_dir = _profile_dir("regular_shape_insert", profile)
    _compose_cpu(profile_dir, "train")
    _compose_cpu(profile_dir, "eval")


@pytest.mark.parametrize("profile", sorted(CPU_CONNECTOR_PROFILES))
def test_cpu_connector_profiles_compose_for_training_and_evaluation(profile: str) -> None:
    family = "usb_a_insert" if profile.startswith("usb_a_") else "type_c_insert"
    profile_dir = _profile_dir(family, profile)
    _compose_cpu(profile_dir, "train")
    _compose_cpu(profile_dir, "eval")


@pytest.mark.parametrize("profile", sorted(MJLAB_CONNECTOR_PROFILES))
def test_mjlab_connector_profiles_use_the_current_product_contract(profile: str) -> None:
    family = "usb_a_insert" if profile.startswith("usb_a_") else "type_c_insert"
    profile_dir = _profile_dir(family, profile)
    train = _compose_mjlab(profile_dir, "train")
    evaluation = _compose_mjlab(profile_dir, "eval")

    assert train["training"]["total_timesteps"] == 5_000_000
    assert train["runtime"]["num_envs"] == 256
    assert train["environment"]["reward"]["tacinsert"]["action_penalty_scale"] == 0.3
    assert train["environment"]["observation_noise"]["socket_position"][
        "step_noise_std"
    ] == [0.004, 0.004, 0.004]
    assert evaluation["evaluation"]["episodes"] == 1_024


def test_regular_reference_profile_preserves_xwg_training_values() -> None:
    cfg = _compose_cpu(
        _profile_dir(
            "regular_shape_insert", "circle_clearance_0p5mm_step_noise_4mm_20m"
        ),
        "train",
    )

    assert cfg.training.total_timesteps == 20_000_000
    assert cfg.training.num_envs == 32
    assert cfg.eval_video.enabled is False
    assert cfg.environment.observation_noise.socket_position.step_noise_std == [
        0.004,
        0.004,
        0.004,
    ]
    assert cfg.environment.reward.tacinsert.yaw_alignment.enabled is False


def test_connector_reward_lineages_remain_distinct() -> None:
    family = "usb_a_insert"
    p0 = _compose_cpu(
        _profile_dir(family, "usb_a_reward_v1_pregrasp_p0_step_noise_20m"),
        "train",
    )
    p1 = _compose_cpu(
        _profile_dir(family, "usb_a_reward_v1_pregrasp_p1_step_noise_5m"),
        "train",
    )
    hidden_yaw = _compose_cpu(
        _profile_dir(
            family,
            "usb_a_reward_v1_p1_yaw_only_hidden_orientation_step_noise_5m",
        ),
        "train",
    )
    tacinsert_t1 = _compose_cpu(
        _profile_dir(family, "usb_a_tacinsert_t1_step_noise_5m"),
        "train",
    )

    assert p0.environment.reward.tacinsert.action_penalty_scale == 0.3
    assert p0.environment.reward.tacinsert.yaw_alignment.enabled is False
    assert p1.environment.reward.tacinsert.action_penalty_scale == 0.15
    assert p1.environment.reward.tacinsert.yaw_alignment.enabled is False
    assert hidden_yaw.environment.reward.tacinsert.action_penalty_scale == 0.15
    assert hidden_yaw.environment.reward.tacinsert.yaw_alignment.enabled is True
    assert hidden_yaw.environment.tacinsert_observation.relative_quaternion_enabled is False
    assert tacinsert_t1.environment.tacinsert_observation.relative_quaternion_enabled is True
    assert tacinsert_t1.environment.reward.tacinsert.yaw_alignment.mode == "tacinsert_squashing"
    assert tacinsert_t1.environment.reward.tacinsert.yaw_alignment.scale == 2.0
    assert tacinsert_t1.environment.reward.tacinsert.yaw_alignment.z_gate_enabled is True
    assert (
        tacinsert_t1.environment.reward.tacinsert.yaw_alignment.milestone_gate_enabled
        is True
    )
