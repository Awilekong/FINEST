from __future__ import annotations

# ruff: noqa: E402

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.mjlab.config import (
    resolved_config as resolve_mjlab_config,
    training_recipe,
)
from envs.rl.common.profile import compose_profile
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
    "type_c_phase_episode_noise_5deg_5m",
    "usb_a_phase_episode_noise_5deg_5m",
    "usb_a_phase_episode_noise_5deg_action_penalty_0p30_20m",
    "usb_a_phase_episode_noise_5deg_action_penalty_0p15_5m",
}
MJLAB_CONNECTOR_PROFILES = {
    "type_c_phase_episode_noise_5deg_5m",
    "type_c_state_reward_phase_noise_0deg_5m",
    "usb_a_phase_episode_noise_5deg_5m",
    "usb_a_state_reward_phase_noise_0deg_5m",
}


def _profile_dir(family: str, profile: str, *, backend: str = "sb3") -> Path:
    return ROOT / "config" / family / backend / profile


def _compose_cpu(profile_dir: Path, config_name: str):
    _, source = compose_profile(profile_dir / f"{config_name}.yaml")
    return structure_single_arm_config(config_name, source)


def _compose_mjlab(profile_dir: Path, config_name: str) -> dict:
    _, source = compose_profile(profile_dir / f"{config_name}.yaml")
    return resolve_mjlab_config(source, mode=config_name)


def test_profile_catalog_is_complete_and_each_profile_has_three_configs() -> None:
    expected = {
        ("regular_insert", "sb3"): REGULAR_PROFILES
        | {"default", "default_grasp_then_insert"},
        ("regular_insert", "mjlab"): {
            "default",
            "default_grasp_then_insert",
        },
        ("connector_insert", "sb3"): CPU_CONNECTOR_PROFILES,
        ("connector_insert", "mjlab"): MJLAB_CONNECTOR_PROFILES,
        ("charger_insert", "sb3"): {"default"},
        ("charger_insert", "mjlab"): {"default", "tabletop_fixed_v1"},
        ("gear_insert", "sb3"): {"default"},
        ("gear_insert", "mjlab"): {"default"},
        ("gear_assembly", "sb3"): {"default"},
        ("gear_assembly", "mjlab"): {"default"},
    }
    for (family, backend), profiles in expected.items():
        backend_dir = ROOT / "config" / family / backend
        actual = {
            path.name
            for path in backend_dir.iterdir()
            if path.is_dir()
        }
        assert actual == profiles
        for profile in profiles:
            yaml_files = {
                path.name
                for path in _profile_dir(
                    family, profile, backend=backend
                ).glob("*.yaml")
            }
            assert yaml_files == {"environment.yaml", "eval.yaml", "train.yaml"}


@pytest.mark.parametrize("profile", sorted(REGULAR_PROFILES))
def test_regular_shape_profiles_compose_for_training_and_evaluation(
    profile: str,
) -> None:
    profile_dir = _profile_dir("regular_insert", profile)
    _compose_cpu(profile_dir, "train")
    _compose_cpu(profile_dir, "eval")


@pytest.mark.parametrize("profile", sorted(CPU_CONNECTOR_PROFILES))
def test_cpu_connector_profiles_compose_for_training_and_evaluation(
    profile: str,
) -> None:
    profile_dir = _profile_dir("connector_insert", profile)
    _compose_cpu(profile_dir, "train")
    _compose_cpu(profile_dir, "eval")


@pytest.mark.parametrize("profile", sorted(MJLAB_CONNECTOR_PROFILES))
def test_mjlab_connector_profiles_use_the_current_product_contract(
    profile: str,
) -> None:
    profile_dir = _profile_dir("connector_insert", profile, backend="mjlab")
    train = _compose_mjlab(profile_dir, "train")
    evaluation = _compose_mjlab(profile_dir, "eval")

    assert train["training"]["total_timesteps"] == 5_000_000
    assert train["runtime"]["num_envs"] == 256
    assert train["environment"]["reward"]["tacinsert"]["action_penalty_scale"] == 0.3
    assert train["environment"]["observation_noise"]["socket_position"][
        "step_noise_std"
    ] == [0.004, 0.004, 0.004]
    expected_phase_noise = (
        0.0 if "phase_noise_0deg" in profile else 0.08726646259971647
    )
    assert train["environment"]["observation_noise"]["relative_yaw"][
        "episode_bias_std"
    ] == [pytest.approx(expected_phase_noise)]
    assert train["environment"]["phase_observation"]["phase_source"] == "peg"
    reward = train["environment"]["reward"]["tacinsert"]
    assert reward["orientation"]["mode"] == "squashed_phase_error"
    assert reward["orientation"]["scale"] == 2.0
    assert reward["phase_gating"]["mode"] == "threshold"
    assert reward["phase_gating"]["z_gate_threshold_deg"] == 5.0
    assert reward["phase_gating"]["milestone_threshold_deg"] == 3.0
    assert evaluation["evaluation"]["episodes"] == 1_024


@pytest.mark.parametrize(
    ("task", "asset_id", "held_mass"),
    [
        ("charger", "charger_z_v1", 0.064125),
        ("gear", "native_z_involute_gear_recess_v1", None),
    ],
)
def test_specialized_mjlab_profiles_use_calibrated_assets(
    task: str,
    asset_id: str,
    held_mass: float | None,
) -> None:
    profile_dir = _profile_dir(f"{task}_insert", "default", backend="mjlab")
    train = _compose_mjlab(profile_dir, "train")
    evaluation = _compose_mjlab(profile_dir, "eval")

    assert train["environment"]["task_id"] == f"{task}_insert"
    assert train["environment"]["asset_id"] == asset_id
    assert train["environment"]["held_peg_mass"] == held_mass
    assert train["training"]["total_timesteps"] == 5_000_000
    assert train["runtime"]["num_envs"] == 256
    assert evaluation["evaluation"]["episodes"] == 1_024


def test_charger_tabletop_fixed_profile_matches_legacy_training_topology() -> None:
    profile_dir = _profile_dir(
        "charger_insert", "tabletop_fixed_v1", backend="mjlab"
    )
    train = _compose_mjlab(profile_dir, "train")
    evaluation = _compose_mjlab(profile_dir, "eval")

    assert train["runtime"]["num_envs"] == 80
    assert train["training"]["total_timesteps"] == 30_000_000
    assert train["training"]["recipe"] == "charger_legacy_parity_v1"
    recipe = training_recipe(train)
    assert recipe.learning_rate == pytest.approx(1.0e-4)
    assert recipe.desired_kl == pytest.approx(8.0e-3)
    assert recipe.entropy_coef == 0.0
    assert recipe.value_loss_coef == 1.0
    assert evaluation["evaluation"]["episodes"] == 256


def test_gear_assembly_profiles_preserve_the_source_training_contract() -> None:
    cpu_dir = _profile_dir("gear_assembly", "default")
    cpu = _compose_cpu(cpu_dir, "train")
    gpu_dir = _profile_dir("gear_assembly", "default", backend="mjlab")
    gpu = _compose_mjlab(gpu_dir, "train")
    evaluation = _compose_mjlab(gpu_dir, "eval")

    assert cpu.environment.task_id == "gear_assembly"
    assert cpu.environment.asset_id == "factory_gear_assembly_v1"
    assert cpu.training.total_timesteps == 20_000_000
    assert cpu.training.max_total_timesteps == 20_000_000
    assert cpu.environment.gripper_hold_width == 0.016
    assert gpu["environment"]["task_id"] == "gear_assembly"
    assert gpu["environment"]["asset_id"] == "factory_gear_assembly_v1"
    assert gpu["training"]["total_timesteps"] == 20_000_000
    assert gpu["runtime"]["num_envs"] == 512
    assert evaluation["evaluation"]["episodes"] == 1_024


def test_regular_reference_profile_preserves_xwg_training_values() -> None:
    cfg = _compose_cpu(
        _profile_dir("regular_insert", "circle_clearance_0p5mm_step_noise_4mm_20m"),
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
    assert cfg.environment.reward.tacinsert.phase_gating.z_gate_enabled is True


def test_connector_profiles_share_phase_contract_and_keep_action_ablation() -> None:
    family = "connector_insert"
    p0 = _compose_cpu(
        _profile_dir(
            family,
            "usb_a_phase_episode_noise_5deg_action_penalty_0p30_20m",
        ),
        "train",
    )
    p1 = _compose_cpu(
        _profile_dir(
            family,
            "usb_a_phase_episode_noise_5deg_action_penalty_0p15_5m",
        ),
        "train",
    )

    assert p0.environment.reward.tacinsert.action_penalty_scale == 0.3
    assert p1.environment.reward.tacinsert.action_penalty_scale == 0.15
    for cfg in (p0, p1):
        assert cfg.environment.phase_observation.phase_source == "peg"
        assert cfg.environment.observation_noise.relative_yaw.enabled is True
        assert cfg.environment.observation_noise.relative_yaw.episode_bias_std == [
            pytest.approx(0.08726646259971647)
        ]
        assert cfg.environment.reward.tacinsert.phase_gating.z_gate_enabled is True
        assert (
            cfg.environment.reward.tacinsert.phase_gating.mode
            == "threshold"
        )
        assert (
            cfg.environment.reward.tacinsert.orientation.mode
            == "squashed_phase_error"
        )
        assert cfg.environment.reward.tacinsert.orientation.scale == 2.0
        assert (
            cfg.environment.reward.tacinsert.phase_gating.milestone_gate_enabled
            is True
        )
