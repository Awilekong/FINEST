from __future__ import annotations

# ruff: noqa: E402 -- repository-root imports follow the explicit sys.path setup.

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.common.profile import compose_profile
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
    "type_c_phase_episode_noise_5deg_5m",
    "usb_a_phase_episode_noise_5deg_5m",
    "usb_a_phase_episode_noise_5deg_action_penalty_0p30_20m",
    "usb_a_phase_episode_noise_5deg_action_penalty_0p15_5m",
}
MJLAB_CONNECTOR_5M_PROFILES = {
    "type_c_phase_episode_noise_5deg_5m",
    "type_c_state_reward_phase_noise_0deg_5m",
    "usb_a_phase_episode_noise_5deg_5m",
    "usb_a_state_reward_phase_noise_0deg_5m",
}
MJLAB_CONNECTOR_30M_PROFILES = {
    "type_c_episode_noise_2mm_30m",
    "usb_a_episode_noise_2mm_30m",
    "usb_a_state_reward_phase_noise_0deg_30m",
}
MJLAB_CONNECTOR_PERIODIC_ENTRY_30M_PROFILES = {
    "type_c_episode_noise_2mm_periodic_entry_30m",
    "usb_a_episode_noise_2mm_periodic_entry_30m",
}
MJLAB_CONNECTOR_PERIODIC_ENTRY_10M_PROFILES = {
    "usb_a_episode_noise_2mm_periodic_entry_action005_10m",
}
MJLAB_CONNECTOR_ACTION_10M_PROFILES = {
    "usb_a_episode_noise_2mm_original_reward_action005_10m",
}
MJLAB_CONNECTOR_STAGED_PRECISION_30M_PROFILES = {
    "usb_a_episode_noise_2mm_staged_precision_30m",
}
MJLAB_CONNECTOR_STAGED_PRECISION_ACTION_10M_PROFILES = {
    "usb_a_episode_noise_2mm_staged_precision_action010_10m",
}
MJLAB_CONNECTOR_STAGED_SPLIT_GATE_30M_PROFILES = {
    "type_c_epnoise_0p5mm_yaw2deg_staged_split_gate_30m",
    "usb_a_epnoise_0p5mm_yaw2deg_staged_split_gate_30m",
}
MJLAB_CONNECTOR_PROFILES = (
    MJLAB_CONNECTOR_5M_PROFILES
    | MJLAB_CONNECTOR_30M_PROFILES
    | MJLAB_CONNECTOR_PERIODIC_ENTRY_30M_PROFILES
    | MJLAB_CONNECTOR_PERIODIC_ENTRY_10M_PROFILES
    | MJLAB_CONNECTOR_ACTION_10M_PROFILES
    | MJLAB_CONNECTOR_STAGED_PRECISION_30M_PROFILES
    | MJLAB_CONNECTOR_STAGED_PRECISION_ACTION_10M_PROFILES
    | MJLAB_CONNECTOR_STAGED_SPLIT_GATE_30M_PROFILES
)
MJLAB_REGULAR_EPISODE_NOISE_PROFILES = {
    "circle_clearance_2mm_episode_noise_2mm_30m": (
        "circle_clearance_2mm_rect_fixture_rlscale1p5_v2"
    ),
    "square_clearance_2mm_episode_noise_2mm_30m": (
        "square_clearance_2mm_rect_fixture_rlscale1p5_v2"
    ),
    "triangle_clearance_2mm_episode_noise_2mm_30m": (
        "triangle_upright_clearance_2mm_rect_fixture_rlscale1p5_v2"
    ),
    "pentagon_clearance_2mm_episode_noise_2mm_30m": (
        "pentagon_clearance_2mm_rect_fixture_rlscale1p5_v2"
    ),
    "octagon_clearance_2mm_episode_noise_2mm_30m": (
        "octagon_clearance_2mm_rect_fixture_rlscale1p5_v2"
    ),
    "circle_clearance_2mm_episode_noise_4mm_30m": (
        "circle_clearance_2mm_rect_fixture_rlscale1p5_v2"
    ),
    "square_clearance_2mm_episode_noise_4mm_30m": (
        "square_clearance_2mm_rect_fixture_rlscale1p5_v2"
    ),
    "triangle_clearance_2mm_episode_noise_4mm_30m": (
        "triangle_upright_clearance_2mm_rect_fixture_rlscale1p5_v2"
    ),
    "pentagon_clearance_2mm_episode_noise_4mm_30m": (
        "pentagon_clearance_2mm_rect_fixture_rlscale1p5_v2"
    ),
    "octagon_clearance_2mm_episode_noise_4mm_30m": (
        "octagon_clearance_2mm_rect_fixture_rlscale1p5_v2"
    ),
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
        ("regular_insert", "mjlab"): set(
            MJLAB_REGULAR_EPISODE_NOISE_PROFILES
        ) | {
            "default",
            "default_grasp_then_insert",
        },
        ("connector_insert", "sb3"): CPU_CONNECTOR_PROFILES,
        ("connector_insert", "mjlab"): MJLAB_CONNECTOR_PROFILES,
        ("charger_insert", "sb3"): {"default"},
        ("charger_insert", "mjlab"): {"default"},
        ("gear_insert", "sb3"): {"default"},
        ("gear_insert", "mjlab"): {"default"},
        ("gear_assembly", "sb3"): {"default"},
        ("gear_assembly", "mjlab"): {"default"},
    }
    for (family, backend), required_profiles in expected.items():
        backend_dir = ROOT / "config" / family / backend
        actual = {
            path.name
            for path in backend_dir.iterdir()
            if path.is_dir()
        }
        assert required_profiles <= actual
        for profile in actual:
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


@pytest.mark.parametrize("profile", sorted(MJLAB_CONNECTOR_5M_PROFILES))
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


@pytest.mark.parametrize(
    ("profile", "asset_id"),
    sorted(MJLAB_REGULAR_EPISODE_NOISE_PROFILES.items()),
)
def test_regular_mjlab_episode_noise_profiles_use_explicit_schedule(
    profile: str,
    asset_id: str,
) -> None:
    profile_dir = _profile_dir(
        "regular_insert",
        profile,
        backend="mjlab",
    )
    train = _compose_mjlab(profile_dir, "train")

    assert train["environment"]["asset_id"] == asset_id
    socket_noise = train["environment"]["observation_noise"]["socket_position"]
    episode_noise_m = 0.002 if "episode_noise_2mm" in profile else 0.004
    assert socket_noise["episode_bias_std"] == [episode_noise_m] * 3
    assert socket_noise["step_noise_std"] == [0.0, 0.0, 0.0]
    assert train["runtime"] == {"seed": 0, "gpu_ids": [0], "num_envs": 256}
    assert train["training"]["total_timesteps"] == 30_000_000
    assert train["training"]["checkpoint_every_timesteps"] == 1_000_000
    assert train["evaluation"] == {
        "enabled": True,
        "evaluations_per_training": 10,
        "milestone_timesteps": [
            5_000_000,
            10_000_000,
            15_000_000,
            20_000_000,
            25_000_000,
            26_000_000,
            27_000_000,
            28_000_000,
            29_000_000,
            30_000_000,
        ],
    }
    assert train["video"]["enabled"] is True


@pytest.mark.parametrize(
    ("profile", "asset_id"),
    [
        (
            "usb_a_episode_noise_2mm_30m",
            "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
        ),
        (
            "type_c_episode_noise_2mm_30m",
            "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
        ),
    ],
)
def test_connector_mjlab_episode_noise_2mm_profiles_use_explicit_schedule(
    profile: str,
    asset_id: str,
) -> None:
    train = _compose_mjlab(
        _profile_dir("connector_insert", profile, backend="mjlab"),
        "train",
    )

    assert train["environment"]["asset_id"] == asset_id
    noise = train["environment"]["observation_noise"]
    assert noise["socket_position"]["episode_bias_std"] == [0.002] * 3
    assert noise["socket_position"]["step_noise_std"] == [0.0] * 3
    assert noise["relative_yaw"]["episode_bias_std"] == pytest.approx(
        [0.08726646259971647]
    )
    assert noise["relative_yaw"]["step_noise_std"] == [0.0]
    reward = train["environment"]["reward"]["tacinsert"]
    orientation = reward["orientation"]
    assert orientation["mode"] == "squashed_phase_error"
    assert orientation.get("entry_gate_enabled", False) is False
    phase = reward["phase_gating"]
    assert phase["mode"] == "threshold"
    assert phase["milestone_gate_mode"] == "threshold"
    assert phase["milestone_threshold_deg"] == pytest.approx(3.0)
    assert train["runtime"] == {"seed": 0, "gpu_ids": [0], "num_envs": 256}
    assert train["training"]["total_timesteps"] == 30_000_000
    assert train["training"]["checkpoint_every_timesteps"] == 1_000_000
    assert train["evaluation"]["milestone_timesteps"] == [
        5_000_000,
        10_000_000,
        15_000_000,
        20_000_000,
        25_000_000,
        26_000_000,
        27_000_000,
        28_000_000,
        29_000_000,
        30_000_000,
    ]
    assert train["video"]["enabled"] is True


@pytest.mark.parametrize(
    ("profile", "asset_id", "entry_start_m", "entry_full_m"),
    [
        (
            "usb_a_episode_noise_2mm_periodic_entry_30m",
            "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
            0.008,
            0.002,
        ),
        (
            "type_c_episode_noise_2mm_periodic_entry_30m",
            "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
            0.005,
            0.001,
        ),
    ],
)
def test_connector_periodic_entry_profiles_evaluate_every_million_steps(
    profile: str,
    asset_id: str,
    entry_start_m: float,
    entry_full_m: float,
) -> None:
    train = _compose_mjlab(
        _profile_dir("connector_insert", profile, backend="mjlab"),
        "train",
    )

    assert train["environment"]["asset_id"] == asset_id
    reward = train["environment"]["reward"]["tacinsert"]
    orientation = reward["orientation"]
    assert orientation["entry_gate_enabled"] is True
    assert orientation["entry_gate_start_height_m"] == pytest.approx(
        entry_start_m
    )
    assert orientation["entry_gate_full_height_m"] == pytest.approx(
        entry_full_m
    )
    phase = reward["phase_gating"]
    assert phase["mode"] == "periodic_smooth"
    assert phase["z_gate_fine_weight"] == pytest.approx(0.2)
    assert phase["milestone_gate_mode"] == "threshold"
    assert phase["milestone_threshold_deg"] == pytest.approx(3.0)
    assert train["training"]["checkpoint_every_timesteps"] == 1_000_000
    assert train["evaluation"]["evaluations_per_training"] == 30
    assert train["evaluation"]["milestone_timesteps"] == [
        step * 1_000_000 for step in range(1, 31)
    ]
    assert train["video"]["enabled"] is True


def test_usb_periodic_entry_action005_profile_runs_ten_million_steps() -> None:
    profile = "usb_a_episode_noise_2mm_periodic_entry_action005_10m"
    train = _compose_mjlab(
        _profile_dir("connector_insert", profile, backend="mjlab"),
        "train",
    )

    reward = train["environment"]["reward"]["tacinsert"]
    assert reward["action_penalty_scale"] == pytest.approx(0.05)
    assert reward["action_gradient_penalty_scale"] == pytest.approx(0.10)
    assert train["training"]["total_timesteps"] == 10_000_000
    assert train["training"]["checkpoint_every_timesteps"] == 1_000_000
    assert train["evaluation"]["milestone_timesteps"] == [
        step * 1_000_000 for step in range(1, 11)
    ]
    assert train["video"]["enabled"] is True


def test_usb_original_reward_action005_profile_is_action_only_ablation() -> None:
    profile = "usb_a_episode_noise_2mm_original_reward_action005_10m"
    train = _compose_mjlab(
        _profile_dir("connector_insert", profile, backend="mjlab"),
        "train",
    )

    reward = train["environment"]["reward"]["tacinsert"]
    assert reward["action_penalty_scale"] == pytest.approx(0.05)
    assert reward["action_gradient_penalty_scale"] == pytest.approx(0.10)
    assert reward["orientation"].get("entry_gate_enabled", False) is False
    assert reward["phase_gating"]["mode"] == "threshold"
    assert reward["phase_gating"]["z_gate_threshold_deg"] == pytest.approx(5.0)
    assert train["runtime"] == {"seed": 0, "gpu_ids": [1], "num_envs": 256}
    assert train["training"]["total_timesteps"] == 10_000_000
    assert train["training"]["checkpoint_every_timesteps"] == 1_000_000
    assert train["evaluation"]["milestone_timesteps"] == [
        step * 1_000_000 for step in range(1, 11)
    ]
    assert train["video"]["enabled"] is True


def test_usb_staged_precision_profile_uses_normalized_z_progress() -> None:
    profile = "usb_a_episode_noise_2mm_staged_precision_30m"
    train = _compose_mjlab(
        _profile_dir("connector_insert", profile, backend="mjlab"),
        "train",
    )

    noise = train["environment"]["observation_noise"]
    assert noise["socket_position"]["episode_bias_std"] == [0.002] * 3
    assert noise["socket_position"]["step_noise_std"] == [0.0] * 3
    reward = train["environment"]["reward"]["tacinsert"]
    assert reward["xy_dist_coef"] == pytest.approx([500.0, 2.0])
    assert reward["xy_dist_scale"] == pytest.approx(2.0)
    assert reward["xy_fine_dist_coef"] == pytest.approx([4_000.0, 2.0])
    assert reward["xy_fine_dist_scale"] == pytest.approx(2.0)
    assert reward["xy_fine_activation_depths"] == pytest.approx(1.25)
    assert reward["xy_fine_activation_width_depths"] == pytest.approx(0.15)
    assert reward["z_dist_scale"] == pytest.approx(0.0)
    assert reward["z_gate_sharpness"] == pytest.approx(500.0)
    assert reward["staged_z_progress_enabled"] is True
    assert reward["staged_z_normalize_by_insertion_depth"] is True
    assert reward["entry_progress_scale"] == pytest.approx(5.0)
    assert reward["insertion_depth_scale"] == pytest.approx(1.0)
    assert reward["insertion_progress_scale"] == pytest.approx(5.0)
    assert reward["action_penalty_scale"] == pytest.approx(0.3)
    assert reward["action_gradient_penalty_scale"] == pytest.approx(0.6)
    orientation = reward["orientation"]
    assert orientation["entry_gate_enabled"] is True
    assert orientation["entry_gate_start_height_m"] == pytest.approx(0.008)
    assert orientation["entry_gate_full_height_m"] == pytest.approx(0.002)
    phase = reward["phase_gating"]
    assert phase["mode"] == "periodic_smooth"
    assert phase["z_gate_fine_weight"] == pytest.approx(0.2)
    assert train["runtime"] == {"seed": 0, "gpu_ids": [0], "num_envs": 256}
    assert train["training"]["total_timesteps"] == 30_000_000
    assert train["training"]["checkpoint_every_timesteps"] == 1_000_000
    assert train["evaluation"]["evaluations_per_training"] == 30
    assert train["evaluation"]["milestone_timesteps"] == [
        step * 1_000_000 for step in range(1, 31)
    ]
    assert train["video"]["enabled"] is True


def test_usb_staged_precision_action010_profile_is_action_only_ablation() -> None:
    profile = "usb_a_episode_noise_2mm_staged_precision_action010_10m"
    train = _compose_mjlab(
        _profile_dir("connector_insert", profile, backend="mjlab"),
        "train",
    )

    reward = train["environment"]["reward"]["tacinsert"]
    assert reward["action_penalty_scale"] == pytest.approx(0.10)
    assert reward["action_gradient_penalty_scale"] == pytest.approx(0.20)
    assert reward["staged_z_progress_enabled"] is True
    assert reward["staged_z_normalize_by_insertion_depth"] is True
    assert reward["entry_progress_scale"] == pytest.approx(5.0)
    assert reward["insertion_depth_scale"] == pytest.approx(1.0)
    assert reward["insertion_progress_scale"] == pytest.approx(5.0)
    assert reward["z_gate_sharpness"] == pytest.approx(500.0)
    assert reward["phase_gating"]["mode"] == "periodic_smooth"
    assert reward["orientation"]["entry_gate_enabled"] is True
    assert train["training"]["total_timesteps"] == 10_000_000
    assert train["training"]["checkpoint_every_timesteps"] == 1_000_000
    assert train["evaluation"]["milestone_timesteps"] == [
        step * 1_000_000 for step in range(1, 11)
    ]
    assert train["video"]["enabled"] is True


@pytest.mark.parametrize(
    ("profile", "asset_id", "gpu_id"),
    [
        (
            "usb_a_epnoise_0p5mm_yaw2deg_staged_split_gate_30m",
            "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
            0,
        ),
        (
            "type_c_epnoise_0p5mm_yaw2deg_staged_split_gate_30m",
            "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
            1,
        ),
    ],
)
def test_connector_staged_split_gate_profiles(
    profile: str, asset_id: str, gpu_id: int
) -> None:
    train = _compose_mjlab(
        _profile_dir("connector_insert", profile, backend="mjlab"),
        "train",
    )
    assert train["environment"]["asset_id"] == asset_id
    noise = train["environment"]["observation_noise"]
    assert noise["socket_position"]["episode_bias_std"] == pytest.approx(
        [0.0005] * 3
    )
    assert noise["relative_yaw"]["episode_bias_std"] == pytest.approx(
        [0.03490658503988659]
    )
    reward = train["environment"]["reward"]["tacinsert"]
    assert reward["xy_dist_coef"] == pytest.approx([50.0, 2.0])
    assert reward["xy_dist_scale"] == pytest.approx(1.0)
    assert reward["xy_fine_dist_coef"] == pytest.approx([500.0, 2.0])
    assert reward["xy_fine_dist_scale"] == pytest.approx(1.0)
    assert "xy_fine_activation_depths" not in reward
    assert reward["z_dist_scale"] == pytest.approx(0.0)
    assert reward["staged_z_progress_enabled"] is True
    assert reward["staged_z_normalize_by_insertion_depth"] is True
    assert reward["staged_split_gating_enabled"] is True
    assert reward["entry_progress_scale"] == pytest.approx(1.0)
    assert reward["entry_z_gate_sharpness"] == pytest.approx(100.0)
    assert reward["insertion_depth_scale"] == pytest.approx(1.0)
    assert reward["insertion_progress_scale"] == pytest.approx(1.0)
    assert reward["z_gate_sharpness"] == pytest.approx(500.0)
    assert reward["engage_half_scale"] == pytest.approx(0.0)
    assert reward["engage_scale"] == pytest.approx(0.0)
    assert reward["success_scale"] == pytest.approx(3.0)
    assert reward["strict_success_reward_enabled"] is True
    assert reward["orientation"]["entry_gate_enabled"] is True
    assert reward["phase_gating"]["mode"] == "periodic_smooth"
    assert reward["phase_gating"]["milestone_gate_enabled"] is False
    assert train["runtime"] == {"seed": 0, "gpu_ids": [gpu_id], "num_envs": 256}
    assert train["training"]["total_timesteps"] == 30_000_000
    assert train["training"]["checkpoint_every_timesteps"] == 1_000_000
    assert train["evaluation"]["milestone_timesteps"] == [
        step * 1_000_000 for step in range(1, 31)
    ]
    assert train["video"]["enabled"] is True


def test_usb_zero_episode_noise_30m_profile_extends_the_known_baseline() -> None:
    profile = "usb_a_state_reward_phase_noise_0deg_30m"
    train = _compose_mjlab(
        _profile_dir("connector_insert", profile, backend="mjlab"),
        "train",
    )

    noise = train["environment"]["observation_noise"]
    assert noise["socket_position"]["episode_bias_std"] == [0.0] * 3
    assert noise["socket_position"]["step_noise_std"] == [0.004] * 3
    assert noise["relative_yaw"]["episode_bias_std"] == [0.0]
    assert noise["relative_yaw"]["step_noise_std"] == [0.0]
    reward = train["environment"]["reward"]["tacinsert"]
    assert reward["action_penalty_scale"] == pytest.approx(0.3)
    assert reward["action_gradient_penalty_scale"] == pytest.approx(0.6)
    assert reward["z_dist_scale"] == pytest.approx(2.5)
    assert reward["orientation"]["enabled"] is True
    assert reward["orientation"].get("entry_gate_enabled", False) is False
    assert reward["phase_gating"]["mode"] == "threshold"
    assert reward["phase_gating"]["z_gate_threshold_deg"] == pytest.approx(5.0)
    assert reward.get("staged_z_progress_enabled", False) is False
    assert train["runtime"] == {"seed": 0, "gpu_ids": [0], "num_envs": 256}
    assert train["training"]["total_timesteps"] == 30_000_000
    assert train["training"]["checkpoint_every_timesteps"] == 1_000_000
    assert train["evaluation"]["evaluations_per_training"] == 30
    assert train["evaluation"]["milestone_timesteps"] == [
        step * 1_000_000 for step in range(1, 31)
    ]
    assert train["video"]["enabled"] is True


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
