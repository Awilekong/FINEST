from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs import (  # noqa: E402
    GearInsertionEnv,
    ChargerInsertionEnv,
    RegularInsertionEnv,
)
from envs.rl.sb3.config import (  # noqa: E402
    compose_single_arm_config,
    resolved_config,
    structure_single_arm_config,
    validate_config,
)
from envs.rl.mjlab.config import resolved_config as resolved_mjlab_config  # noqa: E402
from envs.rl.common.profile import compose_profile  # noqa: E402
from envs.rl.sb3.train import (  # noqa: E402
    _make_single_env,
    build_model,
    make_vec_env,
)
from envs.tasks import BackendId, create_cpu_environment, resolve_task  # noqa: E402


def _specialized_config(name: str) -> dict:
    config_dir = ROOT / "config" / f"{name}_insert" / "sb3" / "default"
    _, source = compose_profile(config_dir / "train.yaml")
    return resolved_config(structure_single_arm_config("train", source))


def _profile_environment(name: str):
    config = _specialized_config(name)
    return _make_single_env(
        seed=0,
        camera_keys=("front",),
        render_mode=None,
        environment_config=config["environment"],
        policy_config=config["policy"],
    )()


def test_registered_tasks_use_explicit_environment_classes() -> None:
    expected = {
        "charger_insert": ChargerInsertionEnv,
        "gear_insert": GearInsertionEnv,
    }
    for task_id, environment_class in expected.items():
        environment = create_cpu_environment(
            resolve_task(task_id, None, BackendId.CPU_SB3),
            render_mode=None,
        )
        try:
            assert isinstance(environment, environment_class)
            assert environment.TASK_ID == task_id
        finally:
            environment.close()


def test_specialized_profiles_preserve_lmy_evaluation_schedule_and_variant() -> None:
    assert (
        _specialized_config("charger")["eval_video"]["evaluations_per_training"] == 30
    )
    assert _specialized_config("gear")["eval_video"]["evaluations_per_training"] == 30
    assert GearInsertionEnv.TASK_VARIANT == "gear_insert_source_aligned_v1"


@pytest.mark.parametrize(
    (
        "profile",
        "environment_class",
        "asset_id",
    ),
    [
        (
            "charger",
            ChargerInsertionEnv,
            "charger_z_v1",
        ),
        (
            "gear",
            GearInsertionEnv,
            "native_z_involute_gear_recess_v1",
        ),
    ],
)
def test_specialized_training_profiles_preserve_shared_rl_contract(
    profile: str,
    environment_class: type,
    asset_id: str,
) -> None:
    monitored = _profile_environment(profile)
    try:
        environment = monitored.unwrapped
        observation, info = monitored.reset()
        assert isinstance(environment, environment_class)
        assert environment.asset_id == asset_id
        assert environment.action_space.shape == (6,)
        assert observation["policy"].shape == (27,)
        assert observation["critic"].shape == (71,)
        assert environment.policy_observation_slices["relative_yaw_phase"] == slice(
            7, 9
        )
        assert environment.policy_observation_slices["previous_action"] == slice(
            21, 27
        )
        snapshot = environment.rollout_snapshot()
        assert snapshot.task_id == environment.TASK_ID
        assert snapshot.asset_id == asset_id
        assert snapshot.policy_observation_slices["relative_yaw_phase"] == (7, 9)
        assert snapshot.policy_observation_slices["previous_action"] == (21, 27)
        assert snapshot.joint_pos.shape == (7,)
        assert snapshot.wrist_wrench_processed.shape == (6,)
        assert info["task_id"] == environment.TASK_ID
        assert info["task_variant"] == environment.TASK_VARIANT
        assert info["asset_id"] == asset_id
    finally:
        monitored.close()


@pytest.mark.parametrize(
    ("task_id", "expected_extra_conditions"),
    [
        ("connector_insert", {"penetration_valid"}),
        ("charger_insert", {"tilt_aligned", "depth_balanced"}),
        ("gear_insert", {"not_overtravelled"}),
    ],
)
def test_cpu_diagnostic_conditions_match_task_success_contract(
    task_id: str,
    expected_extra_conditions: set[str],
) -> None:
    environment = create_cpu_environment(
        resolve_task(task_id, None, BackendId.CPU_SB3),
        render_mode=None,
    )
    try:
        environment.reset(seed=0)
        conditions = environment.benchmark_metrics()["conditions"]
        assert set(conditions) == {
            "xy_aligned",
            "depth_reached",
            "phase_aligned",
            "task_geometry_valid",
            *expected_extra_conditions,
        }
    finally:
        environment.close()


def test_main_training_profile_still_uses_the_generic_route() -> None:
    config = resolved_config(compose_single_arm_config("train"))
    monitored = _make_single_env(
        seed=0,
        camera_keys=("front",),
        render_mode=None,
        environment_config=config["environment"],
        policy_config=config["policy"],
    )()
    try:
        observation, info = monitored.reset()
        environment = monitored.unwrapped
        assert type(environment) is RegularInsertionEnv
        assert observation["policy"].shape == (27,)
        assert observation["critic"].shape == (71,)
        assert environment.policy_observation_slices["relative_yaw_phase"] == slice(
            7, 9
        )
        snapshot = environment.rollout_snapshot()
        assert snapshot.task_id == "regular_insert"
        assert snapshot.policy_observation_slices["previous_action"] == (21, 27)
        assert info == {"succeed": False}
    finally:
        monitored.close()


def test_charger_success_respects_two_fold_phase_and_blade_geometry() -> None:
    monitored = _profile_environment("charger")
    try:
        environment = monitored.unwrapped
        environment.reset(seed=0)
        for yaw_deg in (0.0, 180.0):
            environment._set_charger_to_test_pose(np.deg2rad(yaw_deg))
            assert environment._compute_success_metrics()
        environment._set_charger_to_test_pose(np.deg2rad(3.0))
        assert not environment._compute_success_metrics()

        environment._set_charger_to_test_pose()
        environment._compute_reward()
        assert "reward_yaw_alignment" not in environment._last_reward_components
        assert environment._last_reward_components["reward_orientation"] == 0.0
        phase_gating = environment._reward_config["tacinsert"]["phase_gating"]
        assert phase_gating["z_gate_enabled"] is False
        assert phase_gating["milestone_gate_enabled"] is False
    finally:
        monitored.close()


def test_gear_success_and_reward_respect_eighteen_fold_phase() -> None:
    monitored = _profile_environment("gear")
    try:
        environment = monitored.unwrapped
        environment.reset(seed=0)
        for yaw_deg in (0.0, 20.0):
            environment._set_gear_to_test_pose(np.deg2rad(yaw_deg))
            assert environment._compute_success_metrics()
        for yaw_deg in (2.1, 5.0):
            environment._set_gear_to_test_pose(np.deg2rad(yaw_deg))
            assert not environment._compute_success_metrics()

        environment._set_gear_to_test_pose()
        environment._compute_reward()
        aligned_z_reward = environment._last_reward_components["reward_z"]
        aligned_phase_reward = environment._last_reward_components[
            "reward_orientation"
        ]
        metrics = environment.compute_task_metrics()
        orientation = environment._reward_config["tacinsert"]["orientation"]
        expected = (
            float(orientation["scale"])
            * np.exp(
                -float(orientation["xy_gate_sharpness"])
                * metrics.front_to_entry_xy
            )
            * np.clip(
                (
                    float(orientation["axial_gate_start_m"])
                    - metrics.front_to_entry_z
                )
                / (
                    float(orientation["axial_gate_start_m"])
                    + float(orientation["axial_gate_full_depth_m"])
                ),
                0.0,
                1.0,
            )
            * 0.5
            * (
                1.0
                + np.cos(
                    metrics.gear_teeth * metrics.signed_yaw_error_rad
                )
            )
        )
        assert aligned_phase_reward == pytest.approx(expected)
        assert aligned_phase_reward > 0.0

        environment._set_gear_to_test_pose(np.deg2rad(5.0))
        environment._compute_reward()
        assert environment._last_reward_components["reward_z"] == pytest.approx(
            aligned_z_reward
        )
        assert (
            0.0
            <= environment._last_reward_components["reward_orientation"]
            < aligned_phase_reward
        )
        assert environment._last_reward_components["reward_success"] == 0.0
    finally:
        monitored.close()


@pytest.mark.parametrize(
    ("profile", "expected_reward"),
    [
        ("charger", 0.494486434538437),
        ("gear", 0.5037660353232413),
    ],
)
def test_specialized_zero_action_trace_matches_historical_state_reward(
    profile: str,
    expected_reward: float,
) -> None:
    monitored = _profile_environment(profile)
    try:
        monitored.reset(seed=0)
        reward = 0.0
        for _ in range(50):
            _, reward, terminated, truncated, _ = monitored.step(
                np.zeros(6, dtype=np.float32)
            )
            assert not terminated
            assert not truncated
        assert reward == pytest.approx(expected_reward, abs=1.0e-12)
    finally:
        monitored.close()


def test_task_asset_mismatches_are_rejected_before_training() -> None:
    config = compose_single_arm_config("train")
    OmegaConf.set_struct(config, False)
    config.environment.task_id = "regular_insert"
    config.environment.asset_id = "charger_z_v1"
    with pytest.raises(ValueError, match="family='specialized_insertion'"):
        validate_config("train", config)

    config.environment.task_id = "gear_insert"
    config.environment.asset_id = None
    validate_config("train", config)
    assert config.environment.asset_id is None


def test_specialized_environment_rejects_a_different_asset() -> None:
    with pytest.raises(ValueError, match="requires asset_id"):
        GearInsertionEnv(asset_id="charger_z_v1", render_mode=None)


@pytest.mark.parametrize("profile", ["charger", "gear"])
def test_specialized_mjlab_configs_resolve(profile: str) -> None:
    config_dir = ROOT / "config" / f"{profile}_insert" / "mjlab" / "default"
    _, source = compose_profile(config_dir / "train.yaml")
    config = resolved_mjlab_config(source, mode="train")
    assert config["environment"]["task_id"] == f"{profile}_insert"
    assert config["training"]["total_timesteps"] == 5_000_000


@pytest.mark.parametrize("profile", ["charger", "gear"])
def test_specialized_profile_completes_a_recurrent_ppo_update(profile: str) -> None:
    config = _specialized_config(profile)
    policy = config["policy"]
    policy["actor_layers"] = [32, 16]
    policy["critic_layers"] = [32, 16]
    policy["recurrent"]["hidden_size"] = 32
    policy["recurrent"]["num_layers"] = 1
    environment = make_vec_env(
        num_envs=1,
        seed=0,
        vec_env="dummy",
        render_mode=None,
        environment_config=config["environment"],
        policy_config=policy,
    )
    try:
        model = build_model(
            env=environment,
            device="cpu",
            n_steps=8,
            batch_size=8,
            n_epochs=1,
            policy_config=policy,
            lr_schedule_config={"type": "constant"},
        )
        model.learn(total_timesteps=8)
        assert model.num_timesteps == 8
    finally:
        environment.close()
