from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs import (  # noqa: E402
    PandaSingleAssemblyRLEnv,
    PandaSingleChargerInsertionRLEnv,
    PandaSingleGearInsertionRLEnv,
)
from envs.registry import CONFIG_MAPPING  # noqa: E402
from envs.rl.sb3.config import (  # noqa: E402
    compose_single_arm_config,
    resolved_config,
    structure_single_arm_config,
    validate_config,
)
from envs.rl.mjlab.config import resolved_config as resolved_mjlab_config  # noqa: E402
from envs.rl.sb3.train import (  # noqa: E402
    _make_single_env,
    build_model,
    make_vec_env,
)


def _specialized_config(name: str) -> dict:
    config_dir = ROOT / "task_config" / f"{name}_insert" / "sb3" / "default"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        source = compose(config_name="train")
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
        "charger_insertion_single": PandaSingleChargerInsertionRLEnv,
        "gear_insertion_single": PandaSingleGearInsertionRLEnv,
    }
    for task_id, environment_class in expected.items():
        environment = CONFIG_MAPPING[task_id]().get_environment(render_mode=None)
        try:
            assert isinstance(environment, environment_class)
            assert environment.TASK_ID == task_id
        finally:
            environment.close()


def test_specialized_profiles_preserve_lmy_evaluation_schedule_and_variant() -> None:
    assert _specialized_config("charger")["eval_video"][
        "evaluations_per_training"
    ] == 30
    assert _specialized_config("gear")["eval_video"][
        "evaluations_per_training"
    ] == 30
    assert (
        PandaSingleGearInsertionRLEnv.TASK_VARIANT
        == "gear_insertion_source_aligned"
    )


@pytest.mark.parametrize(
    (
        "profile",
        "environment_class",
        "asset_id",
        "previous_action_slice",
        "phase_slice",
    ),
    [
        (
            "charger",
            PandaSingleChargerInsertionRLEnv,
            "charger_z_v1",
            slice(21, 27),
            slice(19, 21),
        ),
        (
            "gear",
            PandaSingleGearInsertionRLEnv,
            "native_z_involute_gear_recess_v1",
            slice(19, 25),
            slice(25, 27),
        ),
    ],
)
def test_specialized_training_profiles_preserve_shared_rl_contract(
    profile: str,
    environment_class: type,
    asset_id: str,
    previous_action_slice: slice,
    phase_slice: slice,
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
        assert environment.policy_observation_slices["phase_symmetry"] == phase_slice
        assert (
            environment.policy_observation_slices["previous_action"]
            == previous_action_slice
        )
        snapshot = environment.rollout_snapshot()
        assert snapshot.task_id == environment.TASK_ID
        assert snapshot.asset_id == asset_id
        assert snapshot.policy_observation_slices["phase_symmetry"] == (
            phase_slice.start,
            phase_slice.stop,
        )
        assert snapshot.policy_observation_slices["previous_action"] == (
            previous_action_slice.start,
            previous_action_slice.stop,
        )
        assert snapshot.joint_pos.shape == (7,)
        assert snapshot.wrist_wrench_processed.shape == (6,)
        assert info["task_id"] == environment.TASK_ID
        assert info["task_variant"] == environment.TASK_VARIANT
        assert info["asset_id"] == asset_id
    finally:
        monitored.close()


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
        assert type(environment) is PandaSingleAssemblyRLEnv
        assert observation["policy"].shape == (25,)
        assert observation["critic"].shape == (71,)
        assert "phase_symmetry" not in environment.policy_observation_slices
        snapshot = environment.rollout_snapshot()
        assert snapshot.task_id == "bimanual_assembly_single"
        assert snapshot.policy_observation_slices["previous_action"] == (19, 25)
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
        reward = environment._compute_reward()
        assert reward == pytest.approx(3.9166345672087486)
        assert environment._last_reward_components["reward_yaw_alignment"] == 0.0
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
        reward = environment._compute_reward()
        assert reward == pytest.approx(4.116666666666666)
        assert environment._last_reward_components["reward_yaw_alignment"] == pytest.approx(
            0.2
        )
        assert environment._last_reward_components["reward_phase"] == pytest.approx(0.2)

        environment._set_gear_to_test_pose(np.deg2rad(5.0))
        environment._compute_reward()
        assert environment._last_reward_components["reward_yaw_alignment"] == pytest.approx(
            0.1
        )
        assert environment._last_reward_components["reward_phase"] == pytest.approx(0.1)
    finally:
        monitored.close()


@pytest.mark.parametrize(
    ("profile", "expected_reward"),
    [
        ("charger", 0.494486434538437),
        ("gear", 0.5037660353232413),
    ],
)
def test_specialized_zero_action_trace_matches_lmy_source(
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
    config.environment.task_id = "bimanual_assembly_single"
    config.environment.asset_id = "charger_z_v1"
    with pytest.raises(ValueError, match="requires task_id='charger_insertion_single'"):
        validate_config("train", config)

    config.environment.task_id = "gear_insertion_single"
    with pytest.raises(ValueError, match="requires asset_id"):
        validate_config("train", config)


def test_specialized_environment_rejects_a_different_asset() -> None:
    with pytest.raises(ValueError, match="requires asset_id"):
        PandaSingleGearInsertionRLEnv(asset_id="charger_z_v1", render_mode=None)


def test_mjlab_config_rejects_cpu_only_specialized_assets() -> None:
    config_dir = ROOT / "task_config/single_arm_insert/mjlab/default"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        source = compose(
            config_name="train",
            overrides=["environment.asset_id=charger_z_v1"],
        )
    with pytest.raises(ValueError, match="CPU/SB3-only"):
        resolved_mjlab_config(source, mode="train")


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
