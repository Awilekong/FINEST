from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.collection import DatasetCoordinator  # noqa: E402
from policy.ACT.contract import ACT_CONTRACT_V3  # noqa: E402
from policy.ACT.contract import ACT_CONTRACT_V5  # noqa: E402
from policy.ACT.contract import act_state_from_snapshot  # noqa: E402
from policy.ACT.contract import effective_action_from_environment  # noqa: E402
from policy.ACT.contract import policy_action_to_environment  # noqa: E402
from policy.ACT.contract import validate_rollout_contract  # noqa: E402
from policy.ACT.data import DeterministicBatchSampler  # noqa: E402
from envs.rl.sb3.config import (  # noqa: E402
    compose_single_arm_config,
    resolved_config,
)
from envs.rl.sb3.environment import (  # noqa: E402
    make_single_arm_env_factory,
)


def _main_environment():
    config = resolved_config(compose_single_arm_config("train"))
    return make_single_arm_env_factory(
        seed=0,
        camera_keys=ACT_CONTRACT_V3.camera_names,
        render_mode=None,
        environment_config=config["environment"],
        policy_config=config["policy"],
    )()


def test_act_action_adapter_preserves_native_six_axis_action() -> None:
    policy_action = np.asarray([1.25, -0.5, 0.25, 0.4, -0.7, -1.5], dtype=np.float32)
    environment_action = policy_action_to_environment(policy_action)
    np.testing.assert_array_equal(
        environment_action,
        policy_action,
    )
    np.testing.assert_array_equal(
        effective_action_from_environment(environment_action),
        np.asarray([1.0, -0.5, 0.25, -1.0], dtype=np.float32),
    )


def test_rollout_contract_accepts_unified_phase_before_previous_action() -> None:
    validate_rollout_contract(
        {
            "control_dt": 0.02,
            "render_fps": 50,
            "policy_observation_slices": {
                "fingertip_position": [0, 3],
                "relative_yaw_phase": [7, 9],
                "previous_action": [21, 27],
            },
            "actor_observation_dim": 27,
            "action_ema_factor": 0.07,
            "action_ema_enabled": True,
            "camera_fovy_degrees": {"front": 45.0, "wrist": 60.0},
        }
    )


def test_collection_environment_applies_action_ema() -> None:
    monitored = _main_environment()
    try:
        observation, _ = monitored.reset(seed=7)
        environment = monitored.unwrapped
        before = environment.rollout_snapshot()
        state = act_state_from_snapshot(before)
        assert state.shape == (ACT_CONTRACT_V5.state_dim,)
        np.testing.assert_allclose(state[:3], before.eef_pos)
        assert before.joint_pos.shape == (7,)
        assert before.wrist_wrench_processed.shape == (6,)
        assert before.policy_observation_slices["previous_action"] == (
            observation["policy"].shape[0] - 6,
            observation["policy"].shape[0],
        )
        assert before.effective_action_indices == (0, 1, 2, 5)
        assert set(before.camera_fovy_degrees) == {"front", "wrist"}
        assert before.action_ema_enabled is True

        command = policy_action_to_environment([0.8, -0.4, 0.2, 0.0, 0.0, 0.5])
        monitored.step(command)
        after = environment.rollout_snapshot()
        expected = (
            before.action_ema_factor * command
            + (1.0 - before.action_ema_factor) * before.applied_action
        )
        np.testing.assert_allclose(after.applied_action, expected, atol=1.0e-6)
        np.testing.assert_allclose(after.previous_applied_action, before.applied_action)

        before.joint_pos[:] = 123.0
        assert not np.all(environment.rollout_snapshot().joint_pos == 123.0)
    finally:
        monitored.close()


def test_imitation_evaluation_does_not_clip_or_apply_ema() -> None:
    config = resolved_config(compose_single_arm_config("train"))
    monitored = make_single_arm_env_factory(
        seed=0,
        camera_keys=ACT_CONTRACT_V3.camera_names,
        render_mode=None,
        environment_config=config["environment"],
        policy_config=config["policy"],
        action_ema_enabled=True,
    )()
    try:
        monitored.reset(seed=7)
        environment = monitored.unwrapped
        before = environment.rollout_snapshot()
        fingertip_before = environment._data.site_xpos[environment.pinch_site_id].copy()
        action = np.asarray([20.0, -18.0, 15.0, 0.7, -0.6, 3.5], dtype=np.float32)
        expected_target = fingertip_before + action[:3] * environment._pos_action_threshold
        environment.step_imitation_action(action)
        after = environment.rollout_snapshot()
        assert before.action_ema_enabled is True
        np.testing.assert_array_equal(after.applied_action, action)
        np.testing.assert_allclose(after.previous_applied_action, before.applied_action)
        np.testing.assert_allclose(
            environment._data.mocap_pos[environment._mocap_ids["single"]],
            expected_target,
            atol=1.0e-12,
        )
    finally:
        monitored.close()


def test_refactored_rl_step_matches_the_legacy_action_and_physics_path() -> None:
    config = resolved_config(compose_single_arm_config("train"))

    def factory():
        return make_single_arm_env_factory(
            seed=13,
            camera_keys=ACT_CONTRACT_V3.camera_names,
            render_mode=None,
            environment_config=config["environment"],
            policy_config=config["policy"],
        )()

    actual_monitored = factory()
    reference_monitored = factory()
    try:
        actual_observation, _ = actual_monitored.reset(seed=13)
        reference_observation, _ = reference_monitored.reset(seed=13)
        for key in actual_observation:
            np.testing.assert_array_equal(actual_observation[key], reference_observation[key])
        actual = actual_monitored.unwrapped
        reference = reference_monitored.unwrapped
        action = np.asarray([1.8, -1.4, 0.3, 0.4, -0.5, 1.6], dtype=np.float64)

        actual_result = actual.step(action)

        legacy_action = np.clip(action, -1.0, 1.0)
        reference._prev_actions = reference._actions.copy()
        reference._actions = (
            reference._ema_factor * legacy_action
            + (1.0 - reference._ema_factor) * reference._actions
        )
        target_pos, target_quat = reference._target_pose_from_action(
            reference._actions,
            constrain_workspace=True,
        )
        reference_result = reference._advance_single_arm_target(
            target_pos,
            target_quat,
            step_start=0.0,
        )

        np.testing.assert_array_equal(
            actual.rollout_snapshot().applied_action,
            reference.rollout_snapshot().applied_action,
        )
        np.testing.assert_allclose(
            actual._data.qpos,
            reference._data.qpos,
            rtol=0.0,
            atol=1.0e-12,
        )
        assert actual_result[0].keys() == reference_result[0].keys()
        for key in actual_result[0]:
            np.testing.assert_allclose(
                actual_result[0][key],
                reference_result[0][key],
                rtol=0.0,
                atol=1.0e-12,
            )
        assert actual_result[1:4] == reference_result[1:4]
        for key in actual_result[4]:
            if key == "step_wall_time":
                continue
            if isinstance(actual_result[4][key], float):
                assert actual_result[4][key] == pytest.approx(reference_result[4][key])
            else:
                assert actual_result[4][key] == reference_result[4][key]
    finally:
        actual_monitored.close()
        reference_monitored.close()


def test_deterministic_sampler_resumes_at_an_absolute_batch() -> None:
    complete = list(
        DeterministicBatchSampler(
            dataset_size=17,
            batch_size=5,
            seed=41,
            start_batch=0,
            batch_count=8,
        )
    )
    resumed = list(
        DeterministicBatchSampler(
            dataset_size=17,
            batch_size=5,
            seed=41,
            start_batch=3,
            batch_count=5,
        )
    )
    assert resumed == complete[3:]


def _attempt_meta(attempt: int, seed: int, *, success: bool) -> dict:
    return {
        "attempt_index": attempt,
        "seed": seed,
        "steps": 12,
        "total_reward": 1.5,
        "first_success_step": 8 if success else None,
        "stable_success_step": 11 if success else None,
        "stable_success": success,
        "termination_reason": "stable_success" if success else "collector_horizon",
    }


def _pending_attempt(root: Path, meta: dict) -> Path:
    pending = root / "staging" / "pending" / f"attempt_{meta['attempt_index']:06d}"
    pending.mkdir(parents=True)
    (pending / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return pending


def test_collection_coordinator_recovers_only_atomically_pending_attempts(
    tmp_path: Path,
) -> None:
    root = tmp_path / "act_raw"
    coordinator = DatasetCoordinator(root, target=2, seed_start=1000)

    first = coordinator.allocate()
    first_meta = _attempt_meta(first["attempt_index"], first["seed"], success=True)
    first_pending = _pending_attempt(root, first_meta)
    assert coordinator.finalize({"pending_path": str(first_pending), "meta": first_meta}) == "success"

    second = coordinator.allocate()
    second_meta = _attempt_meta(second["attempt_index"], second["seed"], success=False)
    second_pending = _pending_attempt(root, second_meta)
    (second_pending / "videos").mkdir()
    (second_pending / "videos" / "front.mp4").write_bytes(b"failure-video")
    assert coordinator.finalize({"pending_path": str(second_pending), "meta": second_meta}) == "failure"
    failure_path = root / "failure" / "attempt_000001"
    assert (failure_path / "videos" / "front.mp4").read_bytes() == b"failure-video"

    third_meta = _attempt_meta(2, 1002, success=True)
    _pending_attempt(root, third_meta)
    recovered = DatasetCoordinator(root, target=2, seed_start=1000)
    assert recovered.remaining == 0
    assert recovered.success_count == 2
    assert recovered.failure_count == 1
    assert [recovered.entries[index]["status"] for index in range(3)] == [
        "success",
        "failure",
        "success",
    ]

    surplus_meta = _attempt_meta(3, 1003, success=True)
    surplus_pending = _pending_attempt(root, surplus_meta)
    assert recovered.finalize(
        {"pending_path": str(surplus_pending), "meta": surplus_meta}
    ) == "surplus_success"
    assert not surplus_pending.exists()
    assert recovered.success_count == 2
    assert recovered.surplus_count == 1


def test_act_contract_rejects_wrong_action_shapes_and_non_finite_values() -> None:
    with pytest.raises(ValueError, match="shape"):
        policy_action_to_environment(np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError, match="NaN or Inf"):
        policy_action_to_environment([0.0, 0.0, np.nan, 0.0, 0.0, 0.0])
