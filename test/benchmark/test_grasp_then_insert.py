from __future__ import annotations

import math
import sys
from copy import deepcopy
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.collection import resolve_dataset_root  # noqa: E402
from benchmark.config import (  # noqa: E402
    load_config,
    resolve_collection_reset_protocol,
    resolve_grasp_planning_config,
    resolve_handoff_target_contract,
    validate_collect,
)
from benchmark.grasp_planning import (  # noqa: E402
    DEFAULT_GRASP_PLANNING,
    DemonstrationPhase,
    GraspThenInsertAdapter,
    HandoffTarget,
    PlanningFailure,
    lift_transfer_waypoints,
)
from benchmark.mjlab_runtime import MjlabGraspThenInsertAdapter  # noqa: E402
from envs.rl.common.profile import compose_profile  # noqa: E402
from envs.rl.sb3.config import compose_single_arm_config, resolved_config  # noqa: E402
from envs.rl.sb3.environment import make_single_arm_environment  # noqa: E402
from policy.ACT.contract import ACT_CONTRACT_V4, act_state_from_snapshot  # noqa: E402


def _resolved_training_profile(profile: str) -> dict:
    _, source = compose_profile(ROOT / profile, expected_mode="train")
    config = OmegaConf.to_container(source, resolve=True)
    assert isinstance(config, dict)
    return config


def _yaw_from_wxyz(quaternion: np.ndarray) -> float:
    w, x, y, z = np.asarray(quaternion, dtype=np.float64)
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _angle_error(first: float, second: float) -> float:
    return float((first - second + np.pi) % (2.0 * np.pi) - np.pi)


def test_lift_transfer_waypoints_are_axis_aligned() -> None:
    grasp = np.asarray([-0.11, 0.03, 0.94])
    handoff = np.asarray([0.02, -0.01, 1.01])
    lift, transfer = lift_transfer_waypoints(grasp, handoff, 0.06)
    np.testing.assert_allclose(lift, [-0.11, 0.03, 1.0])
    np.testing.assert_allclose(transfer, [0.02, -0.01, 1.0])


def test_grasp_mode_uses_one_switch_and_a_separate_dataset_name() -> None:
    config = load_config(ROOT / "config/benchmark/collect.yaml")
    config["collection"]["demonstration_mode"] = "grasp_then_insert"
    config["collection"]["reset_protocol_override"] = None
    validate_collect(config)
    assert resolve_dataset_root(config).name == "profile"


def test_insert_only_collection_resolves_fixed_peg_socket_reset_defaults() -> None:
    config = load_config(ROOT / "config/benchmark/collect.yaml")
    validate_collect(config)

    reset = resolve_collection_reset_protocol(
        config["collection"]["reset_protocol_override"]
    )
    assert reset is not None
    assert reset["table_height_delta_m"] == pytest.approx(0.025)
    assert reset["relative_xy_m"] == {
        "low": (-0.020, -0.020),
        "high": (0.020, 0.020),
    }
    assert reset["tip_to_entry_height_m"] == pytest.approx(0.028)
    assert reset["relative_yaw_rad"] == pytest.approx(
        (-math.pi / 6.0, math.pi / 6.0)
    )


def test_grasp_then_insert_rejects_fixed_peg_socket_reset() -> None:
    config = load_config(ROOT / "config/benchmark/collect.yaml")
    config["collection"]["demonstration_mode"] = "grasp_then_insert"
    config["collection"]["reset_protocol_override"] = {
        "mode": "fixed_peg_random_socket_v1"
    }
    with pytest.raises(ValueError, match="only supported for insert_only"):
        validate_collect(config)


def test_grasp_then_insert_metadata_versions_handoff_pose_contract() -> None:
    from benchmark.grasp_planning import planning_phase_metadata

    assert (
        planning_phase_metadata(
            handoff_target_contract="native_rl_reset_pose_v2"
        )["handoff_target_contract"]
        == "native_rl_reset_pose_v2"
    )
    assert (
        planning_phase_metadata()["handoff_target_contract"]
        == "canonical_pose_v1"
    )


def test_handoff_target_contract_defaults_by_backend_and_accepts_override() -> None:
    config = resolve_grasp_planning_config(None)
    assert "handoff_target_contract" not in config
    assert (
        resolve_handoff_target_contract(config, backend="mjlab")
        == "native_rl_reset_pose_v2"
    )
    assert (
        resolve_handoff_target_contract(config, backend="cpu_sb3")
        == "canonical_pose_v1"
    )
    canonical = resolve_grasp_planning_config(
        {"handoff_target_contract": "canonical_pose_v1"}
    )
    assert (
        resolve_handoff_target_contract(canonical, backend="mjlab")
        == "canonical_pose_v1"
    )


def test_mjlab_close_switch_waits_for_full_gripper_ramp() -> None:
    adapter = object.__new__(MjlabGraspThenInsertAdapter)
    adapter.config = {
        "position_tolerance_m": 0.01,
        "close_orientation_tolerance_deg": 5.0,
        "stability_window_steps": 1,
    }
    adapter.state = SimpleNamespace(gripper_hold_width=0.058)
    adapter._saved = {"gripper_width": 0.0}
    adapter._phase_ready_streak = {}
    adapter._relative_errors = lambda: (0.0, 0.0, 0.0, 0.0)
    adapter._finger_contacts = lambda: {1, 2}
    adapter._motion_stable = lambda: True

    assert not adapter.phase_complete(DemonstrationPhase.CLOSE)

    adapter.state.gripper_hold_width = 0.0
    assert adapter.phase_complete(DemonstrationPhase.CLOSE)


def test_mjlab_contact_queries_ignore_inactive_capacity_slots() -> None:
    import torch

    adapter = object.__new__(MjlabGraspThenInsertAdapter)
    adapter.state = SimpleNamespace(
        device=torch.device("cpu"),
        model=SimpleNamespace(ngeom=3),
        data=SimpleNamespace(
            nacon=torch.tensor([1]),
            contact=SimpleNamespace(
                type=torch.tensor([1, 1]),
                worldid=torch.tensor([0, 0]),
                geom=torch.tensor([[0, 1], [0, 2]]),
            ),
        ),
    )
    adapter._geom_body = torch.tensor([10, 11, 12])
    adapter._body_ids = {
        "peg": 10,
        "left": 11,
        "right": 12,
    }

    assert adapter._finger_contacts() == {11}


def test_mjlab_planning_action_compensates_for_rl_ema() -> None:
    import torch

    adapter = object.__new__(MjlabGraspThenInsertAdapter)
    adapter.state = SimpleNamespace(
        gripper_hold_width=0.0,
        pinch_site_id=0,
        data=SimpleNamespace(
            site_xpos=torch.tensor([[[0.10, -0.02, 0.90]]]),
        ),
        pos_action_threshold=torch.tensor([0.02, 0.02, 0.01]),
        current_yaw=torch.tensor([0.10]),
        rot_action_threshold=torch.tensor([0.1, 0.1, 0.2]),
        ema_factor=0.07,
        actions=torch.tensor([[0.4, -0.4, 0.4, 0.0, 0.0, 0.4]]),
    )
    step = SimpleNamespace(
        action=np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.006]),
        target_position=np.asarray([0.10828, -0.02828, 0.90414]),
        target_yaw=0.1828,
    )

    action = adapter.before_step(step)

    np.testing.assert_allclose(
        action,
        [0.6, -0.6, 0.6, 0.0, 0.0, 0.6, 0.006],
        atol=5.0e-5,
    )
    applied = (
        adapter.state.ema_factor * torch.as_tensor(action[:6])
        + (1.0 - adapter.state.ema_factor) * adapter.state.actions[0]
    )
    np.testing.assert_allclose(
        applied.numpy(),
        [0.414, -0.414, 0.414, 0.0, 0.0, 0.414],
        atol=5.0e-6,
    )
    assert adapter.state.gripper_hold_width == 0.006


def test_mjlab_planner_rotates_from_table_grasp_to_sampled_handoff_yaw() -> None:
    import torch

    adapter = object.__new__(MjlabGraspThenInsertAdapter)
    adapter.target = HandoffTarget(
        hand_position=np.asarray([0.20, -0.10, 1.00]),
        hand_quaternion_wxyz=(
            R.from_euler("z", 0.8) * R.from_euler("x", np.pi)
        ).as_quat(scalar_first=True),
        hand_yaw=0.8,
        peg_position=np.asarray([0.20, -0.10, 0.98]),
        peg_quaternion_wxyz=R.from_euler("z", 0.8).as_quat(
            scalar_first=True
        ),
        hand_to_peg_position=np.asarray([0.0, 0.0, 0.02]),
        hand_to_peg_rotation=R.from_euler("x", np.pi),
    )
    adapter.config = {
        "initial_gripper_width_m": 0.06,
        "pregrasp_clearance_m": 0.06,
        "alignment_timeout_s": 0.02,
        "close_ramp_s": 0.02,
        "close_timeout_s": 0.04,
        "lift_clearance_m": 0.08,
        "handoff_timeout_s": 0.04,
        "max_planning_steps": 1000,
        "max_translation_speed_m_s": 0.45,
        "max_yaw_speed_rad_s": 1.7,
    }
    adapter._saved = {"gripper_width": 0.0}
    adapter._grasp_position = np.asarray([-0.10, 0.04, 0.92])
    adapter._grasp_yaw = 0.0
    adapter.state = SimpleNamespace(
        current_yaw=torch.tensor([0.0]),
        ema_factor=1.0,
        pos_action_threshold=torch.tensor([0.02, 0.02, 0.01]),
        rot_action_threshold=torch.tensor([0.1, 0.1, 0.2]),
    )
    adapter.env = SimpleNamespace(
        control_dt=0.02,
        rollout_snapshot=lambda: SimpleNamespace(
            eef_pos=np.asarray([-0.10, 0.04, 0.98])
        ),
    )

    planned = adapter._planned_steps()
    transfer = [
        step for step in planned if step.phase == DemonstrationPhase.TRANSFER
    ]
    handoff = [
        step for step in planned if step.phase == DemonstrationPhase.HANDOFF
    ]

    assert transfer
    assert handoff
    assert transfer[0].target_yaw > 0.0
    assert transfer[-1].target_yaw == pytest.approx(0.8)
    assert all(step.target_yaw == pytest.approx(0.8) for step in handoff)
    assert any(abs(float(step.action[5])) > 1.0e-5 for step in transfer)


def test_mjlab_capture_target_preserves_native_rl_handoff_pose() -> None:
    import torch

    hand_rotation = R.from_euler("z", 0.73) * R.from_euler("x", np.pi)
    peg_rotation = R.from_euler("z", 0.73)
    hand_position = np.asarray([0.03, -0.02, 1.01])
    peg_position = np.asarray([0.031, -0.019, 0.99])
    snapshot = SimpleNamespace(
        eef_pos=hand_position,
        eef_quat_wxyz=hand_rotation.as_quat(scalar_first=True),
        held_pose_wxyz=np.concatenate(
            (peg_position, peg_rotation.as_quat(scalar_first=True))
        ),
    )
    adapter = object.__new__(MjlabGraspThenInsertAdapter)
    adapter.env = SimpleNamespace(rollout_snapshot=lambda: snapshot)
    adapter.state = SimpleNamespace(current_yaw=torch.tensor([0.73]))

    target = adapter._capture_target()

    np.testing.assert_array_equal(target.hand_position, hand_position)
    np.testing.assert_array_equal(
        target.hand_quaternion_wxyz, snapshot.eef_quat_wxyz
    )
    np.testing.assert_array_equal(target.peg_position, peg_position)
    np.testing.assert_array_equal(
        target.peg_quaternion_wxyz, snapshot.held_pose_wxyz[3:]
    )
    assert target.hand_yaw == pytest.approx(0.73, abs=1.0e-6)
    np.testing.assert_allclose(
        target.hand_to_peg_position,
        hand_rotation.inv().apply(peg_position - hand_position),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        target.hand_to_peg_rotation.as_matrix(),
        (hand_rotation.inv() * peg_rotation).as_matrix(),
        atol=1.0e-12,
    )


def test_mjlab_capture_target_reproduces_canonical_pose_v1() -> None:
    import torch

    sampled_hand_rotation = R.from_euler("z", 0.73) * R.from_euler("x", np.pi)
    sampled_peg_rotation = R.from_euler("z", 0.73)
    hand_position = np.asarray([0.03, -0.02, 1.01])
    peg_position = np.asarray([0.031, -0.019, 0.99])
    snapshot = SimpleNamespace(
        eef_pos=hand_position,
        eef_quat_wxyz=sampled_hand_rotation.as_quat(scalar_first=True),
        held_pose_wxyz=np.concatenate(
            (peg_position, sampled_peg_rotation.as_quat(scalar_first=True))
        ),
    )
    adapter = object.__new__(MjlabGraspThenInsertAdapter)
    adapter.config = {"handoff_target_contract": "canonical_pose_v1"}
    adapter.env = SimpleNamespace(rollout_snapshot=lambda: snapshot)
    adapter.state = SimpleNamespace(current_yaw=torch.tensor([0.73]))

    target = adapter._capture_target()

    canonical_hand_rotation = R.from_euler("x", np.pi)
    relative_position = sampled_hand_rotation.inv().apply(
        peg_position - hand_position
    )
    assert target.hand_yaw == 0.0
    np.testing.assert_allclose(
        target.hand_quaternion_wxyz,
        canonical_hand_rotation.as_quat(scalar_first=True),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        target.peg_quaternion_wxyz,
        R.identity().as_quat(scalar_first=True),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        target.hand_to_peg_position,
        relative_position,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        target.peg_position,
        hand_position + canonical_hand_rotation.apply(relative_position),
        atol=1.0e-12,
    )


def test_mjlab_handoff_diagnostics_reports_failed_predicates() -> None:
    adapter = object.__new__(MjlabGraspThenInsertAdapter)
    adapter.config = {
        "position_tolerance_m": 0.003,
        "hand_orientation_tolerance_deg": 15.0,
        "handoff_position_tolerance_m": 0.005,
        "handoff_orientation_tolerance_deg": 6.0,
        "linear_velocity_tolerance_m_s": 0.02,
        "angular_velocity_tolerance_rad_s": 0.2,
    }
    adapter._relative_errors = lambda: (0.004, 2.0, 0.001, 7.0)
    adapter.grasp_established = lambda: True
    adapter._motion_stable = lambda: False
    adapter._finger_contacts = lambda: {1, 2}
    adapter._handoff_ready = lambda: False
    adapter.env = SimpleNamespace(
        rollout_snapshot=lambda: SimpleNamespace(
            eef_linvel=np.asarray([0.01, 0.0, 0.0]),
            eef_angvel=np.asarray([0.0, 0.0, 0.3]),
        )
    )

    diagnostics = adapter.handoff_diagnostics()

    assert not diagnostics["within_hand_position_tolerance"]
    assert diagnostics["within_hand_orientation_tolerance"]
    assert diagnostics["within_relative_position_tolerance"]
    assert not diagnostics["within_relative_orientation_tolerance"]
    assert not diagnostics["motion_stable"]
    assert diagnostics["finger_contact_count"] == 2
    assert not diagnostics["ready"]


def test_planned_handoff_switch_uses_stability_window() -> None:
    cpu_adapter = object.__new__(GraspThenInsertAdapter)
    cpu_adapter.config = {"stability_window_steps": 5}
    cpu_adapter._phase_ready_streak = {}
    cpu_adapter._handoff_is_ready = lambda: True
    assert not cpu_adapter.phase_complete(DemonstrationPhase.HANDOFF)
    for _ in range(3):
        assert not cpu_adapter.phase_complete(DemonstrationPhase.HANDOFF)
    assert cpu_adapter.phase_complete(DemonstrationPhase.HANDOFF)

    gpu_adapter = object.__new__(MjlabGraspThenInsertAdapter)
    gpu_adapter.config = {"stability_window_steps": 5}
    gpu_adapter._phase_ready_streak = {}
    gpu_adapter._handoff_ready = lambda: True
    assert not gpu_adapter.phase_complete(DemonstrationPhase.HANDOFF)
    for _ in range(3):
        assert not gpu_adapter.phase_complete(DemonstrationPhase.HANDOFF)
    assert gpu_adapter.phase_complete(DemonstrationPhase.HANDOFF)


def test_policy_handoff_activation_does_not_add_a_second_stability_window() -> None:
    activated = []
    cpu_adapter = object.__new__(GraspThenInsertAdapter)
    cpu_adapter._handoff_is_ready = lambda: True
    cpu_adapter.validate_and_restore_handoff = lambda: activated.append("cpu")
    assert cpu_adapter.try_activate_insertion()

    gpu_adapter = object.__new__(MjlabGraspThenInsertAdapter)
    gpu_adapter._handoff_ready = lambda: True
    gpu_adapter.validate_and_restore_handoff = lambda: activated.append("gpu")
    assert gpu_adapter.try_activate_insertion()
    assert activated == ["cpu", "gpu"]


@pytest.mark.parametrize(
    ("asset_id", "seed"),
    [
        (None, 7),
        (None, 100001),
        (None, 100017),
        ("square_clearance_1mm_rect_fixture_rlscale1p5_v2", 11),
    ],
)
def test_regular_peg_planner_reaches_a_valid_rl_handoff(
    asset_id: str | None, seed: int
) -> None:
    config = resolved_config(compose_single_arm_config("train"))
    config["environment"]["asset_id"] = asset_id
    environment = make_single_arm_environment(
        seed=seed,
        camera_keys=("front", "wrist"),
        render_mode=None,
        environment_config=config["environment"],
        policy_config=config["policy"],
    )
    try:
        environment.reset(seed=seed)
        before = environment.rollout_snapshot()
        socket_pose = before.fixed_pose_wxyz.copy()
        episode_bias = deepcopy(environment._observation_episode_bias)
        step_noise = deepcopy(environment._observation_step_noise)
        random_state = environment._random.get_state()
        held_gravcomp = float(
            environment._model.body_gravcomp[environment._peg_body_id]
        )

        adapter = GraspThenInsertAdapter(environment, DEFAULT_GRASP_PLANNING)
        planned = adapter.prepare(seed)
        assert adapter.target is not None
        fixed_hand_quaternion = np.asarray(
            environment._down_quat(environment._hand_yaw_offset),
            dtype=np.float64,
        )
        sampled_hand_rotation = R.from_quat(
            before.eef_quat_wxyz, scalar_first=True
        )
        sampled_relative_position = sampled_hand_rotation.inv().apply(
            before.held_pose_wxyz[:3] - before.eef_pos
        )
        fixed_hand_rotation = R.from_quat(
            fixed_hand_quaternion, scalar_first=True
        )
        np.testing.assert_array_equal(
            adapter.target.hand_position, before.eef_pos
        )
        np.testing.assert_allclose(
            adapter.target.hand_quaternion_wxyz,
            fixed_hand_quaternion,
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            adapter.target.hand_to_peg_position,
            sampled_relative_position,
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            adapter.target.peg_position,
            before.eef_pos
            + fixed_hand_rotation.apply(sampled_relative_position),
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            adapter.target.peg_quaternion_wxyz,
            np.asarray([1.0, 0.0, 0.0, 0.0]),
            atol=1.0e-12,
        )
        assert abs(
            _angle_error(adapter.target.hand_yaw, environment._hand_yaw_offset)
        ) < 1.0e-12
        assert planned
        assert {step.phase for step in planned} == {
            DemonstrationPhase.APPROACH,
            DemonstrationPhase.DESCEND,
            DemonstrationPhase.CLOSE,
            DemonstrationPhase.LIFT,
            DemonstrationPhase.TRANSFER,
            DemonstrationPhase.HANDOFF,
        }
        assert all(step.action.shape == (7,) for step in planned)
        anchor = np.asarray(DEFAULT_GRASP_PLANNING["table_anchor_xy"])
        np.testing.assert_array_less(
            np.abs(adapter._table_peg_position[:2] - anchor),
            float(DEFAULT_GRASP_PLANNING["placement_xy_jitter_m"]) + 1.0e-9,
        )
        np.testing.assert_allclose(
            environment.rollout_snapshot().eef_pos,
            adapter._fixed_start_position,
            atol=2.0e-3,
        )
        np.testing.assert_allclose(
            environment.rollout_snapshot().gripper_width,
            float(DEFAULT_GRASP_PLANNING["initial_gripper_width_m"]),
            atol=5.0e-4,
        )
        peg_qvel = environment._data.qvel[
            environment._peg_qvel_adr : environment._peg_qvel_adr + 6
        ]
        assert np.linalg.norm(peg_qvel[:3]) <= float(
            DEFAULT_GRASP_PLANNING["linear_velocity_tolerance_m_s"]
        )
        assert np.linalg.norm(peg_qvel[3:]) <= float(
            DEFAULT_GRASP_PLANNING["angular_velocity_tolerance_rad_s"]
        )
        assert abs(
            _angle_error(
                _yaw_from_wxyz(adapter._table_peg_quaternion),
                _yaw_from_wxyz(adapter.target.peg_quaternion_wxyz),
            )
        ) < np.deg2rad(DEFAULT_GRASP_PLANNING["orientation_tolerance_deg"])
        approach = [
            step for step in planned if step.phase == DemonstrationPhase.APPROACH
        ]
        assert approach
        assert not np.allclose(
            adapter._fixed_start_position, approach[-1].target_position
        )
        assert all(
            abs(_angle_error(step.target_yaw, adapter.target.hand_yaw)) < 1.0e-9
            for step in planned
        )
        assert all(float(step.action[5]) == 0.0 for step in planned)
        assert all(
            float(step.action[6])
            == pytest.approx(
                float(DEFAULT_GRASP_PLANNING["initial_gripper_width_m"])
            )
            for step in planned
            if step.phase
            in {DemonstrationPhase.APPROACH, DemonstrationPhase.DESCEND}
        )

        executed_steps = 0
        for phase, phase_steps in groupby(planned, key=lambda step: step.phase):
            completed = not adapter.phase_requires_completion(phase)
            for planned_step in phase_steps:
                action = adapter.before_step(planned_step)
                assert float(action[5]) == 0.0
                environment.step(action[:6])
                adapter.validate_runtime_collision(phase)
                executed_steps += 1
                if adapter.phase_complete(phase):
                    completed = True
                    break
            assert completed, phase.name
        assert executed_steps < len(planned)
        assert adapter.grasp_established()
        adapter.validate_and_restore_handoff()

        after = environment.rollout_snapshot()
        assert environment.env_step == 0
        np.testing.assert_array_equal(after.applied_action, np.zeros(6))
        np.testing.assert_array_equal(after.fixed_pose_wxyz, socket_pose)
        assert float(
            environment._model.body_gravcomp[environment._peg_body_id]
        ) == held_gravcomp
        for key in episode_bias:
            np.testing.assert_array_equal(
                environment._observation_episode_bias[key], episode_bias[key]
            )
            np.testing.assert_array_equal(
                environment._observation_step_noise[key], step_noise[key]
            )
        restored_random_state = environment._random.get_state()
        assert restored_random_state[0] == random_state[0]
        np.testing.assert_array_equal(restored_random_state[1], random_state[1])
        assert restored_random_state[2:] == random_state[2:]
        state = act_state_from_snapshot(after, ACT_CONTRACT_V4)
        assert state.shape == (14,)
        assert np.isfinite(state).all()
    finally:
        environment.close()


def test_table_placement_rejects_an_exhausted_stability_budget() -> None:
    config = resolved_config(compose_single_arm_config("train"))
    environment = make_single_arm_environment(
        seed=11, camera_keys=("front",), render_mode=None,
        environment_config=config["environment"],
        policy_config=config["policy"],
    )
    try:
        environment.reset(seed=11)
        planning = {
            **DEFAULT_GRASP_PLANNING,
            "placement_settle_steps": 1,
            "placement_max_settle_steps": 1,
        }
        with pytest.raises(PlanningFailure, match="did not remain stable"):
            GraspThenInsertAdapter(environment, planning).prepare(11)
    finally:
        environment.close()


@pytest.mark.parametrize(
    ("task_id", "profile", "asset_id", "seed", "actor_dim", "requires_handoff"),
    [
        (
            "connector_insert",
            (
                "config/connector_insert/sb3/"
                "usb_a_phase_episode_noise_5deg_5m/train.yaml"
            ),
            "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v3",
            3,
            27,
            True,
        ),
        (
            "connector_insert",
            (
                "config/connector_insert/sb3/"
                "type_c_phase_episode_noise_5deg_5m/train.yaml"
            ),
            "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v3",
            5,
            27,
            True,
        ),
        (
            "charger_insert",
            "config/charger_insert/sb3/default/train.yaml",
            "charger_z_v1",
            7,
            27,
            True,
        ),
        (
            "gear_insert",
            "config/gear_insert/sb3/default/train.yaml",
            "native_z_involute_gear_recess_v1",
            11,
            27,
            True,
        ),
        (
            "gear_assembly",
            "config/gear_assembly/sb3/default/train.yaml",
            "factory_gear_assembly_v1",
            13,
            27,
            True,
        ),
    ],
)
def test_registered_insertion_task_planner_reaches_rl_handoff(
    task_id: str,
    profile: str,
    asset_id: str,
    seed: int,
    actor_dim: int,
    requires_handoff: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, source = compose_profile(ROOT / profile, expected_mode="train")
    config = OmegaConf.to_container(source, resolve=True)
    assert isinstance(config, dict)
    environment = make_single_arm_environment(
        seed=seed,
        camera_keys=("front", "wrist"),
        render_mode=None,
        environment_config=config["environment"],
        policy_config=config["policy"],
        include_grasp_fixture=True,
    )
    try:
        environment.reset(seed=seed)
        before = environment.rollout_snapshot()
        assert before.task_id == task_id
        assert before.asset_id == asset_id
        assert (
            max(end for _, end in before.policy_observation_slices.values())
            == actor_dim
        )

        adapter = GraspThenInsertAdapter(environment, DEFAULT_GRASP_PLANNING)
        planned = adapter.prepare(seed)
        assert planned
        np.testing.assert_allclose(
            adapter._fixed_start_arm_qpos[:-1],
            adapter._canonical_start_arm_qpos[:-1],
            atol=2.0e-3,
        )
        if task_id == "charger_insert":
            assert environment._hand_yaw_offset == pytest.approx(np.pi / 2.0)
            assert abs(
                adapter._fixed_start_arm_qpos[-1]
                - adapter._canonical_start_arm_qpos[-1]
            ) == pytest.approx(np.pi / 2.0, abs=2.0e-3)
        assert all(float(step.action[5]) == 0.0 for step in planned)
        lift_steps = [
            step for step in planned if step.phase == DemonstrationPhase.LIFT
        ]
        transfer_steps = [
            step for step in planned if step.phase == DemonstrationPhase.TRANSFER
        ]
        handoff_steps = [
            step for step in planned if step.phase == DemonstrationPhase.HANDOFF
        ]
        assert lift_steps and transfer_steps and handoff_steps
        lift_xy = lift_steps[0].target_position[:2]
        lift_height = lift_steps[-1].target_position[2]
        assert all(
            np.allclose(step.target_position[:2], lift_xy)
            for step in lift_steps
        )
        assert all(
            float(step.target_position[2]) == pytest.approx(float(lift_height))
            for step in transfer_steps
        )
        assert all(
            np.allclose(
                step.target_position[:2],
                adapter.target.hand_position[:2],
            )
            for step in handoff_steps
        )
        expected_gravcomp = float(adapter._saved_runtime["peg_gravcomp"])
        assert (
            float(environment._model.body_gravcomp[environment._peg_body_id])
            == expected_gravcomp
        )
        assert float(adapter._saved_runtime["gripper_hold_width"]) == pytest.approx(
            float(config["environment"]["gripper_hold_width"])
        )
        for key, attribute in (
            ("gripper_stiffness", "_gripper_stiffness"),
            ("gripper_damping", "_gripper_damping"),
            ("gripper_force_limit", "_gripper_force_limit"),
        ):
            assert float(getattr(environment, attribute)) == pytest.approx(
                float(config["environment"][key])
            )
        gripper_id = environment._gripper_ctrl_ids["single"]
        assert environment._model.actuator_gainprm[gripper_id, 0] == pytest.approx(
            float(config["environment"]["gripper_stiffness"])
        )
        assert environment._model.actuator_biasprm[gripper_id, 1] == pytest.approx(
            -float(config["environment"]["gripper_stiffness"])
        )
        assert environment._model.actuator_biasprm[gripper_id, 2] == pytest.approx(
            -float(config["environment"]["gripper_damping"])
        )
        np.testing.assert_allclose(
            environment._model.actuator_forcerange[gripper_id],
            [
                -float(config["environment"]["gripper_force_limit"]),
                float(config["environment"]["gripper_force_limit"]),
            ],
        )
        np.testing.assert_allclose(
            environment.rollout_snapshot().gripper_width,
            float(DEFAULT_GRASP_PLANNING["initial_gripper_width_m"]),
            atol=1.0e-3 if task_id == "gear_assembly" else 5.0e-4,
        )
        peg_qvel = environment._data.qvel[
            environment._peg_qvel_adr : environment._peg_qvel_adr + 6
        ]
        assert np.linalg.norm(peg_qvel[:3]) <= float(
            DEFAULT_GRASP_PLANNING["linear_velocity_tolerance_m_s"]
        )
        assert np.linalg.norm(peg_qvel[3:]) <= float(
            DEFAULT_GRASP_PLANNING["angular_velocity_tolerance_rad_s"]
        )

        def reject_runtime_pose_write(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("planning rollout wrote the object's free-joint pose")

        monkeypatch.setattr(
            environment, "_set_free_joint_pose", reject_runtime_pose_write
        )
        reached_handoff = True
        for phase, phase_steps in groupby(planned, key=lambda step: step.phase):
            completed = not adapter.phase_requires_completion(phase)
            for planned_step in phase_steps:
                action = adapter.before_step(planned_step)
                assert float(action[5]) == 0.0
                environment.step(action[:6])
                assert (
                    float(
                        environment._model.body_gravcomp[environment._peg_body_id]
                    )
                    == expected_gravcomp
                )
                adapter.validate_runtime_collision(phase)
                if adapter.phase_complete(phase):
                    completed = True
                    break
            if not completed and not requires_handoff:
                reached_handoff = False
                break
            assert completed, f"{task_id}:{phase.name}"
        if not reached_handoff:
            return
        assert adapter.grasp_established()
        adapter.validate_and_restore_handoff()

        after = environment.rollout_snapshot()
        assert after.task_id == task_id
        assert after.asset_id == asset_id
        assert environment.env_step == 0
        observation = adapter.raw_observation()
        assert observation["policy"].shape == (actor_dim,)
        assert np.isfinite(observation["policy"]).all()
    finally:
        environment.close()


def test_fixed_table_start_is_independent_of_episode_randomization() -> None:
    starts: list[np.ndarray] = []
    relative_heights: list[float] = []
    quaternions: list[np.ndarray] = []
    peg_positions: list[np.ndarray] = []
    table_peg_quaternions: list[np.ndarray] = []
    target_hand_positions: list[np.ndarray] = []
    target_hand_quaternions: list[np.ndarray] = []
    target_peg_quaternions: list[np.ndarray] = []
    for seed in (17, 29):
        config = resolved_config(compose_single_arm_config("train"))
        environment = make_single_arm_environment(
            seed=seed,
            camera_keys=("front", "wrist"),
            render_mode=None,
            environment_config=config["environment"],
            policy_config=config["policy"],
        )
        try:
            environment.reset(seed=seed)
            adapter = GraspThenInsertAdapter(environment, DEFAULT_GRASP_PLANNING)
            adapter.stage_for_collection(seed)
            starts.append(adapter._fixed_start_position.copy())
            relative_heights.append(
                float(adapter._fixed_start_position[2] - adapter._table_top)
            )
            quaternions.append(adapter._fixed_start_quaternion.copy())
            peg_positions.append(adapter._table_peg_position.copy())
            table_peg_quaternions.append(adapter._table_peg_quaternion.copy())
            assert adapter.target is not None
            target_hand_positions.append(adapter.target.hand_position.copy())
            target_hand_quaternions.append(
                adapter.target.hand_quaternion_wxyz.copy()
            )
            target_peg_quaternions.append(
                adapter.target.peg_quaternion_wxyz.copy()
            )
        finally:
            environment.close()

    anchor = np.asarray(DEFAULT_GRASP_PLANNING["table_anchor_xy"])
    for start in starts:
        np.testing.assert_allclose(start[:2], anchor, atol=1.0e-12)
    np.testing.assert_allclose(relative_heights[0], relative_heights[1], atol=1.0e-9)
    np.testing.assert_allclose(quaternions[0], quaternions[1], atol=1.0e-12)
    for quaternion in table_peg_quaternions:
        settled_rotation = R.from_quat(quaternion, scalar_first=True)
        tilt = settled_rotation.apply(np.asarray([0.0, 0.0, 1.0]))
        assert np.rad2deg(np.arccos(np.clip(tilt[2], -1.0, 1.0))) <= float(
            DEFAULT_GRASP_PLANNING["placement_tilt_tolerance_deg"]
        )
    np.testing.assert_allclose(
        target_hand_quaternions[0], target_hand_quaternions[1], atol=1.0e-12
    )
    np.testing.assert_allclose(
        target_peg_quaternions[0], target_peg_quaternions[1], atol=1.0e-12
    )
    assert not np.allclose(peg_positions[0][:2], peg_positions[1][:2])
    assert not np.allclose(target_hand_positions[0], target_hand_positions[1])


@pytest.mark.parametrize(
    ("profile", "expected_anchor", "gripper_atol"),
    [
        (
            "config/regular_insert/sb3/default/train.yaml",
            (-0.10, 0.04),
            5.0e-4,
        ),
        (
            "config/gear_assembly/sb3/default/train.yaml",
            (0.02, -0.21),
            1.0e-3,
        ),
    ],
)
def test_policy_evaluation_staging_matches_collection_fixed_start(
    profile: str,
    expected_anchor: tuple[float, float],
    gripper_atol: float,
) -> None:
    seed = 31
    config = _resolved_training_profile(profile)
    snapshots = []
    table_poses = []
    policy_observations = []
    for stage_method in ("stage_for_collection", "stage_for_policy"):
        environment = make_single_arm_environment(
            seed=seed,
            camera_keys=("front", "wrist"),
            render_mode=None,
            environment_config=config["environment"],
            policy_config=config["policy"],
        )
        try:
            environment.reset(seed=seed)
            adapter = GraspThenInsertAdapter(
                environment, DEFAULT_GRASP_PLANNING
            )
            getattr(adapter, stage_method)(seed)
            snapshots.append(environment.rollout_snapshot())
            policy_observations.append(
                np.asarray(adapter.raw_observation()["policy"]).copy()
            )
            table_poses.append(
                np.concatenate(
                    (
                        adapter._table_peg_position,
                        adapter._table_peg_quaternion,
                    )
                )
            )
        finally:
            environment.close()

    np.testing.assert_allclose(
        snapshots[0].eef_pos, snapshots[1].eef_pos, atol=1.0e-7
    )
    np.testing.assert_allclose(
        snapshots[0].eef_quat_wxyz,
        snapshots[1].eef_quat_wxyz,
        atol=1.0e-7,
    )
    np.testing.assert_allclose(
        snapshots[0].gripper_width,
        snapshots[1].gripper_width,
        atol=1.0e-7,
    )
    np.testing.assert_allclose(table_poses[0], table_poses[1], atol=1.0e-7)
    np.testing.assert_allclose(
        policy_observations[0], policy_observations[1], atol=1.0e-7
    )
    np.testing.assert_allclose(
        snapshots[1].eef_pos[:2],
        expected_anchor,
        atol=2.0e-3,
    )
    np.testing.assert_allclose(
        snapshots[1].gripper_width,
        DEFAULT_GRASP_PLANNING["initial_gripper_width_m"],
        atol=gripper_atol,
    )
