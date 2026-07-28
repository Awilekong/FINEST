from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from sim2real.action import ActionLimits, ActionPostprocessor
from sim2real.config import load_deployment_config
from sim2real.contract import INSERTION_DEPLOYMENT_CONTRACT
from sim2real.observation import ObservationBuilder
from sim2real.policy_artifact import load_policy_artifact, save_policy_artifact
from sim2real.transforms import (
    compose_pose_wxyz,
    down_quat_wxyz,
    euler_xyz_to_quat_wxyz,
    invert_pose_wxyz,
    quat_to_matrix_wxyz,
)
from sim2real.wrench import WrenchProcessor, WrenchProcessorConfig
from sim2real.xarm import XArmClient, XArmError
from script.sim2real.home_xarm import execute_home, home_preflight


def test_deployment_contract_has_exact_actor_layout() -> None:
    contract = INSERTION_DEPLOYMENT_CONTRACT
    assert sum(contract.observation_sizes) == contract.observation_dim == 25
    assert contract.observation_slices["wrist_wrench"] == slice(13, 19)
    assert contract.observation_slices["previous_applied_action"] == slice(19, 25)
    assert contract.position_step_m == (0.010, 0.010, 0.007)
    assert contract.action_ema_alpha == 0.07


def test_pose_composition_canonicalizes_simulator_quaternion_sign() -> None:
    api = np.concatenate(
        (
            np.asarray([0.5, 0.0, 0.3]),
            euler_xyz_to_quat_wxyz(np.pi, 0.0, np.deg2rad(-135.0)),
        )
    )
    identity = np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    fingertip = compose_pose_wxyz(api, identity)
    assert fingertip[np.argmax(np.abs(fingertip[3:])) + 3] >= 0.0
    np.testing.assert_allclose(
        quat_to_matrix_wxyz(fingertip[3:]), quat_to_matrix_wxyz(api[3:]), atol=1e-12
    )
    recovered = compose_pose_wxyz(fingertip, invert_pose_wxyz(identity))
    np.testing.assert_allclose(recovered[:3], api[:3], atol=1e-12)


def test_observation_builder_matches_25d_order_and_velocity() -> None:
    builder = ObservationBuilder(
        socket_position_base_m=[0.5, 0.0, 0.2],
        policy_from_api_pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    )
    first_pose = np.concatenate(([0.51, -0.01, 0.24], down_quat_wxyz(0.0)))
    first = builder.build(
        api_pose_base=first_pose,
        timestamp_s=10.0,
        processed_wrench=np.arange(6),
        previous_applied_action=np.arange(6) / 10.0,
    )
    assert first.observation.shape == (25,)
    np.testing.assert_allclose(first.observation[:3], [0.01, -0.01, 0.04])
    np.testing.assert_allclose(first.observation[7:13], 0.0)
    np.testing.assert_allclose(first.observation[13:19], np.arange(6))
    np.testing.assert_allclose(first.observation[19:25], np.arange(6) / 10.0)

    second_pose = first_pose.copy()
    second_pose[0] += 0.001
    second_pose[3:] = down_quat_wxyz(0.01)
    second = builder.build(
        api_pose_base=second_pose,
        timestamp_s=10.02,
        processed_wrench=np.zeros(6),
        previous_applied_action=np.zeros(6),
    )
    np.testing.assert_allclose(second.linear_velocity, [0.05, 0.0, 0.0], atol=1e-8)
    np.testing.assert_allclose(second.angular_velocity, [0.0, 0.0, 0.5], atol=1e-8)


def test_observation_builder_rejects_stale_or_slow_samples() -> None:
    builder = ObservationBuilder(
        socket_position_base_m=[0.0, 0.0, 0.0],
        policy_from_api_pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    )
    pose = np.concatenate(([0.0, 0.0, 0.1], down_quat_wxyz(0.0)))
    builder.build(
        api_pose_base=pose,
        timestamp_s=1.0,
        processed_wrench=np.zeros(6),
        previous_applied_action=np.zeros(6),
    )
    with pytest.raises(RuntimeError, match="interval"):
        builder.build(
            api_pose_base=pose,
            timestamp_s=1.2,
            processed_wrench=np.zeros(6),
            previous_applied_action=np.zeros(6),
        )


def test_wrench_processor_tares_six_axes_then_matches_simulator_ema() -> None:
    processor = WrenchProcessor(WrenchProcessorConfig(tare_samples=2, ema_alpha=0.25))
    first = processor.process([1, 2, 3, 0.1, 0.2, 0.3])
    second = processor.process([3, 4, 5, 0.3, 0.4, 0.5])
    assert not first.ready
    assert second.ready
    np.testing.assert_allclose(second.tare, [2, 3, 4, 0.2, 0.3, 0.4])
    third = processor.process([6, 7, 8, 0.6, 0.7, 0.8])
    np.testing.assert_allclose(third.corrected, [4, 4, 4, 0.4, 0.4, 0.4])
    np.testing.assert_allclose(third.processed, [1, 1, 1, 0.1, 0.1, 0.1])


def test_action_postprocessor_preserves_ema_and_reports_real_limit() -> None:
    processor = ActionPostprocessor(
        ActionLimits(
            max_translation_step_m=(0.0005, 0.0005, 0.00035),
            max_yaw_step_rad=0.0035,
        )
    )
    pose = np.concatenate(([0.5, 0.0, 0.25], down_quat_wxyz(0.0)))
    processor.reset(pose)
    sample = processor.process(np.ones(6), pose)
    np.testing.assert_allclose(sample.previous_applied_action, 0.0)
    np.testing.assert_allclose(sample.filtered_action, 0.07)
    np.testing.assert_allclose(sample.target_pose_base[:3] - pose[:3], [0.0005, 0.0005, 0.00035])
    np.testing.assert_allclose(sample.effective_action[:3], [0.05, 0.05, 0.05])
    assert sample.translation_was_limited
    assert not sample.yaw_was_limited


def test_action_postprocessor_rejects_non_downward_start() -> None:
    processor = ActionPostprocessor()
    tilted = np.concatenate(
        ([0.5, 0.0, 0.25], euler_xyz_to_quat_wxyz(np.pi, 0.1, 0.0))
    )
    with pytest.raises(RuntimeError, match="not aligned"):
        processor.reset(tilted)


class _StatefulPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("state", torch.zeros(1))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        self.state += 1.0
        return value + self.state

    @torch.jit.export
    def reset(self) -> None:
        self.state.zero_()


def test_policy_artifact_round_trip_preserves_metadata_and_reset(tmp_path: Path) -> None:
    artifact = tmp_path / "policy.ts"
    scripted = torch.jit.script(_StatefulPolicy())
    save_policy_artifact(scripted, artifact, {"contract_id": "test", "value": 7})
    loaded, metadata = load_policy_artifact(artifact)
    assert metadata == {"contract_id": "test", "value": 7}
    assert loaded(torch.zeros(1)).item() == 1.0
    assert loaded(torch.zeros(1)).item() == 2.0
    loaded.reset()
    assert loaded(torch.zeros(1)).item() == 1.0


def test_lab_config_is_readable_but_not_motion_ready() -> None:
    config = load_deployment_config(
        Path("sim2real/configs/xarm7_lab_model120.yaml")
    )
    assert config.robot.expected_serial == "XS130505P66E05"
    assert config.torch_num_threads == 4
    assert config.wrench.ema_alpha == 0.25
    assert len(config.motion_readiness_errors()) == 3


class _FakeArm:
    def __init__(self, *_args, **_kwargs) -> None:
        self.connected = True
        self.axis = 7
        self.version = "v2.7.1"
        self.state = 2
        self.mode = 0
        self.error_code = 0
        self.warn_code = 0
        self.cmd_num = 0
        self.mutations: list[str] = []

    def get_robot_sn(self):
        return 0, "XS130505P66E05"

    def get_position(self, **_kwargs):
        return 0, [500.0, 0.0, 250.0, np.pi, 0.0, 0.0]

    def get_servo_angle(self, **_kwargs):
        return 0, [0.0] * 7

    def get_ft_sensor_data(self, **_kwargs):
        return 0, [0.0] * 6

    def get_gripper_g2_position(self):
        return 0, 15

    def motion_enable(self, **_kwargs):
        self.mutations.append("motion_enable")
        return 0

    def set_mode(self, mode):
        self.mutations.append("set_mode")
        self.mode = mode
        return 0

    def set_state(self, state):
        self.mutations.append("set_state")
        self.state = state
        return 0

    def move_gohome(self, **_kwargs):
        self.mutations.append("move_gohome")
        return 0

    def get_is_moving(self):
        return 0, False

    def disconnect(self):
        self.connected = False


def test_xarm_client_read_is_non_mutating_and_unverified_motion_is_blocked() -> None:
    config = load_deployment_config(
        Path("sim2real/configs/xarm7_lab_model120.yaml")
    )
    arm = _FakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    state = client.read_state()
    assert state.gripper_position_mm == 15
    assert arm.mutations == []
    with pytest.raises(XArmError, match="not physically verified"):
        client.prepare_motion()
    assert arm.mutations == []


def test_home_preflight_is_read_only_and_marks_factory_home_disabled() -> None:
    config = load_deployment_config(
        Path("sim2real/configs/xarm7_lab_model120.yaml")
    )
    arm = _FakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    report = home_preflight(client)
    assert report["valid"]
    assert report["target"] == "xArm controller factory Home (diagnostic only)"
    assert not report["execution_allowed"]
    assert "contacted the table" in report["execution_disabled_reason"]
    assert arm.mutations == []


def test_factory_home_execution_is_disabled_without_robot_mutation() -> None:
    config = load_deployment_config(
        Path("sim2real/configs/xarm7_lab_model120.yaml")
    )
    arm = _FakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    with pytest.raises(XArmError, match="contacted the table"):
        execute_home(client, home_preflight(client))
    assert arm.mutations == []


def test_execute_cli_contains_three_independent_arming_requirements() -> None:
    source = Path("script/sim2real/run_xarm_policy.py").read_text(encoding="utf-8")
    assert "--enable-motion" in source
    assert "--config-sha256" in source
    assert "INSERTJOCO_CONTACT" in source
    assert json.loads(json.dumps({"ok": True})) == {"ok": True}
