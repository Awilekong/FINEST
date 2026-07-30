from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from sim2real.action import ActionLimits, ActionPostprocessor
from sim2real.config import load_deployment_config
from sim2real.contact import (
    ContactMode,
    ContactRecoveryConfig,
    ContactRecoverySupervisor,
)
from sim2real.contract import INSERTION_DEPLOYMENT_CONTRACT
from sim2real.observation import ObservationBuilder
from sim2real.policy_artifact import load_policy_artifact, save_policy_artifact
from sim2real.transforms import (
    compose_pose_wxyz,
    down_quat_wxyz,
    euler_xyz_to_quat_wxyz,
    invert_pose_wxyz,
    quat_to_matrix_wxyz,
    quat_wxyz_to_euler_xyz,
)
from sim2real.wrench import WrenchProcessor, WrenchProcessorConfig
from sim2real.xarm import XArmClient, XArmError
from script.sim2real.home_xarm import execute_home, home_preflight
from script.sim2real.position_xarm_for_policy import (
    execute_policy_start_positioning,
    policy_start_pose,
    policy_start_preflight,
)
from script.sim2real.commission_xarm_admittance import (
    admittance_preflight,
    candidate_reaction_thresholds,
    execute_admittance_hold,
    select_candidate,
)
from script.sim2real.commission_xarm_admittance_motion import (
    execute_admittance_z_round_trip,
)
from script.sim2real.commission_xarm_admittance_50hz import (
    execute_admittance_50hz_stream,
    execute_admittance_mode_compatibility,
)
from script.sim2real.commission_xarm_policy_contact import (
    _contact_stage_config,
    contact_stage_preflight,
    execute_active_admittance_retreat,
)
from script.sim2real.replay_contact_recovery import replay
from script.sim2real.retreat_xarm_z import execute_retreat, retreat_preflight
from script.sim2real.retreat_xarm_direct import execute_direct_retreat
from script.sim2real.run_xarm_full_trial import (
    _is_expected_policy_stop,
    _read_policy_error,
    _read_retreat_summary,
)
from script.sim2real.run_xarm_policy import _enforce_wrench_stops, _warmup_policy
from script.sim2real.teach_xarm import (
    enter_teach_mode,
    exit_teach_mode,
    teach_preflight,
)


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

    noisy = ObservationBuilder(
        socket_position_base_m=[0.5, 0.0, 0.2],
        policy_from_api_pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    ).build(
        api_pose_base=first_pose,
        timestamp_s=10.0,
        processed_wrench=np.zeros(6),
        previous_applied_action=np.zeros(6),
        socket_position_noise_m=[0.004, -0.002, 0.001],
    )
    np.testing.assert_allclose(noisy.observation[:3], [0.006, -0.008, 0.039])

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
    np.testing.assert_allclose(
        sample.target_pose_base[:3] - pose[:3], [0.0005, 0.0005, 0.00035]
    )
    np.testing.assert_allclose(sample.effective_action[:3], [0.05, 0.05, 0.05])
    assert sample.translation_was_limited
    assert not sample.yaw_was_limited


def test_action_postprocessor_rejects_non_downward_start() -> None:
    processor = ActionPostprocessor()
    tilted = np.concatenate(([0.5, 0.0, 0.25], euler_xyz_to_quat_wxyz(np.pi, 0.1, 0.0)))
    with pytest.raises(RuntimeError, match="not aligned"):
        processor.reset(tilted)


def test_action_postprocessor_anchors_repeated_yaw_to_measured_pose() -> None:
    processor = ActionPostprocessor(
        ActionLimits(
            max_translation_step_m=(0.010, 0.010, 0.007),
            max_yaw_step_rad=0.035,
        )
    )
    stationary = np.concatenate(([0.5, 0.0, 0.25], down_quat_wxyz(0.0)))
    processor.reset(stationary)
    samples = [processor.process([0, 0, 0, 0, 0, 1], stationary) for _ in range(100)]
    target_yaws = [
        quat_wxyz_to_euler_xyz(sample.target_pose_base[3:])[2]
        for sample in samples
    ]
    assert max(target_yaws) <= 0.035 + 1.0e-12
    assert target_yaws[-1] == pytest.approx(0.035 * (1.0 - 0.93**100))


def test_contact_recovery_blocks_only_inward_axis_and_unloads() -> None:
    supervisor = ContactRecoverySupervisor(
        ContactRecoveryConfig(
            enabled=True,
            verified=True,
            contact_force_enter_n=12.0,
            unload_until_force_n=8.0,
            contact_force_release_n=4.0,
            unload_step_m=0.0001,
            lateral_force_stop_n=12.0,
        )
    )
    decision = supervisor.step(
        [0.0002, -0.00015, -0.00035],
        [0.2, -0.3, -12.5, 0.0, 0.0, 0.0],
    )
    assert decision.mode is ContactMode.RECOVERY
    assert decision.entered_recovery
    assert decision.inward_motion_blocked
    assert decision.unloading
    np.testing.assert_allclose(
        decision.translation_m,
        [0.0002, -0.00015, 0.0001],
    )


def test_contact_recovery_unloads_high_axial_force_without_inward_request() -> None:
    supervisor = ContactRecoverySupervisor(
        ContactRecoveryConfig(
            enabled=True,
            verified=True,
            contact_force_enter_n=12.0,
            unload_until_force_n=8.0,
            contact_force_release_n=4.0,
            unload_step_m=0.0001,
            lateral_force_stop_n=12.0,
        )
    )
    decision = supervisor.step(
        [0.0002, -0.00015, 0.0],
        [0.2, -0.3, -12.5, 0.0, 0.0, 0.0],
    )
    assert decision.entered_recovery
    assert not decision.inward_motion_blocked
    assert decision.unloading
    np.testing.assert_allclose(
        decision.translation_m,
        [0.0002, -0.00015, 0.0001],
    )


def test_contact_recovery_limits_free_inward_approach_without_changing_xy() -> None:
    supervisor = ContactRecoverySupervisor(
        ContactRecoveryConfig(
            enabled=True,
            verified=True,
            max_inward_step_m=0.0001,
        )
    )
    decision = supervisor.step(
        [0.0002, -0.00015, -0.0005],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    assert decision.mode is ContactMode.FREE
    assert decision.requested_inward_step_m == pytest.approx(0.0005)
    np.testing.assert_allclose(
        decision.translation_m,
        [0.0002, -0.00015, -0.0001],
    )


def test_contact_recovery_uses_hysteresis_before_resuming_insertion() -> None:
    supervisor = ContactRecoverySupervisor(
        ContactRecoveryConfig(
            enabled=True,
            verified=True,
            contact_force_enter_n=10.0,
            unload_until_force_n=6.0,
            contact_force_release_n=3.0,
            enter_confirm_steps=1,
            release_confirm_steps=2,
            minimum_recovery_steps=3,
            maximum_recovery_steps=10,
            lateral_force_stop_n=8.0,
        )
    )
    entered = supervisor.step([0.0, 0.0, -0.0002], [0, 0, -11, 0, 0, 0])
    assert entered.mode is ContactMode.RECOVERY
    still_recovering = supervisor.step(
        [0.0001, 0.0, -0.0002],
        [0, 0, -2, 0, 0, 0],
    )
    assert not still_recovering.exited_recovery
    exited = supervisor.step(
        [0.0001, 0.0, -0.0002],
        [0, 0, -2, 0, 0, 0],
    )
    assert exited.exited_recovery
    assert supervisor.mode is ContactMode.FREE


def test_contact_recovery_still_hard_stops_large_lateral_force() -> None:
    supervisor = ContactRecoverySupervisor(
        ContactRecoveryConfig(
            enabled=True,
            verified=True,
            lateral_force_stop_n=5.0,
        )
    )
    decision = supervisor.step(
        [0.0001, 0.0, -0.0002],
        [6.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    assert decision.emergency_reason is not None
    assert "lateral force" in decision.emergency_reason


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


def test_policy_artifact_round_trip_preserves_metadata_and_reset(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "policy.ts"
    scripted = torch.jit.script(_StatefulPolicy())
    save_policy_artifact(scripted, artifact, {"contract_id": "test", "value": 7})
    loaded, metadata = load_policy_artifact(artifact)
    assert metadata == {"contract_id": "test", "value": 7}
    assert loaded(torch.zeros(1)).item() == 1.0
    assert loaded(torch.zeros(1)).item() == 2.0
    loaded.reset()
    assert loaded(torch.zeros(1)).item() == 1.0


def test_policy_warmup_does_not_advance_recurrent_state() -> None:
    scripted = torch.jit.script(_StatefulPolicy())
    _warmup_policy(scripted, torch)
    output = scripted(torch.zeros(25))
    np.testing.assert_allclose(output.numpy(), np.ones(25))


def test_policy_raw_contact_stop_precedes_wrench_ema() -> None:
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    raw_force = config.safety.stop_raw_force_norm_n + 0.1
    with pytest.raises(XArmError, match="raw force stop threshold exceeded"):
        _enforce_wrench_stops(
            config,
            raw_wrench=np.asarray([0.0, 0.0, -raw_force, 0.0, 0.0, 0.0]),
            processed_wrench=np.asarray([0.0, 0.0, -0.14, 0.0, 0.0, 0.0]),
        )


def test_lab_config_contains_commissioned_motion_profile() -> None:
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    assert config.robot.expected_serial == "XS130505P66E05"
    assert config.torch_num_threads == 4
    assert config.wrench.ema_alpha == 0.25
    assert config.observation_noise.seed == 0
    assert config.observation_noise.socket_position_step_std_m == (0.0, 0.0, 0.0)
    assert config.safety.max_translation_step_m == (0.010, 0.010, 0.007)
    assert config.safety.stop_raw_force_norm_n == 30.0
    assert config.safety.stop_raw_torque_norm_nm == 2.0
    assert not config.contact_recovery.enabled
    assert not config.contact_recovery.verified
    assert config.contact_recovery.contact_force_enter_n == 6.0
    assert config.contact_recovery.max_inward_step_m == 0.0001
    assert config.contact_recovery.unload_step_m == 0.0005
    assert config.native_admittance.enabled
    assert config.native_admittance.controller_mode == 7
    assert config.native_admittance.reference_frame == "base"
    assert config.native_admittance.compliant_axes == (0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    np.testing.assert_allclose(
        config.calibration.socket_position_base_m,
        [0.507764152, 0.010041032, 0.025741294],
    )
    assert config.motion_readiness_errors() == [
        "native admittance compliant axis/sign is not verified",
        "native admittance M/K/B parameters are not verified",
    ]


def _motion_ready_config():
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    return replace(
        config,
        contact_recovery=replace(config.contact_recovery, verified=True),
        native_admittance=replace(config.native_admittance, enabled=False),
    )


def _admittance_ready_config():
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    return replace(
        config,
        contact_recovery=replace(config.contact_recovery, verified=True),
        native_admittance=replace(
            config.native_admittance,
            enabled=True,
            controller_mode=0,
            controller_load_verified=True,
            controller_zero_verified=True,
            compliant_axis_verified=True,
            parameters_verified=True,
            command_mode_verified=True,
        ),
    )


def _mode7_admittance_ready_config():
    config = _admittance_ready_config()
    return replace(
        config,
        native_admittance=replace(config.native_admittance, controller_mode=7),
    )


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
        self.ft_sensor_mode = 0
        self.ft_sensor_enabled = 1
        self.angles = [0.0] * 7
        self.mutations: list[str] = []
        self.position_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
        self.last_position: tuple[tuple[object, ...], dict[str, object]] | None = None
        self.last_servo_cartesian: (
            tuple[tuple[object, ...], dict[str, object]] | None
        ) = None
        self.reaction_thresholds = [10.0, 10.0, 10.0, 0.08, 0.08, 0.08]

    def get_robot_sn(self):
        return 0, "XS130505P66E05"

    @property
    def position(self):
        if hasattr(self, "pose"):
            return self.pose.copy()
        return [500.0, 0.0, 250.0, np.pi, 0.0, 0.0]

    @property
    def ft_ext_force(self):
        return [0.0] * 6

    def get_state(self):
        return 0, self.state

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

    def clean_error(self):
        self.mutations.append("clean_error")
        return 0

    def set_mode(self, mode, **_kwargs):
        self.mutations.append("set_mode")
        self.mode = mode
        return 0

    def set_state(self, state):
        self.mutations.append("set_state")
        self.state = state
        return 0

    def set_ft_sensor_admittance_parameters(self, *_args, **_kwargs):
        self.mutations.append("set_ft_sensor_admittance_parameters")
        return 0

    def set_ft_sensor_enable(self, enabled):
        self.mutations.append("set_ft_sensor_enable")
        self.ft_sensor_enabled = enabled
        return 0

    def set_ft_sensor_mode(self, mode):
        self.mutations.append("set_ft_sensor_mode")
        self.ft_sensor_mode = mode
        if mode == 1:
            self.state = 5
        return 0

    def get_ft_sensor_mode(self):
        return 0, self.ft_sensor_mode

    def get_ft_sensor_config(self):
        return 0, [self.ft_sensor_mode, self.ft_sensor_enabled, 0, 8, 1000]

    def get_ft_sensor_error(self):
        return 0, 0

    def set_ft_admittance_ctrl_threshold(self, values):
        self.mutations.append("set_ft_admittance_ctrl_threshold")
        self.reaction_thresholds = list(values)
        return 0

    def get_ft_admittance_ctrl_threshold(self):
        return 0, self.reaction_thresholds.copy()

    def set_position(self, *args, **kwargs):
        self.mutations.append("set_position")
        self.last_position = (args, kwargs)
        self.position_calls.append((args, kwargs))
        return 0

    def set_servo_cartesian(self, *args, **kwargs):
        self.mutations.append("set_servo_cartesian")
        self.last_servo_cartesian = (args, kwargs)
        return 0

    def move_gohome(self, **_kwargs):
        self.mutations.append("move_gohome")
        return 0

    def get_is_moving(self):
        return 0, False

    def disconnect(self):
        self.connected = False


class _SleepingServoFakeArm(_FakeArm):
    def set_state(self, state):
        result = super().set_state(state)
        if state == 0:
            self.state = 2
        return result


class _StaleStateReportFakeArm(_FakeArm):
    def __init__(self, *_args, **_kwargs) -> None:
        super().__init__(*_args, **_kwargs)
        self.state = 5

    def get_state(self):
        return 0, 2


class _WrongFTModeFakeArm(_FakeArm):
    def get_ft_sensor_mode(self):
        return 0, 0


class _RetreatFakeArm(_FakeArm):
    def __init__(self, *_args, **_kwargs) -> None:
        super().__init__(*_args, **_kwargs)
        self.state = 4
        self.pose = [500.0, 0.0, 100.0, np.pi, 0.0, 0.0]

    def get_position(self, **_kwargs):
        return 0, self.pose.copy()

    def set_position(self, *args, **kwargs):
        result = super().set_position(*args, **kwargs)
        self.pose = list(args[:6])
        self.cmd_num = 0
        return result


class _Mode7DisablesAdmittanceFakeArm(_RetreatFakeArm):
    def set_mode(self, mode, **kwargs):
        result = super().set_mode(mode, **kwargs)
        if mode == 7:
            self.ft_sensor_mode = 0
        return result


class _Mode7ChangeStateFakeArm(_RetreatFakeArm):
    def __init__(self, *_args, **_kwargs) -> None:
        super().__init__(*_args, **_kwargs)
        self.mode7_state_zero_calls = 0

    def set_mode(self, mode, **kwargs):
        result = super().set_mode(mode, **kwargs)
        if mode == 7:
            self.state = 5
        return result

    def set_state(self, state):
        result = super().set_state(state)
        if self.mode == 7 and state == 0:
            self.mode7_state_zero_calls += 1
            if self.mode7_state_zero_calls == 1:
                self.state = 5
        return result


class _LoadedMode7RetreatFakeArm(_Mode7ChangeStateFakeArm):
    def get_ft_sensor_data(self, **_kwargs):
        force_z = -20.0 if self.pose[2] <= 100.0 else 0.0
        return 0, [0.0, 0.0, force_z, 0.0, 0.0, 0.0]


def test_xarm_client_read_is_non_mutating_until_explicit_motion_prepare() -> None:
    config = _motion_ready_config()
    arm = _FakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    state = client.read_state()
    assert state.gripper_position_mm == 15
    assert arm.mutations == []
    client.prepare_motion()
    assert client.motion_prepared
    assert arm.mutations == ["motion_enable", "set_mode", "set_state"]


def test_xarm_client_uses_active_state_query_over_stale_report_cache() -> None:
    config = _motion_ready_config()
    arm = _StaleStateReportFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    state = client.read_state(read_gripper=False)
    assert state.controller_state == 2
    assert arm.state == 5


def test_motion_prepare_accepts_mode_one_sleeping_idle_state() -> None:
    config = _motion_ready_config()
    arm = _SleepingServoFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    client.prepare_motion()
    assert client.motion_prepared
    assert arm.mode == 1
    assert arm.state == 2


def test_native_admittance_prepare_uses_official_mode_zero_and_never_auto_zeros() -> (
    None
):
    config = _admittance_ready_config()
    arm = _FakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    client.prepare_motion()
    assert client.motion_prepared
    assert client.admittance_prepared
    assert arm.mode == 0
    assert arm.ft_sensor_mode == 1
    assert arm.ft_sensor_enabled == 1
    assert arm.mutations == [
        "motion_enable",
        "set_mode",
        "set_state",
        "set_ft_sensor_admittance_parameters",
        "set_ft_sensor_admittance_parameters",
        "set_ft_sensor_enable",
        "set_ft_sensor_mode",
        "set_state",
        "set_state",
    ]
    assert "set_ft_sensor_zero" not in arm.mutations


def test_native_admittance_final_state_starts_ft_application() -> None:
    config = _admittance_ready_config()
    arm = _FakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    client.prepare_motion()
    assert client.motion_prepared
    assert client.admittance_prepared
    assert arm.mode == 0
    assert arm.state == 0
    assert arm.mutations[-2:] == ["set_state", "set_state"]


def test_native_admittance_mode7_prepare_rearms_once_and_sends_zero_target() -> None:
    config = _mode7_admittance_ready_config()
    arm = _Mode7ChangeStateFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    client.prepare_motion()
    assert client.motion_prepared
    assert client.admittance_prepared
    assert arm.mode == 7
    assert arm.ft_sensor_mode == 1
    assert arm.mode7_state_zero_calls == 2
    assert arm.mutations.count("set_mode") == 2
    assert arm.mutations[-1] == "set_position"
    assert arm.last_position is not None
    _, kwargs = arm.last_position
    assert kwargs["wait"] is False
    assert kwargs["is_radian"] is True


def test_native_admittance_mode7_commands_and_stop_restore_mode_zero() -> None:
    config = _mode7_admittance_ready_config()
    arm = _Mode7ChangeStateFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    state = client.read_state(read_gripper=False)
    target = compose_pose_wxyz(
        state.api_pose_base,
        config.calibration.policy_from_api_pose,
    )
    client.prepare_motion()
    assert client.command_fingertip_pose(
        target,
        current_api_pose=state.api_pose_base,
        command_buffer_count=0,
    )
    assert arm.mode == 7
    assert arm.mutations.count("set_position") == 2
    arm.mutations.clear()
    client.stop()
    assert arm.mode == 0
    assert arm.state == 4
    assert arm.ft_sensor_mode == 0
    assert arm.ft_sensor_enabled == 0
    assert arm.mutations == [
        "set_ft_sensor_mode",
        "set_ft_sensor_enable",
        "set_state",
        "set_mode",
    ]


def test_xarm_client_rejects_accumulated_yaw_target_error() -> None:
    config = _mode7_admittance_ready_config()
    arm = _Mode7ChangeStateFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    state = client.read_state(read_gripper=False)
    target = compose_pose_wxyz(
        state.api_pose_base,
        config.calibration.policy_from_api_pose,
    )
    target[3:] = down_quat_wxyz(0.1)
    client.prepare_motion()
    with pytest.raises(XArmError, match="target yaw exceeds"):
        client.command_fingertip_pose(
            target,
            current_api_pose=state.api_pose_base,
            command_buffer_count=0,
        )
    client.stop()


def test_contact_stage_replaces_policy_target_and_retreats_before_stop() -> None:
    config = _contact_stage_config(
        load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    )
    arm = _Mode7ChangeStateFakeArm()
    target = policy_start_pose(config)
    arm.pose = [
        *(target[:3] * 1.0e3).tolist(),
        np.pi,
        0.0,
        0.0,
    ]
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    report = contact_stage_preflight(client, config)
    assert report["valid"]
    client.prepare_motion()
    result = execute_active_admittance_retreat(
        client,
        config,
        output=None,
        timeout_s=0.1,
    )
    assert result["completed"]
    assert result["actual_retreat_mm"] == pytest.approx(5.0)
    assert arm.pose[2] == pytest.approx(target[2] * 1.0e3 + 5.0)
    assert arm.mutations.count("set_position") == 3
    assert arm.mode == 7
    assert arm.ft_sensor_mode == 1
    client.stop()
    assert arm.mode == 0
    assert arm.state == 4
    assert arm.ft_sensor_mode == 0


def test_contact_stage_accepts_expected_positive_x_start_offset() -> None:
    config = _contact_stage_config(
        load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    )
    arm = _RetreatFakeArm()
    offset = (0.005, 0.0)
    target = policy_start_pose(config, start_offset_xy_m=offset)
    arm.pose = [*(target[:3] * 1.0e3).tolist(), np.pi, 0.0, 0.0]
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    report = contact_stage_preflight(
        client,
        config,
        expected_start_offset_xy_m=offset,
    )
    assert report["valid"]
    assert report["expected_start_offset_xy_mm"] == [5.0, 0.0]


def test_contact_stage_retreat_allows_existing_load_but_requires_unloading() -> None:
    config = _contact_stage_config(
        load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    )
    arm = _LoadedMode7RetreatFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    client.prepare_motion()
    result = execute_active_admittance_retreat(
        client,
        config,
        output=None,
        timeout_s=0.1,
    )
    assert result["completed"]
    assert result["initial_force_n"] == pytest.approx(20.0)
    assert result["force_abort_n"] == pytest.approx(22.0)
    assert result["maximum_force_n"] == pytest.approx(20.0)
    assert result["final_state"]["wrist_wrench"][2] == pytest.approx(0.0)
    client.stop()


def test_ft_sampling_recovery_only_enables_sensor_sampling() -> None:
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    arm = _FakeArm()
    arm.state = 4
    arm.ft_sensor_enabled = 0
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    before = client.read_ft_sensor_status()
    assert not before.started
    assert arm.mutations == []
    after = client.enable_ft_sampling()
    assert after.started
    assert after.app_mode == 0
    assert after.error_code == 0
    assert arm.mutations == ["set_ft_sensor_enable"]
    assert "set_ft_sensor_zero" not in arm.mutations
    assert "motion_enable" not in arm.mutations
    assert "set_mode" not in arm.mutations
    assert "set_state" not in arm.mutations


def test_ft_sampling_recovery_is_non_mutating_when_already_started() -> None:
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    arm = _FakeArm()
    arm.state = 4
    arm.ft_sensor_enabled = 1
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    status = client.enable_ft_sampling()
    assert status.started
    assert arm.mutations == []


def test_upward_retreat_uses_only_mode_zero_bounded_position_steps() -> None:
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    arm = _RetreatFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    report = retreat_preflight(client)
    assert report["valid"]
    assert arm.mutations == []
    result = execute_retreat(client, report, distance_mm=1.0, step_mm=0.5)
    assert result["executed"]
    assert result["actual_retreat_mm"] == pytest.approx(1.0)
    assert arm.pose[2] == pytest.approx(101.0)
    assert arm.state == 4
    assert arm.ft_sensor_enabled == 1
    assert arm.mutations == [
        "motion_enable",
        "set_mode",
        "set_state",
        "set_position",
        "set_position",
        "set_state",
    ]


def test_direct_retreat_sends_one_mode_zero_100mm_command() -> None:
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    arm = _RetreatFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    client.motion_prepared = True
    client.admittance_prepared = True
    arm.mode = 7
    arm.ft_sensor_mode = 1
    result = execute_direct_retreat(client, config)
    assert result["executed"]
    assert result["actual_retreat_mm"] == pytest.approx(100.0)
    assert result["ft_sampling_started"]
    assert result["ft_application_mode"] == 0
    assert arm.pose[2] == pytest.approx(200.0)
    assert arm.mutations.count("set_position") == 1
    assert arm.ft_sensor_enabled == 1
    assert arm.ft_sensor_mode == 0
    assert arm.state == 4


def test_full_trial_recognizes_expected_stop_and_completed_retreat(
    tmp_path: Path,
) -> None:
    policy_log = tmp_path / "policy.jsonl"
    policy_log.write_text(
        json.dumps({"mode": "execute", "step": 0})
        + "\n"
        + json.dumps(
            {
                "mode": "direct_mode0_retreat_summary",
                "executed": True,
                "actual_retreat_mm": 100.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    stdout_log = tmp_path / "policy.stdout.log"
    stdout_log.write_text(
        '{"policy_error": "raw torque stop threshold exceeded: 2.010 Nm"}\n'
        "Traceback (most recent call last):\n",
        encoding="utf-8",
    )
    retreat = _read_retreat_summary(policy_log)
    error = _read_policy_error(stdout_log)
    assert retreat is not None
    assert retreat["executed"]
    assert retreat["actual_retreat_mm"] == 100.0
    assert error == "raw torque stop threshold exceeded: 2.010 Nm"
    assert _is_expected_policy_stop(error)


def test_policy_start_positioning_uses_staged_mode_zero_route() -> None:
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    arm = _RetreatFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    report = policy_start_preflight(client, safe_z_mm=150.0)
    assert report["valid"]
    result = execute_policy_start_positioning(client, report)
    target = policy_start_pose(config)
    assert result["executed"]
    assert len(result["segments"]) == 4
    np.testing.assert_allclose(arm.pose[:3], target[:3] * 1.0e3)
    assert arm.pose[3:] == pytest.approx([np.pi, 0.0, 0.0])
    assert arm.mutations.count("set_position") == 4
    assert arm.mode == 0
    assert arm.state == 4


def test_policy_start_pose_supports_trained_positive_x_offset() -> None:
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    centered = policy_start_pose(config)
    shifted = policy_start_pose(config, start_offset_xy_m=(0.005, 0.0))
    np.testing.assert_allclose(shifted[:3] - centered[:3], [0.005, 0.0, 0.0])
    with pytest.raises(ValueError, match="trained"):
        policy_start_pose(config, start_offset_xy_m=(0.0201, 0.0))


def test_policy_start_positioning_accepts_faster_one_click_speeds() -> None:
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    arm = _RetreatFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    report = policy_start_preflight(client, safe_z_mm=150.0)
    result = execute_policy_start_positioning(
        client,
        report,
        route_speed_mm_s=20.0,
        descent_speed_mm_s=10.0,
    )
    assert result["route_speed_mm_s"] == 20.0
    assert result["descent_speed_mm_s"] == 10.0
    assert [call[1]["speed"] for call in arm.position_calls] == [20.0, 20.0, 20.0, 10.0]


def test_static_admittance_commissioning_sends_no_motion_commands() -> None:
    config = _admittance_ready_config()
    arm = _RetreatFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    report = admittance_preflight(client)
    assert report["valid"]
    result = execute_admittance_hold(
        client,
        report,
        duration_s=0.05,
        max_drift_mm=1.0,
    )
    assert result["executed"]
    assert result["sample_count"] >= 1
    assert "set_position" not in arm.mutations
    assert "set_servo_cartesian" not in arm.mutations
    assert result["commands_sent"] == 0
    assert arm.ft_sensor_mode == 0
    assert arm.ft_sensor_enabled == 0
    assert arm.state == 4


def test_admittance_z_motion_commissioning_moves_out_and_returns() -> None:
    config = _admittance_ready_config()
    arm = _RetreatFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    report = admittance_preflight(client)
    result = execute_admittance_z_round_trip(
        client,
        report,
        distance_mm=1.0,
    )
    assert result["executed"]
    assert result["commands_sent"] == 2
    assert result["post_transition_rearmed_state"] in (0, 1, 2)
    assert result["post_transition_rearmed_ft_mode"] == 1
    assert result["outward_motion"]["target_position_m"][2] == pytest.approx(0.101)
    assert result["return_motion"]["target_position_m"][2] == pytest.approx(0.100)
    assert result["maximum_round_trip_error_mm"] == pytest.approx(0.0)
    assert arm.mutations.count("set_position") == 2
    assert arm.pose[2] == pytest.approx(100.0)
    assert arm.ft_sensor_mode == 0
    assert arm.ft_sensor_enabled == 0
    assert arm.state == 4


def test_admittance_50hz_commissioning_streams_bounded_targets() -> None:
    config = _admittance_ready_config()
    arm = _RetreatFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    report = admittance_preflight(client)
    result = execute_admittance_50hz_stream(
        client,
        report,
        duration_s=0.06,
        amplitude_mm=0.5,
    )
    assert result["executed"]
    assert result["command_rate_hz"] == pytest.approx(50.0)
    assert result["command_count"] == 3
    assert result["acceptance"]["all_commands_accepted"]
    assert result["active_ft_mode_after_stream"] == 1
    assert result["maximum_command_buffer_count"] == 0
    assert arm.mutations.count("set_position") == 4
    assert arm.ft_sensor_mode == 0
    assert arm.ft_sensor_enabled == 0
    assert arm.state == 4


def test_mode7_admittance_50hz_preserves_ft_application_and_returns_safe() -> None:
    config = _admittance_ready_config()
    arm = _RetreatFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    report = admittance_preflight(client)
    result = execute_admittance_50hz_stream(
        client,
        report,
        duration_s=0.06,
        amplitude_mm=0.5,
        controller_mode=7,
    )
    assert result["executed"]
    assert result["controller_mode"] == 7
    assert result["acceptance"]["controller_mode"]
    assert result["mode7_switch_snapshot"]["ft_mode"] == 1
    assert arm.mutations.count("set_position") == 4
    assert arm.ft_sensor_mode == 0
    assert arm.ft_sensor_enabled == 0
    assert arm.state == 4
    assert arm.mode == 0


def test_mode7_admittance_rejects_firmware_that_drops_ft_application() -> None:
    config = _admittance_ready_config()
    arm = _Mode7DisablesAdmittanceFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    report = admittance_preflight(client)
    with pytest.raises(XArmError, match="did not preserve native admittance"):
        execute_admittance_50hz_stream(
            client,
            report,
            duration_s=0.06,
            amplitude_mm=0.5,
            controller_mode=7,
        )
    assert arm.mutations.count("set_position") == 0
    assert arm.ft_sensor_mode == 0
    assert arm.ft_sensor_enabled == 0
    assert arm.state == 4
    assert arm.mode == 0


def test_mode7_compatibility_only_sends_zero_target_heartbeat() -> None:
    config = _admittance_ready_config()
    arm = _RetreatFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    report = admittance_preflight(client)
    result = execute_admittance_mode_compatibility(
        client,
        report,
        controller_mode=7,
    )
    assert result["mode_admittance_compatible"]
    assert not result["validated_50hz"]
    assert arm.mutations.count("set_position") == 10
    assert result["mode7_zero_target_heartbeat"]["translation_drift_mm"] == pytest.approx(
        0.0
    )
    assert arm.state == 4
    assert arm.mode == 0


def test_mode7_change_state_is_rearmed_without_reissuing_mode_change() -> None:
    config = _admittance_ready_config()
    arm = _Mode7ChangeStateFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    report = admittance_preflight(client)
    result = execute_admittance_mode_compatibility(
        client,
        report,
        controller_mode=7,
    )
    assert result["mode7_delayed_rearm_attempted"]
    assert arm.mode7_state_zero_calls == 2
    assert arm.mutations.count("set_mode") == 3
    assert arm.mutations.count("set_position") == 10


def test_admittance_commissioning_candidate_overrides_are_not_production_mutations() -> (
    None
):
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    known = select_candidate(config, "lab-known")
    base_z = select_candidate(config, "base-z")
    assert config.native_admittance.command_mode_verified
    assert config.native_admittance.controller_mode == 7
    assert config.native_admittance.reference_frame == "base"
    assert config.native_admittance.compliant_axes == (0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    assert known.native_admittance.reference_frame == "base"
    assert known.native_admittance.controller_mode == 0
    assert known.native_admittance.enabled
    assert known.native_admittance.compliant_axes == (1.0, 1.0, 1.0, 0.0, 0.0, 0.0)
    assert known.native_admittance.stiffness[:3] == (2000.0, 2000.0, 1600.0)
    assert base_z.native_admittance.reference_frame == "base"
    assert base_z.native_admittance.enabled
    assert (
        base_z.native_admittance.compliant_axes
        == config.native_admittance.compliant_axes
    )
    assert base_z.native_admittance.mass[2] == 0.08
    assert base_z.native_admittance.stiffness[2] == 1600.0
    assert base_z.native_admittance.damping[2] == 0.35
    assert candidate_reaction_thresholds("base-z") is None
    assert candidate_reaction_thresholds("base-z-entry-isolation") == (
        50.0,
        50.0,
        50.0,
        2.0,
        2.0,
        2.0,
    )


def test_admittance_entry_isolation_restores_reaction_thresholds() -> None:
    config = _admittance_ready_config()
    arm = _RetreatFakeArm()
    original = arm.reaction_thresholds.copy()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    report = admittance_preflight(client)
    result = execute_admittance_hold(
        client,
        report,
        duration_s=0.05,
        max_drift_mm=1.0,
        reaction_thresholds=candidate_reaction_thresholds(
            "base-z-entry-isolation"
        ),
    )
    assert result["executed"]
    assert result["applied_reaction_thresholds"] == [50.0, 50.0, 50.0, 2.0, 2.0, 2.0]
    assert arm.reaction_thresholds == original
    assert arm.mutations.count("set_ft_admittance_ctrl_threshold") == 2


def test_native_admittance_uses_mode_zero_position_commands_and_limits_buffer() -> None:
    config = _admittance_ready_config()
    arm = _FakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    state = client.read_state(read_gripper=False)
    target = compose_pose_wxyz(
        state.api_pose_base,
        config.calibration.policy_from_api_pose,
    )
    client.prepare_motion()
    assert client.command_fingertip_pose(
        target,
        current_api_pose=state.api_pose_base,
        command_buffer_count=0,
    )
    assert arm.last_position is not None
    _, kwargs = arm.last_position
    assert kwargs["is_radian"] is True
    assert kwargs["wait"] is False
    mutation_count = len(arm.mutations)
    assert not client.command_fingertip_pose(
        target,
        current_api_pose=state.api_pose_base,
        command_buffer_count=1,
    )
    assert len(arm.mutations) == mutation_count
    with pytest.raises(XArmError, match="command buffer exceeded"):
        client.command_fingertip_pose(
            target,
            current_api_pose=state.api_pose_base,
            command_buffer_count=2,
        )


def test_native_admittance_stop_disables_force_mode_before_controller_stop() -> None:
    config = _admittance_ready_config()
    arm = _FakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    client.prepare_motion()
    arm.mutations.clear()
    client.stop()
    assert not client.motion_prepared
    assert not client.admittance_prepared
    assert arm.ft_sensor_mode == 0
    assert arm.ft_sensor_enabled == 0
    assert arm.state == 4
    assert arm.mutations == [
        "set_ft_sensor_mode",
        "set_ft_sensor_enable",
        "set_state",
    ]


def test_native_admittance_failed_startup_cleans_up_before_raising() -> None:
    config = _admittance_ready_config()
    arm = _WrongFTModeFakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    with pytest.raises(XArmError, match="startup was not confirmed"):
        client.prepare_motion()
    assert not client.motion_prepared
    assert not client.admittance_prepared
    assert arm.ft_sensor_mode == 0
    assert arm.ft_sensor_enabled == 0
    assert arm.state == 4
    assert arm.mutations[-3:] == [
        "set_ft_sensor_mode",
        "set_ft_sensor_enable",
        "set_state",
    ]


def test_motion_prepare_blocks_uncommissioned_contact_recovery() -> None:
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    config = replace(
        config,
        contact_recovery=replace(
            config.contact_recovery,
            enabled=True,
            verified=False,
        ),
        native_admittance=replace(config.native_admittance, enabled=False),
    )
    arm = _FakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    with pytest.raises(XArmError, match="contact-recovery thresholds"):
        client.prepare_motion()
    assert arm.mutations == []


def test_xarm_client_still_blocks_an_unverified_profile() -> None:
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    unverified = replace(
        config,
        calibration=replace(
            config.calibration,
            policy_from_api_verified=False,
        ),
    )
    arm = _FakeArm()
    client = XArmClient(unverified, api_factory=lambda *_args, **_kwargs: arm)
    with pytest.raises(XArmError, match="not physically verified"):
        client.prepare_motion()
    assert arm.mutations == []


def test_home_preflight_is_read_only_and_marks_factory_home_disabled() -> None:
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    arm = _FakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    report = home_preflight(client)
    assert report["valid"]
    assert report["target"] == "xArm controller factory Home (diagnostic only)"
    assert not report["execution_allowed"]
    assert "contacted the table" in report["execution_disabled_reason"]
    assert arm.mutations == []


def test_factory_home_execution_is_disabled_without_robot_mutation() -> None:
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    arm = _FakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    with pytest.raises(XArmError, match="contacted the table"):
        execute_home(client, home_preflight(client))
    assert arm.mutations == []


def test_teach_mode_requires_read_only_preflight_then_explicit_entry() -> None:
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    arm = _FakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    report = teach_preflight(client)
    assert report["valid"]
    assert arm.mutations == []
    enter_teach_mode(client, report)
    assert arm.mode == 2
    assert arm.state == 0
    assert arm.mutations == ["motion_enable", "set_mode", "set_state"]


def test_teach_preflight_accepts_lab_state_five_when_other_gates_are_clean() -> None:
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    arm = _FakeArm()
    arm.state = 5
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    report = teach_preflight(client)
    assert report["valid"]
    assert report["controller_state"] == 5
    assert arm.mutations == []


def test_exit_teach_mode_stops_then_returns_to_position_mode() -> None:
    config = load_deployment_config(Path("sim2real/configs/xarm7_lab_model120.yaml"))
    arm = _FakeArm()
    client = XArmClient(config, api_factory=lambda *_args, **_kwargs: arm)
    exit_teach_mode(client)
    assert arm.state == 4
    assert arm.mode == 0
    assert arm.mutations == ["set_state", "set_mode"]


def test_execute_cli_contains_three_independent_arming_requirements() -> None:
    source = Path("script/sim2real/run_xarm_policy.py").read_text(encoding="utf-8")
    assert "--enable-motion" in source
    assert "--config-sha256" in source
    assert "INSERTJOCO_CONTACT" in source
    assert json.loads(json.dumps({"ok": True})) == {"ok": True}


def test_contact_recovery_replay_uses_existing_deployment_log_shape(
    tmp_path: Path,
) -> None:
    config_data = yaml.safe_load(
        Path("sim2real/configs/xarm7_lab_model120.yaml").read_text(encoding="utf-8")
    )
    config_data["contact_recovery"]["enabled"] = True
    config_data["contact_recovery"]["verified"] = True
    replay_config = tmp_path / "replay_config.yaml"
    replay_config.write_text(
        yaml.safe_dump(config_data, sort_keys=False),
        encoding="utf-8",
    )
    source = tmp_path / "episode.jsonl"
    row = {
        "step": 8,
        "elapsed_s": 0.16,
        "api_pose_base": [0.5, 0.0, 0.1, 0.0, 1.0, 0.0, 0.0],
        "processed_wrench": [0.0, 0.0, -13.0, 0.0, 0.0, 0.0],
        "target_fingertip_pose_base": [
            0.5002,
            -0.0001,
            0.0997,
            0.0,
            1.0,
            0.0,
            0.0,
        ],
    }
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    rows = replay(replay_config, source)
    assert len(rows) == 1
    decision = rows[0]["contact_recovery"]
    assert decision["entered_recovery"]
    assert decision["inward_motion_blocked"]
    assert decision["translation_m"][2] > 0.0
