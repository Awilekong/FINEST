from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.deployment.sim2real_insert.export import export_actor  # noqa: E402
from envs.deployment.sim2real_insert import rdk1 as rdk1_module  # noqa: E402
from envs.deployment.sim2real_insert.rdk1 import FlexivRdk1Robot  # noqa: E402
from envs.deployment.sim2real_insert.runtime import (  # noqa: E402
    RobotState,
    Sim2RealController,
    Sim2RealSafety,
    build_deployment_observation,
)


class DummyLstmActor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("state", torch.zeros(1, 1))

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        output = observation[:, :6] * 0.0 + self.state
        self.state += 1.0
        return output

    @torch.jit.export
    def reset(self) -> None:
        self.state.zero_()


class UnionReturnLstmActor(nn.Module):
    """Match MJLab's shared TorchScript/ONNX recurrent return annotation."""

    def __init__(self) -> None:
        super().__init__()
        self.onnx = False
        self.register_buffer("state", torch.zeros(1, 1))

    def forward(
        self, observation: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        output = observation[:, :6] * 0.0 + self.state
        self.state += 1.0
        if self.onnx:
            return output, self.state, self.state
        return output

    @torch.jit.export
    def reset(self) -> None:
        self.state.zero_()


class NonFiniteActor(nn.Module):
    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return torch.full(
            (observation.shape[0], 6),
            float("nan"),
            dtype=observation.dtype,
        )

    @torch.jit.export
    def reset(self) -> None:
        pass


class FakeClock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value

    def sleep(self, duration: float) -> None:
        self.value += max(0.0, duration)


class MockRobot:
    version = "1.9"

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.commands: list[np.ndarray] = []
        self.holds = 0
        self.wrench = np.zeros(6)

    def get_state(self) -> RobotState:
        return RobotState(
            tcp_pose=np.array([0.0, 0.0, 0.02, 1.0, 0.0, 0.0, 0.0]),
            tcp_velocity=np.zeros(6),
            tcp_local_wrench=self.wrench.copy(),
            received_monotonic_s=self.clock(),
        )

    def send_target_pose(self, pose_wxyz: np.ndarray) -> None:
        self.commands.append(pose_wxyz.copy())

    def hold_current_pose(self) -> None:
        self.holds += 1

    def stop(self) -> None:
        pass


class DelayedMockRobot(MockRobot):
    def get_state(self) -> RobotState:
        self.clock.value += 0.05
        return super().get_state()


class HardStopMockRobot(MockRobot):
    def get_state(self) -> RobotState:
        self.wrench[0] = 61.0 if self.clock.value >= 0.5 else 0.0
        return super().get_state()


class RuntimeErrorMockRobot(MockRobot):
    def __init__(self, clock: FakeClock, *, fail_after: int) -> None:
        super().__init__(clock)
        self.calls = 0
        self.fail_after = fail_after

    def get_state(self) -> RobotState:
        self.calls += 1
        if self.calls > self.fail_after:
            raise RuntimeError("synthetic robot state failure")
        return super().get_state()


class MockRdkRobot:
    def __init__(self, serial_number: str, *, software: str = "3.11.1") -> None:
        self.serial_number = serial_number
        self.software = software
        self.modes: list[str] = []
        self.zero_commands: list[tuple[str, dict]] = []
        self.nullspace: list[float] | None = None
        self.force_axes: list[bool] | None = None
        self.max_contact_wrench: list[float] | None = None
        self.cartesian_commands: list[tuple[object, ...]] = []

    def info(self) -> SimpleNamespace:
        return SimpleNamespace(software_ver=self.software, model_name="Rizon 4s")

    def states(self) -> SimpleNamespace:
        return SimpleNamespace(
            q=np.zeros(7),
            tcp_pose=np.array([0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0]),
            tcp_vel=np.zeros(6),
            ext_wrench_in_tcp=np.zeros(6),
        )

    def fault(self) -> bool:
        return False

    def Enable(self) -> None:
        pass

    def operational(self) -> bool:
        return True

    def SwitchMode(self, mode: str) -> None:
        self.modes.append(mode)

    def ExecutePrimitive(self, name: str, arguments: dict) -> None:
        self.zero_commands.append((name, arguments))

    def primitive_states(self) -> dict[str, bool]:
        return {"terminated": True}

    def SetNullSpacePosture(self, values: list[float]) -> None:
        self.nullspace = values

    def SetForceControlAxis(self, values: list[bool]) -> None:
        self.force_axes = values

    def SetMaxContactWrench(self, values: list[float]) -> None:
        self.max_contact_wrench = values

    def SendCartesianMotionForce(self, *values: object) -> None:
        self.cartesian_commands.append(values)

    def Stop(self) -> None:
        pass


def _mock_rdk_module(robot: MockRdkRobot) -> SimpleNamespace:
    return SimpleNamespace(
        Robot=lambda _serial: robot,
        Mode=SimpleNamespace(
            NRT_PRIMITIVE_EXECUTION="primitive",
            NRT_CARTESIAN_MOTION_FORCE="cartesian_force",
        ),
    )


def _export_dummy(
    tmp_path: Path, *, shape: str = "circle"
) -> tuple[Path, Path]:
    asset_id = {
        "circle": "circle_clearance_0p1mm_rect_fixture_rlscale1p5_v2",
        "square": "square_clearance_0p1mm_rect_fixture_rlscale1p5_v2",
    }[shape]
    return export_actor(
        actor=DummyLstmActor(),
        observation_mean=torch.zeros(25),
        observation_variance=torch.ones(25),
        normalization_epsilon=1.0e-8,
        normalization_clip=5.0,
        config={"environment": {"task_id": "sim2real_insert"}},
        asset_id=asset_id,
        shape=shape,
        output_path=tmp_path / f"actor_{shape}.pt",
    )


def test_rdk1_adapter_checks_versions_and_zeros_ft_sensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot = MockRdkRobot("Rizon4s-test")
    monkeypatch.setattr(
        rdk1_module.importlib,
        "import_module",
        lambda _name: _mock_rdk_module(robot),
    )
    monkeypatch.setattr(
        rdk1_module.importlib.metadata,
        "version",
        lambda _name: "1.9.1",
    )
    adapter = FlexivRdk1Robot("Rizon4s-test")
    adapter.enable_and_switch_mode(
        hard_force_n=60.0,
        hard_torque_nm=2.5,
        max_linear_velocity_m_s=0.03,
        max_angular_velocity_rad_s=0.5,
    )
    assert adapter.robot_software_version == "3.11.1"
    assert robot.zero_commands == [("ZeroFTSensor", {})]
    assert robot.modes == ["primitive", "cartesian_force"]
    assert robot.nullspace == [0.0] * 7
    assert robot.force_axes == [False] * 6
    assert robot.max_contact_wrench == [60.0] * 3 + [2.5] * 3
    adapter.send_target_pose(np.array([0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0]))
    assert robot.cartesian_commands[-1][3:] == (0.03, 0.5)


def test_rdk1_adapter_rejects_robot_software_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot = MockRdkRobot("Rizon4s-test", software="3.10.4")
    monkeypatch.setattr(
        rdk1_module.importlib,
        "import_module",
        lambda _name: _mock_rdk_module(robot),
    )
    monkeypatch.setattr(
        rdk1_module.importlib.metadata,
        "version",
        lambda _name: "1.9.0",
    )
    with pytest.raises(RuntimeError, match="software mismatch"):
        FlexivRdk1Robot("Rizon4s-test")


def test_torchscript_actor_contains_normalization_and_reset(tmp_path: Path) -> None:
    actor_path, manifest_path = _export_dummy(tmp_path)
    actor = torch.jit.load(str(actor_path))
    output = actor(torch.ones(1, 25))
    assert output.shape == (1, 6)
    actor.reset()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["contract_id"] == "sim2real_insert.v1"
    assert manifest["action"]["yaw_masked"] is True
    assert manifest["action"]["reference"] == "measured_tcp"
    assert "contact_search_adapter" not in manifest["action"]
    assert "orientation_stabilizer" not in manifest["action"]
    assert len(manifest["normalization"]["mean"]) == 25
    assert manifest["success"]["center_error_m"] == 0.00005
    assert manifest["success"]["square_yaw_tolerance_rad"] is None
    assert manifest["deployment"]["hard_force_n"] == 60.0
    assert manifest["deployment"]["hard_torque_nm"] == 2.5
    assert manifest["deployment"]["max_linear_velocity_m_s"] == 0.03
    assert manifest["deployment"]["max_angular_velocity_rad_s"] == 0.5
    assert manifest["artifact"]["actor_filename"] == actor_path.name
    assert len(manifest["artifact"]["actor_sha256"]) == 64


def test_deployment_rejects_actor_tampering(tmp_path: Path) -> None:
    actor_path, manifest_path = _export_dummy(tmp_path)
    with actor_path.open("ab") as stream:
        stream.write(b"tampered")
    clock = FakeClock()
    with pytest.raises(ValueError, match="SHA-256"):
        Sim2RealController(
            robot=MockRobot(clock),
            actor_path=actor_path,
            manifest_path=manifest_path,
            hole_position_m=np.zeros(3),
            hole_quaternion_wxyz=np.array([1, 0, 0, 0], dtype=float),
            task="circle",
            log_path=tmp_path / "tampered.jsonl",
            clock=clock,
            sleeper=clock.sleep,
        )


def test_torchscript_export_refines_mjlab_union_return(tmp_path: Path) -> None:
    actor_path, _ = export_actor(
        actor=UnionReturnLstmActor(),
        observation_mean=torch.zeros(25),
        observation_variance=torch.ones(25),
        normalization_epsilon=1.0e-8,
        normalization_clip=5.0,
        config={"environment": {"task_id": "sim2real_insert"}},
        asset_id="circle_clearance_0p1mm_rect_fixture_rlscale1p5_v2",
        shape="circle",
        output_path=tmp_path / "actor_union.pt",
    )
    actor = torch.jit.load(str(actor_path))
    assert actor(torch.ones(1, 25)).shape == (1, 6)
    actor.reset()


def test_deployment_observation_matches_25d_contract() -> None:
    state = RobotState(
        tcp_pose=np.array([1, 2, 3, 1, 0, 0, 0], dtype=float),
        tcp_velocity=np.arange(6, dtype=float),
        tcp_local_wrench=np.zeros(6),
        received_monotonic_s=0.0,
    )
    observation = build_deployment_observation(
        state=state,
        hole_position_m=np.zeros(3),
        hole_quaternion_wxyz=np.array([1, 0, 0, 0], dtype=float),
        processed_wrench=np.arange(6, dtype=float),
        previous_filtered_action=np.arange(6, dtype=float) + 10,
        task="square",
    )
    assert observation.shape == (1, 25)
    assert observation[0, 13:19].tolist() == pytest.approx(range(6))


def test_deployment_preserves_processed_tcp_local_wrench() -> None:
    half = math.sqrt(0.5)
    state = RobotState(
        tcp_pose=np.array([0, 0, 0, half, 0, 0, half], dtype=float),
        tcp_velocity=np.zeros(6),
        tcp_local_wrench=np.zeros(6),
        received_monotonic_s=0.0,
    )
    observation = build_deployment_observation(
        state=state,
        hole_position_m=np.zeros(3),
        hole_quaternion_wxyz=np.array([1, 0, 0, 0], dtype=float),
        processed_wrench=np.array([1, 0, 0, 0, 1, 0], dtype=float),
        previous_filtered_action=np.zeros(6),
        task="square",
    )
    assert observation[0, 13:19].tolist() == pytest.approx(
        [1, 0, 0, 0, 1, 0], abs=1.0e-6
    )


def test_controller_rejects_command_target_action_reference(tmp_path: Path) -> None:
    actor_path, manifest_path = _export_dummy(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["action"]["reference"] = "persistent_command_target"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    clock = FakeClock()
    with pytest.raises(ValueError, match="measured TCP pose"):
        Sim2RealController(
            robot=MockRobot(clock),
            actor_path=actor_path,
            manifest_path=manifest_path,
            hole_position_m=np.zeros(3),
            hole_quaternion_wxyz=np.array([1, 0, 0, 0], dtype=float),
            task="circle",
            log_path=tmp_path / "rejected.jsonl",
            clock=clock,
            sleeper=clock.sleep,
        )


def test_safety_rejects_stale_state_and_hard_wrench() -> None:
    safety = Sim2RealSafety(np.zeros(3))
    state = RobotState(
        tcp_pose=np.array([0, 0, 0, 1, 0, 0, 0], dtype=float),
        tcp_velocity=np.zeros(6),
        tcp_local_wrench=np.zeros(6),
        received_monotonic_s=0.0,
    )
    decision = safety.evaluate(
        state=state,
        target_position=np.zeros(3),
        tared_wrench=np.array([60.0, 0, 0, 0, 0, 0]),
        now_s=0.1,
    )
    assert decision.stop
    assert set(decision.reasons) == {"stale_state", "hard_force_limit"}


def test_safety_rejects_current_pose_outside_workspace_without_target_jump() -> None:
    safety = Sim2RealSafety(np.zeros(3))
    state = RobotState(
        tcp_pose=np.array([0.5, 0, 0, 1, 0, 0, 0], dtype=float),
        tcp_velocity=np.zeros(6),
        tcp_local_wrench=np.zeros(6),
        received_monotonic_s=0.0,
    )
    decision = safety.evaluate(
        state=state,
        target_position=np.array([0.5005, 0.0, 0.0]),
        tared_wrench=np.zeros(6),
        now_s=0.0,
    )
    assert decision.stop
    assert "current_workspace_violation" in decision.reasons
    assert "workspace_clamp" in decision.reasons


def test_safety_rejects_non_finite_target() -> None:
    safety = Sim2RealSafety(np.zeros(3))
    state = RobotState(
        tcp_pose=np.array([0, 0, 0, 1, 0, 0, 0], dtype=float),
        tcp_velocity=np.zeros(6),
        tcp_local_wrench=np.zeros(6),
        received_monotonic_s=0.0,
    )
    decision = safety.evaluate(
        state=state,
        target_position=np.array([np.nan, 0.0, 0.0]),
        tared_wrench=np.zeros(6),
        now_s=0.0,
    )
    assert decision.stop
    assert decision.reasons == ("non_finite_target",)


def test_mock_controller_runs_at_50hz_and_holds_on_exit(tmp_path: Path) -> None:
    actor_path, manifest_path = _export_dummy(tmp_path)
    clock = FakeClock()
    robot = MockRobot(clock)
    controller = Sim2RealController(
        robot=robot,
        actor_path=actor_path,
        manifest_path=manifest_path,
        hole_position_m=np.zeros(3),
        hole_quaternion_wxyz=np.array([1, 0, 0, 0], dtype=float),
        task="circle",
        log_path=tmp_path / "rollout.jsonl",
        clock=clock,
        sleeper=clock.sleep,
    )
    assert controller.run(max_cycles=3) == "max_cycles"
    assert len(robot.commands) == 3
    assert robot.holds >= 1
    rows = [json.loads(line) for line in (tmp_path / "rollout.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert rows[0]["action"][5] == 0.0
    assert len(rows[0]["masked_action"]) == 6
    summary = json.loads(
        (tmp_path / "rollout.summary.json").read_text(encoding="utf-8")
    )
    assert summary["result"] == "max_cycles"
    assert summary["peak_force_n"] == 0.0


def test_controller_resets_lstm_and_action_state_between_episodes(
    tmp_path: Path,
) -> None:
    actor_path, manifest_path = _export_dummy(tmp_path)
    clock = FakeClock()
    controller = Sim2RealController(
        robot=MockRobot(clock),
        actor_path=actor_path,
        manifest_path=manifest_path,
        hole_position_m=np.zeros(3),
        hole_quaternion_wxyz=np.array([1, 0, 0, 0], dtype=float),
        task="circle",
        log_path=tmp_path / "reset.jsonl",
        clock=clock,
        sleeper=clock.sleep,
    )
    controller.run(max_cycles=1)
    controller.run(max_cycles=1)
    rows = [
        json.loads(line)
        for line in (tmp_path / "reset.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 2
    assert rows[0]["action"] == [0.0] * 6
    assert rows[1]["action"] == [0.0] * 6


def test_controller_references_actions_to_measured_tcp_without_windup(
    tmp_path: Path,
) -> None:
    actor_path, manifest_path = _export_dummy(tmp_path)
    clock = FakeClock()
    controller = Sim2RealController(
        robot=MockRobot(clock),
        actor_path=actor_path,
        manifest_path=manifest_path,
        hole_position_m=np.zeros(3),
        hole_quaternion_wxyz=np.array([1, 0, 0, 0], dtype=float),
        task="circle",
        log_path=tmp_path / "measured_target.jsonl",
        clock=clock,
        sleeper=clock.sleep,
    )
    state = controller.robot.get_state()
    action = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    first = controller._target_pose(state, action)
    second = controller._target_pose(state, action)
    assert first[0] == pytest.approx(0.0005)
    assert second[0] == pytest.approx(0.0005)


def test_controller_logs_dropped_frames_and_hard_stops(tmp_path: Path) -> None:
    actor_path, manifest_path = _export_dummy(tmp_path)
    delayed_clock = FakeClock()
    delayed = Sim2RealController(
        robot=DelayedMockRobot(delayed_clock),
        actor_path=actor_path,
        manifest_path=manifest_path,
        hole_position_m=np.zeros(3),
        hole_quaternion_wxyz=np.array([1, 0, 0, 0], dtype=float),
        task="circle",
        log_path=tmp_path / "dropped.jsonl",
        clock=delayed_clock,
        sleeper=delayed_clock.sleep,
    )
    assert delayed.run(max_cycles=1) == "max_cycles"
    dropped = json.loads((tmp_path / "dropped.jsonl").read_text().splitlines()[0])
    assert dropped["dropped_frames"] >= 2

    hard_clock = FakeClock()
    hard_robot = HardStopMockRobot(hard_clock)
    hard = Sim2RealController(
        robot=hard_robot,
        actor_path=actor_path,
        manifest_path=manifest_path,
        hole_position_m=np.zeros(3),
        hole_quaternion_wxyz=np.array([1, 0, 0, 0], dtype=float),
        task="circle",
        log_path=tmp_path / "hard.jsonl",
        clock=hard_clock,
        sleeper=hard_clock.sleep,
    )
    assert hard.run() == "hard_force_limit"
    assert hard_robot.holds == 1
    assert hard.last_summary is not None
    assert hard.last_summary["peak_force_n"] == pytest.approx(61.0)


def test_controller_holds_instead_of_sending_non_finite_actor_output(
    tmp_path: Path,
) -> None:
    actor_path, manifest_path = _export_dummy(tmp_path)
    clock = FakeClock()
    robot = MockRobot(clock)
    controller = Sim2RealController(
        robot=robot,
        actor_path=actor_path,
        manifest_path=manifest_path,
        hole_position_m=np.zeros(3),
        hole_quaternion_wxyz=np.array([1, 0, 0, 0], dtype=float),
        task="circle",
        log_path=tmp_path / "non_finite.jsonl",
        clock=clock,
        sleeper=clock.sleep,
    )
    controller.actor = torch.jit.script(NonFiniteActor())
    assert controller.run() == "invalid_actor_output"
    assert robot.commands == []
    assert robot.holds == 1


def test_controller_holds_and_writes_summary_on_runtime_error(tmp_path: Path) -> None:
    actor_path, manifest_path = _export_dummy(tmp_path)
    clock = FakeClock()
    robot = RuntimeErrorMockRobot(clock, fail_after=25)
    controller = Sim2RealController(
        robot=robot,
        actor_path=actor_path,
        manifest_path=manifest_path,
        hole_position_m=np.zeros(3),
        hole_quaternion_wxyz=np.array([1, 0, 0, 0], dtype=float),
        task="circle",
        log_path=tmp_path / "runtime_error.jsonl",
        clock=clock,
        sleeper=clock.sleep,
    )
    with pytest.raises(RuntimeError, match="synthetic robot state failure"):
        controller.run()
    assert robot.commands == []
    assert robot.holds == 1
    summary = json.loads(
        (tmp_path / "runtime_error.summary.json").read_text(encoding="utf-8")
    )
    assert summary["result"] == "runtime_error"
    assert "synthetic robot state failure" in summary["runtime_error"]


def test_live_preflight_never_sends_a_robot_command(tmp_path: Path) -> None:
    actor_path, manifest_path = _export_dummy(tmp_path)
    clock = FakeClock()
    robot = MockRobot(clock)
    controller = Sim2RealController(
        robot=robot,
        actor_path=actor_path,
        manifest_path=manifest_path,
        hole_position_m=np.zeros(3),
        hole_quaternion_wxyz=np.array([1, 0, 0, 0], dtype=float),
        task="circle",
        log_path=tmp_path / "preflight.jsonl",
        clock=clock,
        sleeper=clock.sleep,
    )
    report = controller.preflight()
    assert report["ready_for_motion"]
    assert robot.commands == []
    assert robot.holds == 0


def test_controller_timeout_holds_position(tmp_path: Path) -> None:
    actor_path, manifest_path = _export_dummy(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["deployment"]["timeout_s"] = 0.04
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    clock = FakeClock()
    robot = MockRobot(clock)
    controller = Sim2RealController(
        robot=robot,
        actor_path=actor_path,
        manifest_path=manifest_path,
        hole_position_m=np.zeros(3),
        hole_quaternion_wxyz=np.array([1, 0, 0, 0], dtype=float),
        task="circle",
        log_path=tmp_path / "timeout.jsonl",
        clock=clock,
        sleeper=clock.sleep,
    )
    assert controller.run() == "timeout"
    assert robot.holds == 1


def test_deployment_success_uses_hole_frame_and_full_orientation(tmp_path: Path) -> None:
    actor_path, manifest_path = _export_dummy(tmp_path)
    clock = FakeClock()
    controller = Sim2RealController(
        robot=MockRobot(clock),
        actor_path=actor_path,
        manifest_path=manifest_path,
        hole_position_m=np.array([0.1, -0.2, 0.3]),
        hole_quaternion_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        task="circle",
        log_path=tmp_path / "orientation.jsonl",
        clock=clock,
        sleeper=clock.sleep,
    )
    aligned = RobotState(
        tcp_pose=np.array([0.1, -0.2, 0.34, 0.0, 1.0, 0.0, 0.0]),
        tcp_velocity=np.zeros(6),
        tcp_local_wrench=np.zeros(6),
        received_monotonic_s=0.0,
    )
    tilted = RobotState(
        tcp_pose=np.array(
            [0.1, -0.2, 0.34, -0.0087265, 0.9999619, 0.0, 0.0]
        ),
        tcp_velocity=np.zeros(6),
        tcp_local_wrench=np.zeros(6),
        received_monotonic_s=0.0,
    )
    assert controller._estimated_success(aligned)
    assert not controller._estimated_success(tilted)


def test_square_deployment_uses_asset_yaw_tolerance(tmp_path: Path) -> None:
    actor_path, manifest_path = _export_dummy(tmp_path, shape="square")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert np.degrees(manifest["success"]["square_yaw_tolerance_rad"]) == pytest.approx(
        0.4315297023800174
    )
    clock = FakeClock()
    controller = Sim2RealController(
        robot=MockRobot(clock),
        actor_path=actor_path,
        manifest_path=manifest_path,
        hole_position_m=np.zeros(3),
        hole_quaternion_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        task="square",
        log_path=tmp_path / "square.jsonl",
        clock=clock,
        sleeper=clock.sleep,
    )

    def state_with_yaw(yaw_deg: float) -> RobotState:
        half = np.radians(yaw_deg) * 0.5
        return RobotState(
            tcp_pose=np.array(
                [0.0, 0.0, 0.039, 0.0, np.cos(half), np.sin(half), 0.0]
            ),
            tcp_velocity=np.zeros(6),
            tcp_local_wrench=np.zeros(6),
            received_monotonic_s=0.0,
        )

    assert controller._estimated_success(state_with_yaw(0.2))
    assert not controller._estimated_success(state_with_yaw(0.5))
