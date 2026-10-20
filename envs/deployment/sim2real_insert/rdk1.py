"""Narrow adapter for Flexiv RDK 1.7--1.9."""

from __future__ import annotations

import importlib
import importlib.metadata
import time
from typing import Any

import numpy as np

from .runtime import RobotState


def _version_tuple(value: str) -> tuple[int, int]:
    parts = value.strip().lower().removeprefix("v").split(".")
    if len(parts) < 2:
        raise RuntimeError(f"Cannot parse Flexiv RDK version: {value!r}")
    return int(parts[0]), int(parts[1])


class FlexivRdk1Robot:
    """Rejects RDK 2.x instead of silently consuming renamed state fields."""

    _ROBOT_SOFTWARE_BY_RDK = {
        (1, 7): (3, 9),
        (1, 8): (3, 10),
        (1, 9): (3, 11),
    }

    def __init__(self, serial_number: str) -> None:
        self.rdk = importlib.import_module("flexivrdk")
        try:
            version = importlib.metadata.version("flexivrdk")
        except importlib.metadata.PackageNotFoundError:
            version = str(getattr(self.rdk, "__version__", ""))
        major_minor = _version_tuple(version)
        if major_minor < (1, 7) or major_minor > (1, 9):
            raise RuntimeError(
                f"Sim2Real deployment requires flexivrdk 1.7--1.9, got {version}"
            )
        self.version = version
        self.robot = self.rdk.Robot(serial_number)
        self._validate_robot_info(major_minor)
        self._validate_state_fields()

    def _validate_robot_info(self, rdk_version: tuple[int, int]) -> None:
        info: Any = self.robot.info()
        software_version = str(getattr(info, "software_ver", ""))
        software_major_minor = _version_tuple(software_version)
        expected = self._ROBOT_SOFTWARE_BY_RDK[rdk_version]
        if software_major_minor != expected:
            raise RuntimeError(
                "Flexiv RDK/robot software mismatch: "
                f"RDK {self.version} requires robot software "
                f"{expected[0]}.{expected[1]}.x, got {software_version}"
            )
        model_name = str(getattr(info, "model_name", ""))
        normalized_model = "".join(character for character in model_name.lower() if character.isalnum())
        if normalized_model != "rizon4s":
            raise RuntimeError(
                f"Sim2Real deployment requires a Rizon 4s, got {model_name!r}"
            )
        self.robot_software_version = software_version
        self.robot_model = model_name

    def _validate_state_fields(self) -> None:
        state = self.robot.states()
        required = ("q", "tcp_pose", "tcp_vel", "ext_wrench_in_tcp")
        missing = [name for name in required if not hasattr(state, name)]
        if missing:
            raise RuntimeError(
                "Connected RDK state contract is incompatible; missing "
                f"{missing}. RDK 2.x renamed tcp_vel/ext_wrench_in_tcp."
            )

    def enable_and_switch_mode(
        self,
        *,
        hard_force_n: float,
        hard_torque_nm: float,
        max_linear_velocity_m_s: float,
        max_angular_velocity_rad_s: float,
    ) -> None:
        if self.robot.fault() and not self.robot.ClearFault():
            raise RuntimeError("Flexiv robot fault could not be cleared")
        self.robot.Enable()
        deadline = time.monotonic() + 30.0
        while not self.robot.operational():
            if time.monotonic() >= deadline:
                raise TimeoutError("Flexiv robot did not become operational")
            time.sleep(0.1)
        self.robot.SwitchMode(self.rdk.Mode.NRT_PRIMITIVE_EXECUTION)
        self.robot.ExecutePrimitive("ZeroFTSensor", dict())
        deadline = time.monotonic() + 10.0
        while not bool(self.robot.primitive_states()["terminated"]):
            if time.monotonic() >= deadline:
                raise TimeoutError("Flexiv force/torque sensor zeroing timed out")
            time.sleep(0.01)
        self.robot.SwitchMode(self.rdk.Mode.NRT_CARTESIAN_MOTION_FORCE)
        state = self.robot.states()
        self.robot.SetNullSpacePosture(np.asarray(state.q, dtype=np.float64).tolist())
        self.robot.SetForceControlAxis([False] * 6)
        self.robot.SetMaxContactWrench(
            [float(hard_force_n)] * 3 + [float(hard_torque_nm)] * 3
        )
        self.max_linear_velocity_m_s = float(max_linear_velocity_m_s)
        self.max_angular_velocity_rad_s = float(max_angular_velocity_rad_s)

    def get_state(self) -> RobotState:
        requested_at = time.monotonic()
        if self.robot.fault():
            raise RuntimeError("Flexiv robot fault occurred during policy execution")
        state = self.robot.states()
        self._validate_state_fields()
        result = RobotState(
            tcp_pose=np.asarray(state.tcp_pose, dtype=np.float64).copy(),
            tcp_velocity=np.asarray(state.tcp_vel, dtype=np.float64).copy(),
            tcp_local_wrench=np.asarray(
                state.ext_wrench_in_tcp, dtype=np.float64
            ).copy(),
            received_monotonic_s=requested_at,
        )
        if (
            result.tcp_pose.shape != (7,)
            or result.tcp_velocity.shape != (6,)
            or result.tcp_local_wrench.shape != (6,)
        ):
            raise RuntimeError("Flexiv RDK returned an unexpected robot state shape")
        return result

    def send_target_pose(self, pose_wxyz: np.ndarray) -> None:
        self.robot.SendCartesianMotionForce(
            np.asarray(pose_wxyz, dtype=np.float64).tolist(),
            [0.0] * 6,
            [0.0] * 6,
            self.max_linear_velocity_m_s,
            self.max_angular_velocity_rad_s,
        )

    def hold_current_pose(self) -> None:
        self.send_target_pose(self.get_state().tcp_pose)

    def stop(self) -> None:
        self.robot.Stop()


__all__ = ["FlexivRdk1Robot"]
