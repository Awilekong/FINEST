"""Minimal fail-closed UFACTORY xArm adapter for the InsertJoco runner."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .config import DeploymentConfig
from .transforms import (
    compose_pose_wxyz,
    euler_xyz_to_quat_wxyz,
    finite_vector,
    invert_pose_wxyz,
    quat_wxyz_to_euler_xyz,
)


class XArmError(RuntimeError):
    pass


def _payload(result: Any, name: str) -> Any:
    if not isinstance(result, (tuple, list)) or len(result) < 2:
        raise XArmError(f"xArm {name} returned an invalid payload: {result!r}")
    if int(result[0]) != 0:
        raise XArmError(f"xArm {name} failed with code {result[0]}")
    return result[1]


def _status(result: Any, name: str) -> None:
    code = result[0] if isinstance(result, (tuple, list)) else result
    if int(code) != 0:
        raise XArmError(f"xArm {name} failed with code {code}")


@dataclass(frozen=True)
class XArmState:
    timestamp_s: float
    api_pose_base: np.ndarray
    joint_position_rad: np.ndarray
    wrist_wrench: np.ndarray
    gripper_position_mm: float | None
    controller_state: int
    controller_mode: int
    error_code: int
    warning_code: int
    command_buffer_count: int


class XArmClient:
    """Own one SDK connection; mutation is unavailable until explicitly prepared."""

    def __init__(
        self,
        config: DeploymentConfig,
        *,
        api_factory: Callable[..., Any] | None = None,
    ) -> None:
        if api_factory is None:
            try:
                from xarm.wrapper import XArmAPI
            except ImportError as exc:
                raise RuntimeError(
                    "xarm-python-sdk is required on the lab computer"
                ) from exc
            api_factory = XArmAPI
        self.config = config
        self.arm = api_factory(
            config.robot.ip,
            is_radian=True,
            enable_report=True,
            report_type=config.robot.report_type,
        )
        self.motion_prepared = False

    def close(self) -> None:
        self.motion_prepared = False
        self.arm.disconnect()

    def identity_errors(self) -> list[str]:
        errors: list[str] = []
        if not bool(getattr(self.arm, "connected", False)):
            errors.append("xArm SDK is disconnected")
        if int(getattr(self.arm, "axis", -1)) != self.config.robot.expected_axis_count:
            errors.append("connected robot axis count does not match deployment config")
        try:
            serial = str(_payload(self.arm.get_robot_sn(), "get_robot_sn"))
        except Exception as exc:
            errors.append(str(exc))
        else:
            if serial != self.config.robot.expected_serial:
                errors.append(f"robot serial mismatch: {serial}")
        version = str(getattr(self.arm, "version", ""))
        if self.config.robot.expected_firmware not in version:
            errors.append(f"robot firmware mismatch: {version}")
        return errors

    def read_state(self, *, read_gripper: bool = True) -> XArmState:
        if not bool(getattr(self.arm, "connected", False)):
            raise XArmError("xArm SDK is disconnected")
        pose6 = finite_vector(
            _payload(self.arm.get_position(is_radian=True), "get_position"),
            6,
            "xArm pose",
        )
        joints = finite_vector(
            _payload(self.arm.get_servo_angle(is_radian=True), "get_servo_angle"),
            7,
            "xArm joints",
        )
        wrench = finite_vector(
            _payload(self.arm.get_ft_sensor_data(is_raw=False), "get_ft_sensor_data"),
            6,
            "xArm compensated wrench",
        )
        gripper = None
        if read_gripper:
            gripper = float(
                _payload(self.arm.get_gripper_g2_position(), "get_gripper_g2_position")
            )
        pose = np.concatenate(
            (
                pose6[:3] * 1.0e-3,
                euler_xyz_to_quat_wxyz(*pose6[3:].tolist()),
            )
        )
        return XArmState(
            timestamp_s=time.monotonic(),
            api_pose_base=pose,
            joint_position_rad=joints,
            wrist_wrench=wrench,
            gripper_position_mm=gripper,
            controller_state=int(getattr(self.arm, "state", -1)),
            controller_mode=int(getattr(self.arm, "mode", -1)),
            error_code=int(getattr(self.arm, "error_code", -1)),
            warning_code=int(getattr(self.arm, "warn_code", -1)),
            command_buffer_count=int(getattr(self.arm, "cmd_num", -1)),
        )

    def prepare_motion(self) -> None:
        readiness = self.config.motion_readiness_errors()
        readiness.extend(self.identity_errors())
        state = self.read_state(read_gripper=False)
        if state.error_code != 0 or state.warning_code != 0:
            readiness.append(
                f"controller error/warning is {state.error_code}/{state.warning_code}"
            )
        if state.command_buffer_count != 0:
            readiness.append("controller command buffer is not empty")
        if readiness:
            raise XArmError("motion preflight failed: " + "; ".join(readiness))
        _status(self.arm.motion_enable(enable=True), "motion_enable")
        _status(self.arm.set_mode(1), "set_mode(1)")
        _status(self.arm.set_state(0), "set_state(0)")
        time.sleep(0.10)
        if int(self.arm.mode) != 1 or int(self.arm.state) not in (0, 1, 2):
            self.stop()
            raise XArmError(
                "Cartesian servo startup was not confirmed: "
                f"mode={self.arm.mode}, state={self.arm.state}"
            )
        self.motion_prepared = True

    def command_fingertip_pose(
        self, target_fingertip_pose, *, current_api_pose
    ) -> None:
        if not self.motion_prepared:
            raise XArmError("motion is not prepared")
        target_fingertip = finite_vector(
            target_fingertip_pose, 7, "target_fingertip_pose"
        )
        target_api = compose_pose_wxyz(
            target_fingertip,
            invert_pose_wxyz(self.config.calibration.policy_from_api_pose),
        )
        lower = np.asarray(self.config.safety.workspace_lower_m)
        upper = np.asarray(self.config.safety.workspace_upper_m)
        if np.any(target_api[:3] < lower) or np.any(target_api[:3] > upper):
            raise XArmError(
                "target API/TCP position is outside the deployment workspace"
            )
        current = finite_vector(current_api_pose, 7, "current_api_pose")
        step = np.abs(target_api[:3] - current[:3])
        if np.any(
            step > np.asarray(self.config.safety.max_translation_step_m) + 1.0e-6
        ):
            raise XArmError("target translation exceeds the per-command hardware limit")
        rpy = quat_wxyz_to_euler_xyz(target_api[3:])
        sdk_target = np.concatenate((target_api[:3] * 1.0e3, rpy))
        _status(
            self.arm.set_servo_cartesian(
                sdk_target.tolist(),
                speed=self.config.safety.command_speed_mm_s,
                mvacc=self.config.safety.command_acc_mm_s2,
                is_radian=True,
            ),
            "set_servo_cartesian",
        )

    def stop(self) -> None:
        self.motion_prepared = False
        if bool(getattr(self.arm, "connected", False)):
            _status(self.arm.set_state(4), "set_state(4)")


__all__ = ["XArmClient", "XArmError", "XArmState"]
