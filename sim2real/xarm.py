"""Minimal fail-closed UFACTORY xArm adapter for the InsertJoco runner."""

from __future__ import annotations

import time
from contextlib import suppress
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


@dataclass(frozen=True)
class FTSensorStatus:
    app_mode: int
    started: bool
    sensor_type: int
    sensor_id: int
    frequency_hz: int
    error_code: int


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
        self.admittance_prepared = False
        self.admittance_confirmed_state: int | None = None
        self.admittance_confirmed_ft_status: FTSensorStatus | None = None

    def close(self) -> None:
        if self.motion_prepared or self.admittance_prepared:
            with suppress(Exception):
                self.stop()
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
        controller_state = int(_payload(self.arm.get_state(), "get_state"))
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
            controller_state=controller_state,
            controller_mode=int(getattr(self.arm, "mode", -1)),
            error_code=int(getattr(self.arm, "error_code", -1)),
            warning_code=int(getattr(self.arm, "warn_code", -1)),
            command_buffer_count=int(getattr(self.arm, "cmd_num", -1)),
        )

    def read_ft_sensor_status(self) -> FTSensorStatus:
        config = _payload(self.arm.get_ft_sensor_config(), "get_ft_sensor_config")
        if not isinstance(config, (tuple, list)) or len(config) < 5:
            raise XArmError(f"xArm F/T config is invalid: {config!r}")
        app_mode = int(_payload(self.arm.get_ft_sensor_mode(), "get_ft_sensor_mode"))
        config_mode = int(config[0])
        if app_mode != config_mode:
            raise XArmError(
                "xArm F/T application mode is inconsistent: "
                f"mode={app_mode}, config_mode={config_mode}"
            )
        return FTSensorStatus(
            app_mode=app_mode,
            started=bool(config[1]),
            sensor_type=int(config[2]),
            sensor_id=int(config[3]),
            frequency_hz=int(config[4]),
            error_code=int(
                _payload(self.arm.get_ft_sensor_error(), "get_ft_sensor_error")
            ),
        )

    def enable_ft_sampling(self) -> FTSensorStatus:
        errors = self.identity_errors()
        state = self.read_state(read_gripper=False)
        if state.controller_state not in (2, 4, 5):
            errors.append(
                "F/T sampling recovery requires stationary controller state 2, 4, or 5"
            )
        if state.error_code != 0 or state.warning_code != 0:
            errors.append(
                f"controller error/warning is {state.error_code}/{state.warning_code}"
            )
        if state.command_buffer_count != 0:
            errors.append("controller command buffer is not empty")
        before = self.read_ft_sensor_status()
        if before.error_code != 0:
            errors.append(f"F/T sensor error is {before.error_code}")
        if before.app_mode != 0:
            errors.append(
                f"F/T sampling recovery requires normal application mode 0, got {before.app_mode}"
            )
        if errors:
            raise XArmError("F/T sampling preflight failed: " + "; ".join(errors))
        if before.started:
            return before
        _status(self.arm.set_ft_sensor_enable(1), "set_ft_sensor_enable(1)")
        time.sleep(0.20)
        after = self.read_ft_sensor_status()
        if not after.started or after.error_code != 0 or after.app_mode != 0:
            with suppress(Exception):
                _status(self.arm.set_ft_sensor_enable(0), "set_ft_sensor_enable(0)")
            raise XArmError(
                "F/T sampling startup was not confirmed: "
                f"started={after.started}, app_mode={after.app_mode}, "
                f"error={after.error_code}"
            )
        return after

    def prepare_motion(self) -> None:
        readiness = self.config.motion_readiness_errors()
        readiness.extend(self.identity_errors())
        state = self.read_state(read_gripper=False)
        try:
            ft_status = self.read_ft_sensor_status()
        except Exception as exc:
            readiness.append(str(exc))
        else:
            if not ft_status.started:
                readiness.append("F/T sensor sampling is not started")
            if ft_status.error_code != 0:
                readiness.append(f"F/T sensor error is {ft_status.error_code}")
        if state.error_code != 0 or state.warning_code != 0:
            readiness.append(
                f"controller error/warning is {state.error_code}/{state.warning_code}"
            )
        if state.command_buffer_count != 0:
            readiness.append("controller command buffer is not empty")
        if readiness:
            raise XArmError("motion preflight failed: " + "; ".join(readiness))
        self.motion_prepared = False
        self.admittance_prepared = False
        try:
            if self.config.native_admittance.enabled:
                self._prepare_native_admittance()
            else:
                self._prepare_servo_cartesian()
        except Exception:
            self._cleanup_failed_prepare()
            raise

    def _prepare_servo_cartesian(self) -> None:
        _status(self.arm.motion_enable(enable=True), "motion_enable")
        _status(self.arm.set_mode(1), "set_mode(1)")
        _status(self.arm.set_state(0), "set_state(0)")
        time.sleep(0.10)
        if int(self.arm.mode) != 1 or int(self.arm.state) not in (0, 1, 2):
            raise XArmError(
                "Cartesian servo startup was not confirmed: "
                f"mode={self.arm.mode}, state={self.arm.state}"
            )
        self.motion_prepared = True

    def _prepare_native_admittance(self) -> None:
        config = self.config.native_admittance
        initial_state = int(_payload(self.arm.get_state(), "get_state"))
        if initial_state in (4, 5):
            _status(self.arm.clean_error(), "clean_error before admittance")
        _status(self.arm.motion_enable(enable=True), "motion_enable")
        _status(self.arm.set_mode(0), "set_mode(0)")
        _status(self.arm.set_state(0), "set_state(0) before admittance")
        time.sleep(0.10)
        _status(
            self.arm.set_ft_sensor_admittance_parameters(
                list(config.mass),
                list(config.stiffness),
                list(config.damping),
            ),
            "set_ft_sensor_admittance_parameters(M, K, B)",
        )
        _status(
            self.arm.set_ft_sensor_admittance_parameters(
                config.reference_frame_code,
                [int(value) for value in config.compliant_axes],
            ),
            "set_ft_sensor_admittance_parameters(frame, axes)",
        )
        _status(self.arm.set_ft_sensor_enable(1), "set_ft_sensor_enable(1)")
        time.sleep(0.20)
        _status(self.arm.set_ft_sensor_mode(1), "set_ft_sensor_mode(1)")
        _status(self.arm.set_state(0), "set_state(0) after admittance")
        # Firmware v2.7.1 completes the F/T application transition
        # asynchronously.  Polling/re-arming during this interval repeatedly
        # interrupted the transition; the official example remains silent.
        time.sleep(2.0)
        controller_state = int(_payload(self.arm.get_state(), "get_state"))
        ft_mode = int(_payload(self.arm.get_ft_sensor_mode(), "get_ft_sensor_mode"))
        try:
            ft_status = self.read_ft_sensor_status()
        except Exception as exc:
            raise XArmError(
                f"native admittance startup was not confirmed: {exc}"
            ) from exc
        if (
            int(self.arm.mode) != 0
            or controller_state not in (0, 1, 2)
            or ft_mode != 1
            or not ft_status.started
            or ft_status.error_code != 0
        ):
            raise XArmError(
                "native admittance startup was not confirmed: "
                f"mode={self.arm.mode}, state={controller_state}, ft_mode={ft_mode}, "
                f"ft_started={ft_status.started}, ft_error={ft_status.error_code}"
            )
        # The F/T application settles into sleeping state 2. Normal position
        # commands are rejected with controller code 9 until state 0 is
        # requested again. This re-arm must happen only after the two-second
        # silent transition; issuing it inside that window interrupts entry.
        _status(
            self.arm.set_state(0),
            "set_state(0) after stable admittance transition",
        )
        time.sleep(0.10)
        controller_state = int(_payload(self.arm.get_state(), "get_state"))
        ft_mode = int(_payload(self.arm.get_ft_sensor_mode(), "get_ft_sensor_mode"))
        if controller_state not in (0, 1, 2) or ft_mode != 1:
            raise XArmError(
                "native admittance post-transition re-arm was not confirmed: "
                f"state={controller_state}, ft_mode={ft_mode}"
            )
        if config.controller_mode == 7:
            self._prepare_native_admittance_mode7()
            controller_state = int(self.arm.state)
        self.admittance_prepared = True
        self.motion_prepared = True
        self.admittance_confirmed_state = controller_state
        self.admittance_confirmed_ft_status = ft_status

    def _prepare_native_admittance_mode7(self) -> None:
        hold_pose6 = finite_vector(self.arm.position, 6, "cached xArm pose")
        _status(self.arm.set_mode(7), "set_mode(7) for native admittance")
        _status(self.arm.set_state(0), "set_state(0) after set_mode(7)")
        # state 5 is MODE_CHANGE. Let this one mode change finish, then re-arm
        # exactly once. Reissuing set_mode(7) would create another state 5.
        time.sleep(1.0)
        controller_state = int(_payload(self.arm.get_state(), "get_state"))
        ft_mode = int(_payload(self.arm.get_ft_sensor_mode(), "get_ft_sensor_mode"))
        if (
            int(self.arm.mode) != 7
            or controller_state not in (0, 1, 2, 5)
            or ft_mode != 1
            or int(self.arm.cmd_num) != 0
            or int(self.arm.error_code) != 0
            or int(self.arm.warn_code) != 0
        ):
            raise XArmError(
                "mode-7 native admittance MODE_CHANGE was not confirmed: "
                f"mode={self.arm.mode}, state={controller_state}, ft_mode={ft_mode}, "
                f"cmd={self.arm.cmd_num}, error={self.arm.error_code}, "
                f"warning={self.arm.warn_code}"
            )
        _status(
            self.arm.set_state(0),
            "set_state(0) after stable mode-7 MODE_CHANGE",
        )
        # Firmware v2.7.1 requires the first online target immediately after
        # set_state(0); another state query made it return code 9.
        _status(
            self.arm.set_position(
                *hold_pose6.tolist(),
                speed=self.config.safety.command_speed_mm_s,
                mvacc=self.config.safety.command_acc_mm_s2,
                wait=False,
                is_radian=True,
            ),
            "set_position(mode-7 native-admittance zero target)",
        )

    def _wait_report_ready(
        self,
        *,
        expected_mode: int,
        phase: str,
        timeout_s: float = 1.50,
    ) -> int:
        deadline = time.monotonic() + timeout_s
        queried_state = int(self.arm.state)
        report_state = int(self.arm.state)
        while time.monotonic() < deadline:
            queried_state = int(_payload(self.arm.get_state(), "get_state"))
            report_state = int(self.arm.state)
            if (
                queried_state in (0, 1, 2)
                and report_state in (0, 1, 2)
                and int(self.arm.mode) == expected_mode
            ):
                return report_state
            if int(self.arm.error_code) != 0 or int(self.arm.warn_code) != 0:
                break
            time.sleep(0.05)
        raise XArmError(
            f"{phase} did not become ready: mode={self.arm.mode}, "
            f"report_state={report_state}, queried_state={queried_state}, "
            f"error={self.arm.error_code}, warning={self.arm.warn_code}"
        )

    def _cleanup_failed_prepare(self) -> None:
        self.motion_prepared = False
        self.admittance_prepared = False
        self.admittance_confirmed_state = None
        self.admittance_confirmed_ft_status = None
        if not bool(getattr(self.arm, "connected", False)):
            return
        if self.config.native_admittance.enabled:
            with suppress(Exception):
                _status(self.arm.set_ft_sensor_mode(0), "set_ft_sensor_mode(0)")
            if self.config.native_admittance.disable_sensor_on_stop:
                with suppress(Exception):
                    _status(
                        self.arm.set_ft_sensor_enable(0),
                        "set_ft_sensor_enable(0)",
                    )
        with suppress(Exception):
            _status(self.arm.set_state(4), "set_state(4)")
        if int(getattr(self.arm, "mode", 0)) != 0:
            with suppress(Exception):
                _status(self.arm.set_mode(0), "set_mode(0)")

    def command_fingertip_pose(
        self,
        target_fingertip_pose,
        *,
        current_api_pose,
        command_buffer_count: int = 0,
    ) -> bool:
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
        current_rpy = quat_wxyz_to_euler_xyz(current[3:])
        yaw_error = float(
            np.arctan2(
                np.sin(rpy[2] - current_rpy[2]),
                np.cos(rpy[2] - current_rpy[2]),
            )
        )
        if abs(yaw_error) > self.config.safety.max_yaw_step_rad + 1.0e-6:
            raise XArmError("target yaw exceeds the per-command hardware limit")
        sdk_target = np.concatenate((target_api[:3] * 1.0e3, rpy))
        if self.config.native_admittance.enabled:
            expected_mode = self.config.native_admittance.controller_mode
            if not self.admittance_prepared or int(self.arm.mode) != expected_mode:
                raise XArmError("native admittance mode is not prepared")
            if command_buffer_count < 0:
                raise XArmError("controller command-buffer count is unavailable")
            maximum = self.config.native_admittance.max_command_buffer_count
            if command_buffer_count > maximum:
                raise XArmError(
                    "controller command buffer exceeded the native-admittance limit"
                )
            if command_buffer_count == maximum:
                return False
            _status(
                self.arm.set_position(
                    *sdk_target.tolist(),
                    speed=self.config.safety.command_speed_mm_s,
                    mvacc=self.config.safety.command_acc_mm_s2,
                    wait=False,
                    is_radian=True,
                ),
                "set_position(native admittance)",
            )
            return True
        if int(self.arm.mode) != 1:
            raise XArmError("Cartesian servo mode is not prepared")
        _status(
            self.arm.set_servo_cartesian(
                sdk_target.tolist(),
                speed=self.config.safety.command_speed_mm_s,
                mvacc=self.config.safety.command_acc_mm_s2,
                is_radian=True,
            ),
            "set_servo_cartesian",
        )
        return True

    def stop(self) -> None:
        self.motion_prepared = False
        self.admittance_prepared = False
        self.admittance_confirmed_state = None
        self.admittance_confirmed_ft_status = None
        if not bool(getattr(self.arm, "connected", False)):
            return
        failures: list[str] = []
        if self.config.native_admittance.enabled:
            try:
                _status(self.arm.set_ft_sensor_mode(0), "set_ft_sensor_mode(0)")
            except Exception as exc:
                failures.append(str(exc))
            if self.config.native_admittance.disable_sensor_on_stop:
                try:
                    _status(
                        self.arm.set_ft_sensor_enable(0),
                        "set_ft_sensor_enable(0)",
                    )
                except Exception as exc:
                    failures.append(str(exc))
        try:
            _status(self.arm.set_state(4), "set_state(4)")
        except Exception as exc:
            failures.append(str(exc))
        if int(getattr(self.arm, "mode", 0)) != 0:
            try:
                _status(self.arm.set_mode(0), "set_mode(0)")
            except Exception as exc:
                failures.append(str(exc))
        if failures:
            raise XArmError("xArm stop cleanup failed: " + "; ".join(failures))


__all__ = ["FTSensorStatus", "XArmClient", "XArmError", "XArmState"]
