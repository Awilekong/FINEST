"""Move xArm through a staged no-contact route to the calibrated policy start."""

from __future__ import annotations

import argparse
import json
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

from script.sim2real.retreat_xarm_z import _is_moving
from sim2real.config import DeploymentConfig, load_deployment_config
from sim2real.transforms import down_quat_wxyz, quat_wxyz_to_euler_xyz
from sim2real.xarm import XArmClient, XArmError, _status


POLICY_START_HEIGHT_M = 0.081
TRAINING_START_XY_LIMIT_M = 0.020
MAX_FORCE_N = 5.0
MAX_TORQUE_NM = 0.2
POSITION_TOLERANCE_M = 0.0005
ORIENTATION_TOLERANCE_DEG = 0.25


def policy_start_pose(
    config: DeploymentConfig,
    *,
    start_offset_xy_m: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    offset = np.asarray(start_offset_xy_m, dtype=np.float64)
    if offset.shape != (2,) or not np.all(np.isfinite(offset)):
        raise ValueError("start_offset_xy_m must contain two finite values")
    if np.any(np.abs(offset) > TRAINING_START_XY_LIMIT_M + 1.0e-12):
        raise ValueError("start XY offset must stay within the trained +/-20 mm range")
    position = np.asarray(config.calibration.socket_position_base_m, dtype=np.float64)
    position = position.copy()
    position[:2] += offset
    position[2] += POLICY_START_HEIGHT_M
    return np.concatenate((position, down_quat_wxyz(0.0)))


def policy_start_preflight(
    client: XArmClient,
    *,
    safe_z_mm: float,
    start_offset_xy_m: tuple[float, float] = (0.0, 0.0),
) -> dict[str, Any]:
    errors = client.identity_errors()
    state = client.read_state(read_gripper=False)
    ft_status = client.read_ft_sensor_status()
    target = policy_start_pose(
        client.config,
        start_offset_xy_m=start_offset_xy_m,
    )
    if state.controller_state not in (2, 4, 5):
        errors.append(
            "policy-start positioning requires stationary state 2, 4, or 5, "
            f"got {state.controller_state}"
        )
    if state.error_code != 0 or state.warning_code != 0:
        errors.append(
            f"controller error/warning is {state.error_code}/{state.warning_code}"
        )
    if state.command_buffer_count != 0:
        errors.append("controller command buffer is not empty")
    if _is_moving(client.arm):
        errors.append("controller reports that the arm is moving")
    if not ft_status.started or ft_status.error_code != 0 or ft_status.app_mode != 0:
        errors.append(
            "policy-start positioning requires normal F/T sampling: "
            f"started={ft_status.started}, mode={ft_status.app_mode}, "
            f"error={ft_status.error_code}"
        )
    force_norm = float(np.linalg.norm(state.wrist_wrench[:3]))
    torque_norm = float(np.linalg.norm(state.wrist_wrench[3:]))
    if force_norm > MAX_FORCE_N or torque_norm > MAX_TORQUE_NM:
        errors.append(
            "policy-start positioning requires a no-contact start below 5 N/0.2 Nm: "
            f"force={force_norm:.3f} N, torque={torque_norm:.3f} Nm"
        )
    lower = np.asarray(client.config.safety.workspace_lower_m)
    upper = np.asarray(client.config.safety.workspace_upper_m)
    route_z_m = max(safe_z_mm * 1.0e-3, state.api_pose_base[2], target[2] + 0.03)
    if np.any(target[:3] < lower) or np.any(target[:3] > upper):
        errors.append("calibrated policy start is outside the deployment workspace")
    if not lower[2] <= route_z_m <= upper[2]:
        errors.append("requested safe route height is outside the workspace")
    return {
        "valid": not errors,
        "errors": errors,
        "start_api_pose_base": state.api_pose_base.tolist(),
        "start_wrist_wrench": state.wrist_wrench.tolist(),
        "target_api_pose_base": target.tolist(),
        "requested_start_offset_xy_mm": (np.asarray(start_offset_xy_m) * 1.0e3).tolist(),
        "route_z_m": route_z_m,
        "controller_state": state.controller_state,
        "controller_mode": state.controller_mode,
        "command_buffer_count": state.command_buffer_count,
        "ft_started": ft_status.started,
        "ft_mode": ft_status.app_mode,
        "ft_error": ft_status.error_code,
    }


def _orientation_error_deg(reference: np.ndarray, current: np.ndarray) -> float:
    return float(
        np.degrees(
            2.0
            * np.arccos(np.clip(abs(float(np.dot(reference, current))), 0.0, 1.0))
        )
    )


def _move_segment(
    client: XArmClient,
    *,
    label: str,
    target_pose: np.ndarray,
    speed_mm_s: float,
) -> dict[str, Any]:
    target6 = np.concatenate(
        (target_pose[:3] * 1.0e3, quat_wxyz_to_euler_xyz(target_pose[3:]))
    )
    current6 = np.asarray(client.arm.position, dtype=np.float64)
    linear_distance_mm = float(np.linalg.norm(target6[:3] - current6[:3]))
    timeout_s = max(20.0, linear_distance_mm / speed_mm_s + 5.0)
    _status(
        client.arm.set_position(
            *target6.tolist(),
            speed=speed_mm_s,
            mvacc=50.0,
            wait=True,
            timeout=timeout_s,
            is_radian=True,
        ),
        f"set_position({label})",
    )
    state = client.read_state(read_gripper=False)
    force_norm = float(np.linalg.norm(state.wrist_wrench[:3]))
    torque_norm = float(np.linalg.norm(state.wrist_wrench[3:]))
    position_error_m = state.api_pose_base[:3] - target_pose[:3]
    orientation_error_deg = _orientation_error_deg(
        target_pose[3:], state.api_pose_base[3:]
    )
    if state.error_code != 0 or state.warning_code != 0:
        raise XArmError(
            f"controller error/warning after {label}: "
            f"{state.error_code}/{state.warning_code}"
        )
    if state.command_buffer_count != 0:
        raise XArmError(f"command buffer is not empty after {label}")
    if force_norm > MAX_FORCE_N or torque_norm > MAX_TORQUE_NM:
        raise XArmError(
            f"no-contact force limit exceeded after {label}: "
            f"force={force_norm:.3f} N, torque={torque_norm:.3f} Nm"
        )
    if float(np.linalg.norm(position_error_m)) > POSITION_TOLERANCE_M:
        raise XArmError(f"{label} position error exceeded 0.5 mm")
    if orientation_error_deg > ORIENTATION_TOLERANCE_DEG:
        raise XArmError(f"{label} orientation error exceeded 0.25 degrees")
    return {
        "label": label,
        "api_pose_base": state.api_pose_base.tolist(),
        "wrist_wrench": state.wrist_wrench.tolist(),
        "position_error_mm": (position_error_m * 1.0e3).tolist(),
        "orientation_error_deg": orientation_error_deg,
        "force_norm_n": force_norm,
        "torque_norm_nm": torque_norm,
    }


def execute_policy_start_positioning(
    client: XArmClient,
    report: dict[str, Any],
    *,
    route_speed_mm_s: float = 10.0,
    descent_speed_mm_s: float = 5.0,
) -> dict[str, Any]:
    if not report["valid"]:
        raise XArmError(
            "policy-start preflight failed: " + "; ".join(report["errors"])
        )
    start = client.read_state(read_gripper=False)
    target = np.asarray(report["target_api_pose_base"], dtype=np.float64)
    route_z_m = float(report["route_z_m"])
    current_rpy_quaternion = start.api_pose_base[3:].copy()
    down_quaternion = target[3:].copy()
    route_current_orientation = np.concatenate(
        (np.asarray([*start.api_pose_base[:2], route_z_m]), current_rpy_quaternion)
    )
    route_down = np.concatenate(
        (np.asarray([*start.api_pose_base[:2], route_z_m]), down_quaternion)
    )
    route_xy = np.concatenate(
        (np.asarray([*target[:2], route_z_m]), down_quaternion)
    )
    segments: list[dict[str, Any]] = []
    mutation_started = False
    try:
        _status(client.arm.motion_enable(enable=True), "motion_enable")
        mutation_started = True
        _status(client.arm.set_mode(0), "set_mode(0)")
        _status(client.arm.set_state(0), "set_state(0)")
        time.sleep(0.10)
        segments.append(
            _move_segment(
                client,
                label="raise to safe Z",
                target_pose=route_current_orientation,
                speed_mm_s=route_speed_mm_s,
            )
        )
        segments.append(
            _move_segment(
                client,
                label="align trained downward orientation",
                target_pose=route_down,
                speed_mm_s=route_speed_mm_s,
            )
        )
        segments.append(
            _move_segment(
                client,
                label="translate above calibrated socket",
                target_pose=route_xy,
                speed_mm_s=route_speed_mm_s,
            )
        )
        segments.append(
            _move_segment(
                client,
                label="descend to policy start",
                target_pose=target,
                speed_mm_s=descent_speed_mm_s,
            )
        )
        report.update(
            {
                "executed": True,
                "segments": segments,
                "final_api_pose_base": segments[-1]["api_pose_base"],
                "final_wrist_wrench": segments[-1]["wrist_wrench"],
                "route_speed_mm_s": route_speed_mm_s,
                "descent_speed_mm_s": descent_speed_mm_s,
            }
        )
        return report
    finally:
        if mutation_started and bool(getattr(client.arm, "connected", False)):
            with suppress(Exception):
                _status(client.arm.set_state(4), "set_state(4)")
            if int(getattr(client.arm, "mode", 0)) != 0:
                with suppress(Exception):
                    _status(client.arm.set_mode(0), "set_mode(0)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--safe-z-mm", type=float, default=150.0)
    parser.add_argument("--start-offset-x-mm", type=float, default=0.0)
    parser.add_argument("--start-offset-y-mm", type=float, default=0.0)
    parser.add_argument("--route-speed-mm-s", type=float, default=10.0)
    parser.add_argument("--descent-speed-mm-s", type=float, default=5.0)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--config-sha256")
    parser.add_argument("--acknowledge-policy-start")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 130.0 <= args.safe_z_mm <= 250.0:
        raise ValueError("--safe-z-mm must be within [130, 250]")
    if not 1.0 <= args.route_speed_mm_s <= 20.0:
        raise ValueError("--route-speed-mm-s must be within [1, 20]")
    if not 1.0 <= args.descent_speed_mm_s <= 10.0:
        raise ValueError("--descent-speed-mm-s must be within [1, 10]")
    config = load_deployment_config(args.config)
    if args.execute:
        if args.config_sha256 != config.sha256:
            raise ValueError(f"execute requires --config-sha256 {config.sha256}")
        if args.acknowledge_policy_start != "INSERTJOCO_POLICY_START":
            raise ValueError(
                "execute requires --acknowledge-policy-start "
                "INSERTJOCO_POLICY_START"
            )
    client = XArmClient(config)
    try:
        report = policy_start_preflight(
            client,
            safe_z_mm=args.safe_z_mm,
            start_offset_xy_m=(
                args.start_offset_x_mm * 1.0e-3,
                args.start_offset_y_mm * 1.0e-3,
            ),
        )
        report.update(
            {
                "config_sha256": config.sha256,
                "requested_safe_z_mm": args.safe_z_mm,
                "executed": False,
            }
        )
        if args.execute:
            report = execute_policy_start_positioning(
                client,
                report,
                route_speed_mm_s=args.route_speed_mm_s,
                descent_speed_mm_s=args.descent_speed_mm_s,
            )
    finally:
        client.close()
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
