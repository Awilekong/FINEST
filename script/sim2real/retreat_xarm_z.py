"""Commission a short base-+Z xArm retreat before any contact-control test."""

from __future__ import annotations

import argparse
import json
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

from sim2real.config import load_deployment_config
from sim2real.transforms import quat_wxyz_to_euler_xyz
from sim2real.xarm import XArmClient, XArmError


def _status(result: Any, name: str) -> None:
    code = result[0] if isinstance(result, (tuple, list)) else result
    if int(code) != 0:
        raise XArmError(f"xArm {name} failed with code {code}")


def _is_moving(arm: Any) -> bool:
    result = arm.get_is_moving()
    if isinstance(result, (tuple, list)):
        if len(result) < 2 or int(result[0]) != 0:
            raise XArmError(f"xArm get_is_moving failed: {result!r}")
        return bool(result[1])
    return bool(result)


def retreat_preflight(client: XArmClient) -> dict[str, Any]:
    errors = client.identity_errors()
    state = client.read_state(read_gripper=False)
    ft_status = client.read_ft_sensor_status()
    if state.controller_state not in (2, 4, 5):
        errors.append(
            "retreat requires stationary controller state 2, 4, or 5, "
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
            "retreat requires normal F/T sampling: "
            f"started={ft_status.started}, mode={ft_status.app_mode}, "
            f"error={ft_status.error_code}"
        )
    force_norm = float(np.linalg.norm(state.wrist_wrench[:3]))
    torque_norm = float(np.linalg.norm(state.wrist_wrench[3:]))
    if force_norm > 5.0 or torque_norm > 0.2:
        errors.append(
            "retreat requires a no-contact start below 5 N/0.2 Nm: "
            f"force={force_norm:.3f} N, torque={torque_norm:.3f} Nm"
        )
    return {
        "valid": not errors,
        "errors": errors,
        "start_api_pose_base": state.api_pose_base.tolist(),
        "start_wrist_wrench": state.wrist_wrench.tolist(),
        "controller_state": state.controller_state,
        "controller_mode": state.controller_mode,
        "command_buffer_count": state.command_buffer_count,
        "ft_started": ft_status.started,
        "ft_error": ft_status.error_code,
    }


def execute_retreat(
    client: XArmClient,
    report: dict[str, Any],
    *,
    distance_mm: float,
    step_mm: float,
) -> dict[str, Any]:
    if not report["valid"]:
        raise XArmError("retreat preflight failed: " + "; ".join(report["errors"]))
    arm = client.arm
    start = client.read_state(read_gripper=False)
    start_position = start.api_pose_base[:3].copy()
    rpy = quat_wxyz_to_euler_xyz(start.api_pose_base[3:])
    increments = int(np.ceil(distance_mm / step_mm))
    commanded_positions: list[list[float]] = []
    mutation_started = False
    try:
        _status(arm.motion_enable(enable=True), "motion_enable")
        mutation_started = True
        _status(arm.set_mode(0), "set_mode(0)")
        _status(arm.set_state(0), "set_state(0)")
        time.sleep(0.10)
        if int(arm.mode) != 0 or int(arm.state) not in (0, 1, 2):
            raise XArmError(
                f"position-mode startup was not confirmed: mode={arm.mode}, state={arm.state}"
            )
        for index in range(1, increments + 1):
            offset_mm = min(index * step_mm, distance_mm)
            target_position = start_position.copy()
            target_position[2] += offset_mm * 1.0e-3
            target = np.concatenate((target_position * 1.0e3, rpy))
            _status(
                arm.set_position(
                    *target.tolist(),
                    speed=5.0,
                    mvacc=50.0,
                    wait=True,
                    timeout=5.0,
                    is_radian=True,
                ),
                "set_position(base +Z retreat)",
            )
            state = client.read_state(read_gripper=False)
            force_norm = float(np.linalg.norm(state.wrist_wrench[:3]))
            torque_norm = float(np.linalg.norm(state.wrist_wrench[3:]))
            if state.error_code != 0 or state.warning_code != 0:
                raise XArmError(
                    "controller error/warning during retreat: "
                    f"{state.error_code}/{state.warning_code}"
                )
            if state.command_buffer_count != 0:
                raise XArmError("command buffer is not empty after a retreat step")
            if force_norm > 5.0 or torque_norm > 0.2:
                raise XArmError(
                    "no-contact retreat force limit exceeded: "
                    f"force={force_norm:.3f} N, torque={torque_norm:.3f} Nm"
                )
            if np.linalg.norm(state.api_pose_base[:3] - target_position) > 0.0005:
                raise XArmError("retreat step did not reach its target within 0.5 mm")
            commanded_positions.append(state.api_pose_base[:3].tolist())
        final = client.read_state(read_gripper=False)
        report.update(
            {
                "executed": True,
                "commanded_positions_m": commanded_positions,
                "final_api_pose_base": final.api_pose_base.tolist(),
                "actual_retreat_mm": float(
                    (final.api_pose_base[2] - start_position[2]) * 1.0e3
                ),
                "final_wrist_wrench": final.wrist_wrench.tolist(),
            }
        )
        return report
    finally:
        if mutation_started and bool(getattr(arm, "connected", False)):
            with suppress(Exception):
                _status(arm.set_state(4), "set_state(4)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--distance-mm", type=float, default=5.0)
    parser.add_argument("--step-mm", type=float, default=0.5)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--config-sha256")
    parser.add_argument("--acknowledge-upward-retreat")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.1 <= args.distance_mm <= 5.0:
        raise ValueError("--distance-mm must be within [0.1, 5.0]")
    if not 0.1 <= args.step_mm <= 0.5 or args.step_mm > args.distance_mm:
        raise ValueError("--step-mm must be within [0.1, 0.5] and not exceed distance")
    config = load_deployment_config(args.config)
    if args.execute:
        if args.config_sha256 != config.sha256:
            raise ValueError(f"execute requires --config-sha256 {config.sha256}")
        if args.acknowledge_upward_retreat != "INSERTJOCO_UP_5MM":
            raise ValueError(
                "execute requires --acknowledge-upward-retreat INSERTJOCO_UP_5MM"
            )
    client = XArmClient(config)
    try:
        report = retreat_preflight(client)
        report.update(
            {
                "config_sha256": config.sha256,
                "requested_distance_mm": args.distance_mm,
                "requested_step_mm": args.step_mm,
                "executed": False,
            }
        )
        if args.execute:
            report = execute_retreat(
                client,
                report,
                distance_mm=args.distance_mm,
                step_mm=args.step_mm,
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
