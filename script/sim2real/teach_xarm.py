"""Hold the laboratory xArm 7 in joint-teaching mode for manual alignment."""

from __future__ import annotations

import argparse
import json
import signal
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

from sim2real.config import load_deployment_config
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


def _controller_state(arm: Any, *, settle_timeout_s: float = 3.0) -> int:
    deadline = time.monotonic() + settle_timeout_s
    while True:
        result = arm.get_state()
        if not isinstance(result, (tuple, list)) or len(result) < 2:
            raise XArmError(f"xArm get_state returned an invalid payload: {result!r}")
        if int(result[0]) != 0:
            raise XArmError(f"xArm get_state failed with code {result[0]}")
        controller_state = int(result[1])
        if controller_state in (2, 4, 5) or time.monotonic() >= deadline:
            return controller_state
        time.sleep(0.2)


def teach_preflight(client: XArmClient) -> dict[str, Any]:
    errors = client.identity_errors()
    state = client.read_state()
    controller_state = _controller_state(client.arm)
    if controller_state not in (2, 4, 5):
        errors.append(
            "controller must be sleeping or in a verified stopped state, "
            f"got {controller_state}"
        )
    if state.error_code != 0 or state.warning_code != 0:
        errors.append(
            f"controller error/warning is {state.error_code}/{state.warning_code}"
        )
    if state.command_buffer_count != 0:
        errors.append("controller command buffer is not empty")
    if _is_moving(client.arm):
        errors.append("controller reports that the arm is moving")
    return {
        "robot_serial": client.config.robot.expected_serial,
        "controller_state": controller_state,
        "controller_mode": state.controller_mode,
        "error_code": state.error_code,
        "warning_code": state.warning_code,
        "command_buffer_count": state.command_buffer_count,
        "start_api_pose_base": state.api_pose_base.tolist(),
        "start_joints_deg": np.rad2deg(state.joint_position_rad).tolist(),
        "errors": errors,
        "valid": not errors,
    }


def enter_teach_mode(client: XArmClient, report: dict[str, Any]) -> None:
    if not report["valid"]:
        raise XArmError("teach preflight failed: " + "; ".join(report["errors"]))
    arm = client.arm
    _status(arm.motion_enable(enable=True), "motion_enable")
    _status(arm.set_mode(2, detection_param=0), "set_mode(2)")
    _status(arm.set_state(0), "set_state(0)")
    time.sleep(1.0)
    if int(arm.mode) != 2 or int(arm.state) not in (0, 2):
        raise XArmError(
            f"joint teaching mode was not confirmed: mode={arm.mode}, state={arm.state}"
        )


def exit_teach_mode(client: XArmClient) -> None:
    arm = client.arm
    if bool(getattr(arm, "connected", False)):
        _status(arm.set_state(4), "set_state(4)")
        _status(arm.set_mode(0), "set_mode(0)")


def _event(client: XArmClient, event: str) -> dict[str, Any]:
    state = client.read_state()
    return {
        "event": event,
        "monotonic_s": time.monotonic(),
        "controller_state": state.controller_state,
        "controller_mode": state.controller_mode,
        "error_code": state.error_code,
        "warning_code": state.warning_code,
        "command_buffer_count": state.command_buffer_count,
        "api_pose_base": state.api_pose_base.tolist(),
        "joints_deg": np.rad2deg(state.joint_position_rad).tolist(),
        "wrist_wrench": state.wrist_wrench.tolist(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--duration-s", type=float, default=600.0)
    parser.add_argument("--acknowledge-robot-serial", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not np.isfinite(args.duration_s) or args.duration_s <= 0.0:
        raise ValueError("--duration-s must be positive and finite")
    config = load_deployment_config(args.config)
    if args.acknowledge_robot_serial != config.robot.expected_serial:
        raise ValueError(
            f"--acknowledge-robot-serial must equal {config.robot.expected_serial}"
        )

    stop_requested = False

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    client = XArmClient(config)
    teach_entered = False
    try:
        report = teach_preflight(client)
        enter_teach_mode(client, report)
        teach_entered = True
        deadline = time.monotonic() + args.duration_s
        with output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(_event(client, "teach_ready")) + "\n")
            stream.flush()
            print(json.dumps(_event(client, "teach_ready")), flush=True)
            while not stop_requested and time.monotonic() < deadline:
                time.sleep(0.25)
                state = client.read_state()
                if state.error_code != 0 or state.warning_code != 0:
                    raise XArmError(
                        "controller error/warning during teaching: "
                        f"{state.error_code}/{state.warning_code}"
                    )
                if state.command_buffer_count != 0:
                    raise XArmError("command buffer became non-empty during teaching")
                if state.controller_mode != 2:
                    raise XArmError(
                        f"controller left teaching mode: {state.controller_mode}"
                    )
            stream.write(json.dumps(_event(client, "teach_stopping")) + "\n")
            stream.flush()
    finally:
        if teach_entered:
            with suppress(Exception):
                exit_teach_mode(client)
        with suppress(Exception):
            with output.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(_event(client, "teach_stopped")) + "\n")
        client.close()


if __name__ == "__main__":
    main()
