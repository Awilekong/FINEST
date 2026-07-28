"""Inspect xArm factory HOME readiness without allowing factory-GoHome motion.

The controller's ``move_gohome`` trajectory is not collision-aware.  On the
laboratory installation it reached the table before reaching controller zero,
so this entry point intentionally remains diagnostic-only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from sim2real.config import load_deployment_config
from sim2real.xarm import XArmClient, XArmError


FACTORY_HOME_DISABLED_REASON = (
    "factory move_gohome is disabled: its controller-zero trajectory contacted "
    "the table in this laboratory installation; use a physically commissioned "
    "staged Cartesian route instead"
)


def home_preflight(client: XArmClient) -> dict[str, Any]:
    errors = client.identity_errors()
    state = client.read_state()
    if state.error_code != 0 or state.warning_code != 0:
        errors.append(
            f"controller error/warning is {state.error_code}/{state.warning_code}"
        )
    if state.command_buffer_count != 0:
        errors.append("controller command buffer is not empty")
    if state.controller_state not in (2, 4):
        errors.append(
            f"controller must be sleeping or stopped, got state {state.controller_state}"
        )
    current_deg = np.rad2deg(state.joint_position_rad)
    report = {
        "robot_serial": client.config.robot.expected_serial,
        "controller_state": state.controller_state,
        "controller_mode": state.controller_mode,
        "error_code": state.error_code,
        "warning_code": state.warning_code,
        "command_buffer_count": state.command_buffer_count,
        "start_joints_deg": current_deg.tolist(),
        "target": "xArm controller factory Home (diagnostic only)",
        "execution_allowed": False,
        "execution_disabled_reason": FACTORY_HOME_DISABLED_REASON,
        "start_api_pose_base": state.api_pose_base.tolist(),
        "errors": errors,
        "valid": not errors,
    }
    return report


def execute_home(client: XArmClient, report: dict[str, Any]) -> dict[str, Any]:
    del client, report
    raise XArmError(FACTORY_HOME_DISABLED_REASON)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--acknowledge-robot-serial")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_deployment_config(args.config)
    if args.execute and args.acknowledge_robot_serial != config.robot.expected_serial:
        raise ValueError(
            "--execute requires --acknowledge-robot-serial "
            f"{config.robot.expected_serial}"
        )
    client = XArmClient(config)
    try:
        report = home_preflight(client)
        report["executed"] = False
        if args.execute:
            report = execute_home(client, report)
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
