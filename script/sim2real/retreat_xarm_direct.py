"""Send one direct base-+Z retreat command after a policy run."""

from __future__ import annotations

import argparse
import json
import time
from contextlib import suppress
from pathlib import Path

import numpy as np

from sim2real.config import DeploymentConfig, load_deployment_config
from sim2real.transforms import quat_wxyz_to_euler_xyz
from sim2real.xarm import XArmClient, XArmError, _status


DIRECT_RETREAT_MM = 100.0


def execute_direct_retreat(
    client: XArmClient,
    config: DeploymentConfig,
    *,
    distance_mm: float = DIRECT_RETREAT_MM,
) -> dict:
    if client.motion_prepared or client.admittance_prepared:
        client.stop()
    state = client.read_state(read_gripper=False)
    errors = client.identity_errors()
    if state.controller_state not in (2, 4, 5):
        errors.append(f"controller state is {state.controller_state}")
    if state.error_code != 0 or state.warning_code != 0:
        errors.append(
            f"controller error/warning is {state.error_code}/{state.warning_code}"
        )
    if state.command_buffer_count != 0:
        errors.append("controller command buffer is not empty")
    target_position = state.api_pose_base[:3].copy()
    target_position[2] += distance_mm * 1.0e-3
    if np.any(target_position < np.asarray(config.safety.workspace_lower_m)) or np.any(
        target_position > np.asarray(config.safety.workspace_upper_m)
    ):
        errors.append("direct retreat target is outside the deployment workspace")
    if errors:
        raise XArmError("direct retreat preflight failed: " + "; ".join(errors))

    rpy = quat_wxyz_to_euler_xyz(state.api_pose_base[3:])
    target_sdk = np.concatenate((target_position * 1.0e3, rpy))
    mutation_started = False
    try:
        _status(client.arm.motion_enable(enable=True), "motion_enable")
        mutation_started = True
        _status(client.arm.set_mode(0), "set_mode(0)")
        _status(client.arm.set_state(0), "set_state(0)")
        time.sleep(0.10)
        _status(
            client.arm.set_position(
                *target_sdk.tolist(),
                speed=config.safety.command_speed_mm_s,
                mvacc=config.safety.command_acc_mm_s2,
                wait=True,
                timeout=20.0,
                is_radian=True,
            ),
            "set_position(direct base +Z retreat)",
        )
        _status(client.arm.set_state(4), "set_state(4) after direct retreat")
        ft_status = client.enable_ft_sampling()
        final = client.read_state(read_gripper=False)
        return {
            "executed": True,
            "requested_retreat_mm": distance_mm,
            "actual_retreat_mm": float(
                (final.api_pose_base[2] - state.api_pose_base[2]) * 1.0e3
            ),
            "start_api_pose_base": state.api_pose_base.tolist(),
            "final_api_pose_base": final.api_pose_base.tolist(),
            "final_wrist_wrench": final.wrist_wrench.tolist(),
            "controller_state": final.controller_state,
            "controller_mode": final.controller_mode,
            "error_code": final.error_code,
            "warning_code": final.warning_code,
            "command_buffer_count": final.command_buffer_count,
            "ft_sampling_started": ft_status.started,
            "ft_application_mode": ft_status.app_mode,
        }
    finally:
        if mutation_started and bool(getattr(client.arm, "connected", False)):
            with suppress(Exception):
                _status(client.arm.set_state(4), "set_state(4)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--config-sha256")
    parser.add_argument("--acknowledge-direct-retreat")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_deployment_config(args.config)
    if not args.execute:
        raise ValueError("direct retreat requires --execute")
    if args.config_sha256 != config.sha256:
        raise ValueError(f"execute requires --config-sha256 {config.sha256}")
    if args.acknowledge_direct_retreat != "INSERTJOCO_UP_100MM":
        raise ValueError(
            "execute requires --acknowledge-direct-retreat INSERTJOCO_UP_100MM"
        )
    client = XArmClient(config)
    try:
        result = execute_direct_retreat(client, config)
    finally:
        client.close()
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
