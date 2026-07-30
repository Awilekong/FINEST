"""Commission a short no-contact policy run through production Mode-7 admittance."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from script.sim2real.position_xarm_for_policy import (
    ORIENTATION_TOLERANCE_DEG,
    _orientation_error_deg,
    policy_start_pose,
)
from script.sim2real.run_xarm_policy import _run_policy
from sim2real.config import load_deployment_config
from sim2real.xarm import XArmClient, XArmError


MAX_START_POSITION_ERROR_M = 0.001
MAX_START_FORCE_N = 5.0
MAX_START_TORQUE_NM = 0.2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--duration-s", type=float, default=0.4)
    parser.add_argument("--output", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--config-sha256")
    parser.add_argument("--acknowledge-free-space-policy")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.1 <= args.duration_s <= 0.5:
        raise ValueError("--duration-s must be within [0.1, 0.5]")
    loaded = load_deployment_config(args.config)
    config = replace(
        loaded,
        native_admittance=replace(
            loaded.native_admittance,
            compliant_axis_verified=True,
            parameters_verified=True,
        ),
        safety=replace(
            loaded.safety,
            stop_force_norm_n=MAX_START_FORCE_N,
            stop_torque_norm_nm=MAX_START_TORQUE_NM,
        ),
    )
    if args.execute:
        if args.config_sha256 != loaded.sha256:
            raise ValueError(f"execute requires --config-sha256 {loaded.sha256}")
        if args.acknowledge_free_space_policy != "INSERTJOCO_POLICY_FREE_SPACE":
            raise ValueError(
                "execute requires --acknowledge-free-space-policy "
                "INSERTJOCO_POLICY_FREE_SPACE"
            )
    client = XArmClient(config)
    try:
        state = client.read_state(read_gripper=False)
        target = policy_start_pose(config)
        position_error_m = float(np.linalg.norm(state.api_pose_base[:3] - target[:3]))
        orientation_error_deg = _orientation_error_deg(
            target[3:], state.api_pose_base[3:]
        )
        force_norm_n = float(np.linalg.norm(state.wrist_wrench[:3]))
        torque_norm_nm = float(np.linalg.norm(state.wrist_wrench[3:]))
        problems: list[str] = []
        if position_error_m > MAX_START_POSITION_ERROR_M:
            problems.append(
                f"policy start position error is {position_error_m * 1e3:.3f} mm"
            )
        if orientation_error_deg > ORIENTATION_TOLERANCE_DEG:
            problems.append(
                f"policy start orientation error is {orientation_error_deg:.3f} deg"
            )
        if force_norm_n > MAX_START_FORCE_N or torque_norm_nm > MAX_START_TORQUE_NM:
            problems.append(
                "free-space policy start exceeds 5 N/0.2 Nm: "
                f"force={force_norm_n:.3f}, torque={torque_norm_nm:.3f}"
            )
        if state.controller_state not in (2, 4, 5):
            problems.append(f"controller state is {state.controller_state}")
        if state.error_code != 0 or state.warning_code != 0:
            problems.append(
                f"controller error/warning is {state.error_code}/{state.warning_code}"
            )
        if state.command_buffer_count != 0:
            problems.append("controller command buffer is not empty")
        if problems:
            raise XArmError("free-space policy preflight failed: " + "; ".join(problems))
        print(
            {
                "executed": bool(args.execute),
                "config_sha256": loaded.sha256,
                "duration_s": args.duration_s,
                "position_error_mm": position_error_m * 1.0e3,
                "orientation_error_deg": orientation_error_deg,
                "force_norm_n": force_norm_n,
                "torque_norm_nm": torque_norm_nm,
            }
        )
        if args.execute:
            _run_policy(
                client,
                config,
                mode="execute",
                duration_s=args.duration_s,
                output=Path(args.output).expanduser().resolve(),
            )
    finally:
        client.close()


if __name__ == "__main__":
    main()
