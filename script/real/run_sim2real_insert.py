"""Run a deterministic Sim2Real insert actor on Flexiv RDK 1.7--1.9."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from envs.deployment.sim2real_insert.rdk1 import FlexivRdk1Robot
from envs.deployment.sim2real_insert.runtime import (
    Sim2RealController,
    configure_deployment_cpu,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-sn", required=True)
    parser.add_argument("--actor", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument(
        "--hole-position-m", required=True, type=float, nargs=3, metavar=("X", "Y", "Z")
    )
    parser.add_argument(
        "--hole-quaternion-wxyz",
        required=True,
        type=float,
        nargs=4,
        metavar=("W", "X", "Y", "Z"),
    )
    parser.add_argument("--task", required=True, choices=("circle", "square"))
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument(
        "--hard-force-n",
        type=float,
        help="Deployment-only emergency stop; defaults to the actor manifest.",
    )
    parser.add_argument(
        "--hard-torque-nm",
        type=float,
        help="Deployment-only emergency stop; defaults to the actor manifest.",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Connect and validate one live policy step without enabling or commanding motion.",
    )
    parser.add_argument("--confirm-motion", action="store_true")
    parser.add_argument("--confirm-unloaded", action="store_true")
    parser.add_argument("--confirm-tool-tcp", action="store_true")
    parser.add_argument("--torch-threads", type=int, default=4)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.preflight_only:
        missing_confirmations = [
            flag
            for flag, confirmed in (
                ("--confirm-motion", args.confirm_motion),
                ("--confirm-unloaded", args.confirm_unloaded),
                ("--confirm-tool-tcp", args.confirm_tool_tcp),
            )
            if not confirmed
        ]
        if missing_confirmations:
            raise SystemExit(
                "Refusing to command hardware without "
                + ", ".join(missing_confirmations)
            )
    configure_deployment_cpu(args.torch_threads)
    hole_quaternion = np.asarray(args.hole_quaternion_wxyz, dtype=np.float64)
    norm = np.linalg.norm(hole_quaternion)
    if not np.isfinite(norm) or norm < 1.0e-9:
        raise ValueError("Hole quaternion must be finite and non-zero")
    hole_quaternion /= norm
    robot = FlexivRdk1Robot(args.robot_sn)
    controller = Sim2RealController(
        robot=robot,
        actor_path=args.actor,
        manifest_path=args.manifest,
        hole_position_m=np.asarray(args.hole_position_m, dtype=np.float64),
        hole_quaternion_wxyz=hole_quaternion,
        task=args.task,
        log_path=args.log,
        hard_force_n=args.hard_force_n,
        hard_torque_nm=args.hard_torque_nm,
    )
    if args.preflight_only:
        report = controller.preflight()
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if bool(report["ready_for_motion"]) else 2
    try:
        robot.enable_and_switch_mode(
            hard_force_n=controller.safety.hard_force_n,
            hard_torque_nm=controller.safety.hard_torque_nm,
            max_linear_velocity_m_s=controller.max_linear_velocity_m_s,
            max_angular_velocity_rad_s=controller.max_angular_velocity_rad_s,
        )
        result = controller.run()
    finally:
        try:
            robot.hold_current_pose()
        except Exception:
            pass
        robot.stop()
    summary = controller.last_summary or {"result": result}
    print(
        "sim2real_insert "
        f"result={result} "
        f"peak_force_n={summary.get('peak_force_n')} "
        f"peak_torque_nm={summary.get('peak_torque_nm')} "
        f"elapsed_s={summary.get('elapsed_s')} "
        f"log={controller.log_path}"
    )
    return 0 if result == "success" else 2


if __name__ == "__main__":
    raise SystemExit(main())
