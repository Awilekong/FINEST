"""Commission a short no-contact xArm native-admittance hold without policy commands."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from sim2real.config import load_deployment_config
from sim2real.transforms import compose_pose_wxyz
from sim2real.xarm import XArmClient, XArmError
from script.sim2real.retreat_xarm_z import _is_moving


def select_candidate(config: Any, name: str) -> Any:
    native = config.native_admittance
    if name == "production":
        return config
    if name == "lab-known":
        native = replace(
            native,
            reference_frame="base",
            compliant_axes=(1.0, 1.0, 1.0, 0.0, 0.0, 0.0),
            mass=(0.06, 0.06, 0.08, 0.0006, 0.0006, 0.0006),
            stiffness=(2000.0, 2000.0, 1600.0, 8.0, 8.0, 8.0),
            damping=(0.0, 0.0, 0.35, 0.0, 0.0, 0.0),
        )
    elif name == "base-z":
        native = replace(native, reference_frame="base")
    else:
        raise ValueError(f"unknown admittance candidate: {name}")
    return replace(config, native_admittance=native)


def admittance_preflight(client: XArmClient) -> dict[str, Any]:
    errors = client.identity_errors()
    state = client.read_state(read_gripper=False)
    ft_status = client.read_ft_sensor_status()
    if not client.config.native_admittance.enabled:
        errors.append("native admittance is not selected by the deployment config")
    if state.controller_state not in (2, 4, 5):
        errors.append(
            "admittance commissioning requires stationary state 2, 4, or 5, "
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
            "commissioning requires normal F/T sampling: "
            f"started={ft_status.started}, mode={ft_status.app_mode}, "
            f"error={ft_status.error_code}"
        )
    force_norm = float(np.linalg.norm(state.wrist_wrench[:3]))
    torque_norm = float(np.linalg.norm(state.wrist_wrench[3:]))
    if force_norm > 5.0 or torque_norm > 0.2:
        errors.append(
            "commissioning requires a no-contact start below 5 N/0.2 Nm: "
            f"force={force_norm:.3f} N, torque={torque_norm:.3f} Nm"
        )
    if state.api_pose_base[2] < 0.100:
        errors.append("admittance commissioning requires API/TCP Z >= 100 mm clearance")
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
        "candidate": {
            "reference_frame": client.config.native_admittance.reference_frame,
            "compliant_axes": list(client.config.native_admittance.compliant_axes),
            "mass": list(client.config.native_admittance.mass),
            "stiffness": list(client.config.native_admittance.stiffness),
            "damping": list(client.config.native_admittance.damping),
        },
    }


def execute_admittance_hold(
    client: XArmClient,
    report: dict[str, Any],
    *,
    duration_s: float,
    max_drift_mm: float,
) -> dict[str, Any]:
    if not report["valid"]:
        raise XArmError("admittance preflight failed: " + "; ".join(report["errors"]))
    start = client.read_state(read_gripper=False)
    start_position = start.api_pose_base[:3].copy()
    start_quaternion = start.api_pose_base[3:].copy()
    static_fingertip_target = compose_pose_wxyz(
        start.api_pose_base,
        client.config.calibration.policy_from_api_pose,
    )
    samples: list[dict[str, Any]] = []
    try:
        # This entry point intentionally commissions the still-unverified
        # candidate. Production prepare_motion() continues to enforce every gate.
        client._prepare_native_admittance()
        command_sent = client.command_fingertip_pose(
            static_fingertip_target,
            current_api_pose=start.api_pose_base,
            command_buffer_count=0,
        )
        if not command_sent:
            raise XArmError("initial static servo target was not sent")
        deadline = time.monotonic() + duration_s
        started = time.monotonic()
        next_tick = time.monotonic()
        while time.monotonic() < deadline:
            state = client.read_state(read_gripper=False)
            command_sent = client.command_fingertip_pose(
                static_fingertip_target,
                current_api_pose=state.api_pose_base,
                command_buffer_count=state.command_buffer_count,
            )
            drift = state.api_pose_base[:3] - start_position
            drift_norm_mm = float(np.linalg.norm(drift) * 1.0e3)
            orientation_error_deg = float(
                np.degrees(
                    2.0
                    * np.arccos(
                        np.clip(
                            abs(
                                float(np.dot(start_quaternion, state.api_pose_base[3:]))
                            ),
                            0.0,
                            1.0,
                        )
                    )
                )
            )
            force_norm = float(np.linalg.norm(state.wrist_wrench[:3]))
            torque_norm = float(np.linalg.norm(state.wrist_wrench[3:]))
            samples.append(
                {
                    "elapsed_s": duration_s - max(deadline - time.monotonic(), 0.0),
                    "api_pose_base": state.api_pose_base.tolist(),
                    "wrist_wrench": state.wrist_wrench.tolist(),
                    "drift_m": drift.tolist(),
                    "drift_norm_mm": drift_norm_mm,
                    "orientation_error_deg": orientation_error_deg,
                    "controller_state": state.controller_state,
                    "controller_mode": state.controller_mode,
                    "command_buffer_count": state.command_buffer_count,
                    "command_sent": command_sent,
                }
            )
            if state.error_code != 0 or state.warning_code != 0:
                raise XArmError(
                    "controller error/warning during admittance hold: "
                    f"{state.error_code}/{state.warning_code}"
                )
            elapsed = time.monotonic() - started
            state_is_allowed = state.controller_state in (0, 1, 2) or (
                state.controller_state == 5 and elapsed <= 0.5
            )
            if state.controller_mode != 1 or not state_is_allowed:
                raise XArmError(
                    "controller left native-admittance run state: "
                    f"mode={state.controller_mode}, state={state.controller_state}"
                )
            if state.command_buffer_count != 0:
                raise XArmError("command buffer became non-empty during static hold")
            if force_norm > 5.0 or torque_norm > 0.2:
                raise XArmError(
                    "no-contact admittance force limit exceeded: "
                    f"force={force_norm:.3f} N, torque={torque_norm:.3f} Nm"
                )
            if drift_norm_mm > max_drift_mm:
                raise XArmError(
                    "native-admittance static drift exceeded limit: "
                    f"{drift_norm_mm:.3f} mm"
                )
            if orientation_error_deg > 0.5:
                raise XArmError(
                    "native-admittance orientation drift exceeded 0.5 degrees: "
                    f"{orientation_error_deg:.3f}"
                )
            next_tick += 0.02
            remaining = next_tick - time.monotonic()
            if remaining > 0.0:
                time.sleep(remaining)
        ft_status = client.read_ft_sensor_status()
        final = client.read_state(read_gripper=False)
        if final.controller_state not in (0, 1, 2):
            raise XArmError(
                "static servo stream did not leave controller ready: "
                f"state={final.controller_state}"
            )
        report.update(
            {
                "executed": True,
                "sample_count": len(samples),
                "samples": samples,
                "maximum_drift_mm": max(sample["drift_norm_mm"] for sample in samples),
                "maximum_orientation_error_deg": max(
                    sample["orientation_error_deg"] for sample in samples
                ),
                "final_ft_started": ft_status.started,
                "final_ft_mode": ft_status.app_mode,
                "final_ft_error": ft_status.error_code,
                "commands_sent": sum(bool(sample["command_sent"]) for sample in samples)
                + 1,
            }
        )
        return report
    finally:
        client.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--duration-s", type=float, default=3.0)
    parser.add_argument("--max-drift-mm", type=float, default=2.0)
    parser.add_argument(
        "--candidate",
        choices=("production", "lab-known", "base-z"),
        default="production",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--config-sha256")
    parser.add_argument("--acknowledge-static-admittance")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.5 <= args.duration_s <= 3.0:
        raise ValueError("--duration-s must be within [0.5, 3.0]")
    if not 0.5 <= args.max_drift_mm <= 2.0:
        raise ValueError("--max-drift-mm must be within [0.5, 2.0]")
    config = select_candidate(load_deployment_config(args.config), args.candidate)
    if args.execute:
        if args.config_sha256 != config.sha256:
            raise ValueError(f"execute requires --config-sha256 {config.sha256}")
        if args.acknowledge_static_admittance != "INSERTJOCO_STATIC_ADMITTANCE":
            raise ValueError(
                "execute requires --acknowledge-static-admittance "
                "INSERTJOCO_STATIC_ADMITTANCE"
            )
    client = XArmClient(config)
    try:
        report = admittance_preflight(client)
        report.update(
            {
                "config_sha256": config.sha256,
                "requested_duration_s": args.duration_s,
                "requested_max_drift_mm": args.max_drift_mm,
                "candidate_name": args.candidate,
                "executed": False,
            }
        )
        if args.execute:
            report = execute_admittance_hold(
                client,
                report,
                duration_s=args.duration_s,
                max_drift_mm=args.max_drift_mm,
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
