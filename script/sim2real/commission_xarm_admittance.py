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
from sim2real.transforms import euler_xyz_to_quat_wxyz
from sim2real.xarm import XArmClient, XArmError
from script.sim2real.retreat_xarm_z import _is_moving


ENTRY_ISOLATION_THRESHOLDS = (50.0, 50.0, 50.0, 2.0, 2.0, 2.0)
COMMISSION_INTER_QUERY_DELAY_S = 0.15


def select_candidate(config: Any, name: str) -> Any:
    # Commissioning owns its controller-mode transition explicitly and starts
    # from the official mode-0 admittance sequence even when production uses 7.
    native = replace(config.native_admittance, controller_mode=0)
    if name == "production":
        return replace(config, native_admittance=native)
    if name == "lab-known":
        native = replace(
            native,
            enabled=True,
            reference_frame="base",
            compliant_axes=(1.0, 1.0, 1.0, 0.0, 0.0, 0.0),
            mass=(0.06, 0.06, 0.08, 0.0006, 0.0006, 0.0006),
            stiffness=(2000.0, 2000.0, 1600.0, 8.0, 8.0, 8.0),
            damping=(0.0, 0.0, 0.35, 0.0, 0.0, 0.0),
        )
    elif name in ("base-z", "base-z-entry-isolation"):
        native = replace(
            native,
            enabled=True,
            reference_frame="base",
            mass=(0.06, 0.06, 0.08, 0.0006, 0.0006, 0.0006),
            stiffness=(2000.0, 2000.0, 1600.0, 8.0, 8.0, 8.0),
            damping=(0.0, 0.0, 0.35, 0.0, 0.0, 0.0),
        )
    else:
        raise ValueError(f"unknown admittance candidate: {name}")
    return replace(config, native_admittance=native)


def candidate_reaction_thresholds(name: str) -> tuple[float, ...] | None:
    if name == "base-z-entry-isolation":
        return ENTRY_ISOLATION_THRESHOLDS
    return None


def _set_reaction_thresholds(client: XArmClient, values: tuple[float, ...]) -> None:
    response = client.arm.set_ft_admittance_ctrl_threshold(list(values))
    code = response[0] if isinstance(response, (tuple, list)) else response
    if int(code) != 0:
        raise XArmError(f"set_ft_admittance_ctrl_threshold failed with code {code}")
    readback = client.arm.get_ft_admittance_ctrl_threshold()
    if (
        not isinstance(readback, (tuple, list))
        or len(readback) < 2
        or int(readback[0]) != 0
        or not np.allclose(readback[1], values, atol=1.0e-6, rtol=0.0)
    ):
        raise XArmError(f"reaction-threshold readback mismatch: {readback!r}")


def _read_optional_payload(client: XArmClient, method_name: str) -> Any:
    if not hasattr(client.arm, method_name):
        return None
    response = getattr(client.arm, method_name)()
    if (
        not isinstance(response, (tuple, list))
        or len(response) < 2
        or int(response[0]) != 0
    ):
        return {"error": repr(response)}
    return response[1]


def _read_required_payload(client: XArmClient, method_name: str, **kwargs: Any) -> Any:
    response = getattr(client.arm, method_name)(**kwargs)
    if (
        not isinstance(response, (tuple, list))
        or len(response) < 2
        or int(response[0]) != 0
    ):
        raise XArmError(f"{method_name} failed: {response!r}")
    return response[1]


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
    raw_response = client.arm.get_ft_sensor_data(is_raw=True)
    if (
        not isinstance(raw_response, (tuple, list))
        or len(raw_response) < 2
        or int(raw_response[0]) != 0
    ):
        errors.append(f"raw F/T read failed: {raw_response!r}")
        raw_wrench = np.full(6, np.nan, dtype=np.float64)
    else:
        raw_wrench = np.asarray(raw_response[1], dtype=np.float64)
        if raw_wrench.shape != (6,) or not np.all(np.isfinite(raw_wrench)):
            errors.append(f"raw F/T payload is invalid: {raw_response!r}")
            raw_wrench = np.full(6, np.nan, dtype=np.float64)
    if force_norm > 5.0 or torque_norm > 0.2:
        errors.append(
            "commissioning requires a no-contact start below 5 N/0.2 Nm: "
            f"force={force_norm:.3f} N, torque={torque_norm:.3f} Nm"
        )
    if state.api_pose_base[2] < 0.100:
        errors.append("admittance commissioning requires API/TCP Z >= 100 mm clearance")
    reaction_thresholds = None
    full_ft_config = _read_optional_payload(client, "get_ft_sensor_config")
    if hasattr(client.arm, "get_ft_admittance_ctrl_threshold"):
        response = client.arm.get_ft_admittance_ctrl_threshold()
        if isinstance(response, (tuple, list)) and len(response) >= 2:
            if int(response[0]) == 0:
                reaction_thresholds = list(response[1])
            else:
                errors.append(
                    "get_ft_admittance_ctrl_threshold failed with code "
                    f"{response[0]}"
                )
        else:
            errors.append(
                "get_ft_admittance_ctrl_threshold returned an invalid payload"
            )
    return {
        "valid": not errors,
        "errors": errors,
        "start_api_pose_base": state.api_pose_base.tolist(),
        "start_wrist_wrench": state.wrist_wrench.tolist(),
        "start_raw_wrist_wrench": raw_wrench.tolist(),
        "start_raw_force_norm_n": float(np.linalg.norm(raw_wrench[:3])),
        "start_raw_torque_norm_nm": float(np.linalg.norm(raw_wrench[3:])),
        "controller_state": state.controller_state,
        "controller_mode": state.controller_mode,
        "command_buffer_count": state.command_buffer_count,
        "ft_started": ft_status.started,
        "ft_mode": ft_status.app_mode,
        "ft_error": ft_status.error_code,
        "ft_config": full_ft_config,
        "reaction_thresholds": reaction_thresholds,
        "ft_collision_detection": _read_optional_payload(
            client, "get_ft_collision_detection"
        ),
        "ft_collision_thresholds": _read_optional_payload(
            client, "get_ft_collision_threshold"
        ),
        "ft_collision_rebound": _read_optional_payload(
            client, "get_ft_collision_rebound"
        ),
        "motor_enable_states": list(
            getattr(client.arm, "motor_enable_states", ())
        ),
        "motor_brake_states": list(
            getattr(client.arm, "motor_brake_states", ())
        ),
        "sdk_ready": bool(getattr(client.arm, "ready", False)),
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
    reaction_thresholds: tuple[float, ...] | None = None,
) -> dict[str, Any]:
    if not report["valid"]:
        raise XArmError("admittance preflight failed: " + "; ".join(report["errors"]))
    start = client.read_state(read_gripper=False)
    start_position = start.api_pose_base[:3].copy()
    start_quaternion = start.api_pose_base[3:].copy()
    samples: list[dict[str, Any]] = []
    original_thresholds = report.get("reaction_thresholds")
    thresholds_changed = False
    try:
        if reaction_thresholds is not None:
            if not isinstance(original_thresholds, list) or len(original_thresholds) != 6:
                raise XArmError("reaction thresholds are unavailable for safe restore")
            _set_reaction_thresholds(client, reaction_thresholds)
            thresholds_changed = True
            report["applied_reaction_thresholds"] = list(reaction_thresholds)
        # This entry point intentionally commissions the still-unverified
        # candidate. Production prepare_motion() continues to enforce every gate.
        client._prepare_native_admittance()
        confirmed_state = client.admittance_confirmed_state
        confirmed_ft_status = client.admittance_confirmed_ft_status
        if confirmed_state not in (0, 1, 2) or confirmed_ft_status is None:
            raise XArmError("native-admittance confirmation snapshot is unavailable")
        verified_silent_s = max(2.0, duration_s)
        if verified_silent_s > 2.0:
            time.sleep(verified_silent_s - 2.0)
        pose6 = np.asarray(
            _read_required_payload(
                client,
                "get_position",
                is_radian=True,
            ),
            dtype=np.float64,
        )
        time.sleep(COMMISSION_INTER_QUERY_DELAY_S)
        wrench = np.asarray(
            _read_required_payload(
                client,
                "get_ft_sensor_data",
                is_raw=False,
            ),
            dtype=np.float64,
        )
        final_pose = np.concatenate(
            (pose6[:3] * 1.0e-3, euler_xyz_to_quat_wxyz(*pose6[3:].tolist()))
        )
        drift = final_pose[:3] - start_position
        drift_norm_mm = float(np.linalg.norm(drift) * 1.0e3)
        orientation_error_deg = float(
            np.degrees(
                2.0
                * np.arccos(
                    np.clip(
                        abs(float(np.dot(start_quaternion, final_pose[3:]))),
                        0.0,
                        1.0,
                    )
                )
            )
        )
        force_norm = float(np.linalg.norm(wrench[:3]))
        torque_norm = float(np.linalg.norm(wrench[3:]))
        samples.append(
            {
                "elapsed_s": verified_silent_s,
                "api_pose_base": final_pose.tolist(),
                "wrist_wrench": wrench.tolist(),
                "drift_m": drift.tolist(),
                "drift_norm_mm": drift_norm_mm,
                "orientation_error_deg": orientation_error_deg,
                "controller_state": confirmed_state,
                "controller_mode": int(client.arm.mode),
                "command_buffer_count": int(client.arm.cmd_num),
            }
        )
        if int(client.arm.mode) != 0:
            raise XArmError(
                f"silent admittance hold left controller mode {client.arm.mode}"
            )
        if int(client.arm.error_code) != 0 or int(client.arm.warn_code) != 0:
            raise XArmError(
                "controller error/warning during admittance hold: "
                f"{client.arm.error_code}/{client.arm.warn_code}"
            )
        if int(client.arm.cmd_num) != 0:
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
        report.update(
            {
                "executed": True,
                "sample_count": len(samples),
                "samples": samples,
                "maximum_drift_mm": max(sample["drift_norm_mm"] for sample in samples),
                "maximum_orientation_error_deg": max(
                    sample["orientation_error_deg"] for sample in samples
                ),
                "final_ft_started": confirmed_ft_status.started,
                "final_ft_mode": confirmed_ft_status.app_mode,
                "final_ft_error": confirmed_ft_status.error_code,
                "commands_sent": 0,
                "verified_silent_transition_s": verified_silent_s,
            }
        )
        return report
    finally:
        try:
            client.stop()
        finally:
            if thresholds_changed:
                _set_reaction_thresholds(client, tuple(original_thresholds))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--duration-s", type=float, default=3.0)
    parser.add_argument("--max-drift-mm", type=float, default=2.0)
    parser.add_argument(
        "--candidate",
        choices=(
            "production",
            "lab-known",
            "base-z",
            "base-z-entry-isolation",
        ),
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
                reaction_thresholds=candidate_reaction_thresholds(args.candidate),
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
