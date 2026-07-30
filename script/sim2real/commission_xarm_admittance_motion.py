"""Commission a bounded base-+Z round trip while xArm admittance is active."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from script.sim2real.commission_xarm_admittance import (
    _read_required_payload,
    admittance_preflight,
    select_candidate,
)
from sim2real.config import load_deployment_config
from sim2real.transforms import euler_xyz_to_quat_wxyz, quat_wxyz_to_euler_xyz
from sim2real.xarm import XArmClient, XArmError, _status


MOTION_SPEED_MM_S = 2.0
MOTION_ACCELERATION_MM_S2 = 20.0
MOTION_TIMEOUT_S = 3.0
MOTION_QUERY_DELAY_S = 0.05
POSITION_TOLERANCE_MM = 0.15
MAX_TRANSVERSE_DRIFT_MM = 0.25
MAX_ORIENTATION_ERROR_DEG = 0.25


def _orientation_error_deg(reference: np.ndarray, current: np.ndarray) -> float:
    return float(
        np.degrees(
            2.0
            * np.arccos(
                np.clip(abs(float(np.dot(reference, current))), 0.0, 1.0)
            )
        )
    )


def _command_and_wait(
    client: XArmClient,
    *,
    label: str,
    target_position_m: np.ndarray,
    target_rpy_rad: np.ndarray,
    reference_quaternion: np.ndarray,
    expected_controller_mode: int = 0,
) -> dict[str, Any]:
    target6 = np.concatenate((target_position_m * 1.0e3, target_rpy_rad))
    _status(
        client.arm.set_position(
            *target6.tolist(),
            speed=MOTION_SPEED_MM_S,
            mvacc=MOTION_ACCELERATION_MM_S2,
            wait=False,
            is_radian=True,
        ),
        f"set_position({label})",
    )
    started = time.monotonic()
    samples: list[dict[str, Any]] = []
    while True:
        time.sleep(MOTION_QUERY_DELAY_S)
        pose6 = np.asarray(
            _read_required_payload(client, "get_position", is_radian=True),
            dtype=np.float64,
        )
        time.sleep(MOTION_QUERY_DELAY_S)
        wrench = np.asarray(
            _read_required_payload(client, "get_ft_sensor_data", is_raw=False),
            dtype=np.float64,
        )
        controller_state = int(
            _read_required_payload(client, "get_state")
        )
        elapsed_s = time.monotonic() - started
        position_m = pose6[:3] * 1.0e-3
        position_error_mm = (position_m - target_position_m) * 1.0e3
        orientation_error_deg = _orientation_error_deg(
            reference_quaternion,
            euler_xyz_to_quat_wxyz(*pose6[3:].tolist()),
        )
        force_norm_n = float(np.linalg.norm(wrench[:3]))
        torque_norm_nm = float(np.linalg.norm(wrench[3:]))
        sample = {
            "elapsed_s": elapsed_s,
            "api_pose_base": np.concatenate(
                (position_m, euler_xyz_to_quat_wxyz(*pose6[3:].tolist()))
            ).tolist(),
            "wrist_wrench": wrench.tolist(),
            "position_error_mm": position_error_mm.tolist(),
            "orientation_error_deg": orientation_error_deg,
            "controller_state": controller_state,
            "controller_mode": int(client.arm.mode),
            "command_buffer_count": int(client.arm.cmd_num),
        }
        samples.append(sample)
        if (
            int(client.arm.mode) != expected_controller_mode
            or controller_state not in (0, 1, 2)
        ):
            raise XArmError(
                f"{label} left admittance run state: "
                f"mode={client.arm.mode}, state={controller_state}"
            )
        if int(client.arm.error_code) != 0 or int(client.arm.warn_code) != 0:
            raise XArmError(
                f"controller error/warning during {label}: "
                f"{client.arm.error_code}/{client.arm.warn_code}"
            )
        if int(client.arm.cmd_num) > 1:
            raise XArmError(f"command buffer exceeded one command during {label}")
        if force_norm_n > 5.0 or torque_norm_nm > 0.2:
            raise XArmError(
                f"no-contact force limit exceeded during {label}: "
                f"force={force_norm_n:.3f} N, torque={torque_norm_nm:.3f} Nm"
            )
        if orientation_error_deg > MAX_ORIENTATION_ERROR_DEG:
            raise XArmError(
                f"orientation drift exceeded {MAX_ORIENTATION_ERROR_DEG} degrees "
                f"during {label}: {orientation_error_deg:.3f}"
            )
        if np.linalg.norm(position_error_mm[:2]) > MAX_TRANSVERSE_DRIFT_MM:
            raise XArmError(
                f"transverse drift exceeded {MAX_TRANSVERSE_DRIFT_MM} mm "
                f"during {label}: {position_error_mm[:2].tolist()}"
            )
        if (
            abs(float(position_error_mm[2])) <= POSITION_TOLERANCE_MM
            and int(client.arm.cmd_num) == 0
        ):
            return {
                "label": label,
                "target_position_m": target_position_m.tolist(),
                "elapsed_s": elapsed_s,
                "sample_count": len(samples),
                "samples": samples,
                "final_position_error_mm": position_error_mm.tolist(),
                "maximum_force_norm_n": max(
                    float(np.linalg.norm(np.asarray(item["wrist_wrench"])[:3]))
                    for item in samples
                ),
                "maximum_torque_norm_nm": max(
                    float(np.linalg.norm(np.asarray(item["wrist_wrench"])[3:]))
                    for item in samples
                ),
            }
        if elapsed_s >= MOTION_TIMEOUT_S:
            raise XArmError(
                f"{label} did not reach its target within {MOTION_TIMEOUT_S} seconds"
            )


def execute_admittance_z_round_trip(
    client: XArmClient,
    report: dict[str, Any],
    *,
    distance_mm: float,
) -> dict[str, Any]:
    if not report["valid"]:
        raise XArmError("admittance preflight failed: " + "; ".join(report["errors"]))
    start = client.read_state(read_gripper=False)
    start_position = start.api_pose_base[:3].copy()
    start_quaternion = start.api_pose_base[3:].copy()
    target_position = start_position.copy()
    target_position[2] += distance_mm * 1.0e-3
    target_rpy = quat_wxyz_to_euler_xyz(start_quaternion)
    try:
        client._prepare_native_admittance()
        rearmed_state = client.admittance_confirmed_state
        confirmed_ft_status = client.admittance_confirmed_ft_status
        rearmed_ft_mode = None if confirmed_ft_status is None else confirmed_ft_status.app_mode
        if rearmed_state not in (0, 1, 2) or rearmed_ft_mode != 1:
            raise XArmError(
                "post-transition admittance confirmation is unavailable: "
                f"state={rearmed_state}, ft_mode={rearmed_ft_mode}"
            )
        outward = _command_and_wait(
            client,
            label="base +Z admittance motion",
            target_position_m=target_position,
            target_rpy_rad=target_rpy,
            reference_quaternion=start_quaternion,
        )
        returned = _command_and_wait(
            client,
            label="return to start",
            target_position_m=start_position,
            target_rpy_rad=target_rpy,
            reference_quaternion=start_quaternion,
        )
        final_ft_mode = int(
            _read_required_payload(client, "get_ft_sensor_mode")
        )
        if final_ft_mode != 1:
            raise XArmError(
                f"F/T application mode changed during round trip: {final_ft_mode}"
            )
        report.update(
            {
                "executed": True,
                "distance_mm": distance_mm,
                "commands_sent": 2,
                "post_transition_rearmed_state": rearmed_state,
                "post_transition_rearmed_ft_mode": rearmed_ft_mode,
                "confirmed_ft_mode_during_motion": final_ft_mode,
                "outward_motion": outward,
                "return_motion": returned,
                "maximum_round_trip_error_mm": float(
                    np.linalg.norm(returned["final_position_error_mm"])
                ),
            }
        )
        return report
    finally:
        client.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--distance-mm", type=float, default=1.0)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--config-sha256")
    parser.add_argument("--acknowledge-admittance-motion")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.2 <= args.distance_mm <= 1.0:
        raise ValueError("--distance-mm must be within [0.2, 1.0]")
    config = select_candidate(load_deployment_config(args.config), "base-z")
    if args.execute:
        if args.config_sha256 != config.sha256:
            raise ValueError(f"execute requires --config-sha256 {config.sha256}")
        if args.acknowledge_admittance_motion != "INSERTJOCO_ADMITTANCE_Z_ROUND_TRIP":
            raise ValueError(
                "execute requires --acknowledge-admittance-motion "
                "INSERTJOCO_ADMITTANCE_Z_ROUND_TRIP"
            )
    client = XArmClient(config)
    try:
        report = admittance_preflight(client)
        report.update(
            {
                "config_sha256": config.sha256,
                "requested_distance_mm": args.distance_mm,
                "executed": False,
            }
        )
        if args.execute:
            report = execute_admittance_z_round_trip(
                client,
                report,
                distance_mm=args.distance_mm,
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
