"""Commission a no-contact 50 Hz position stream in xArm admittance mode."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from script.sim2real.commission_xarm_admittance import (
    _read_required_payload,
    admittance_preflight,
    select_candidate,
)
from script.sim2real.commission_xarm_admittance_motion import _command_and_wait
from sim2real.config import load_deployment_config
from sim2real.transforms import quat_wxyz_to_euler_xyz
from sim2real.xarm import XArmClient, XArmError, _status


COMMAND_RATE_HZ = 50.0
COMMAND_PERIOD_S = 1.0 / COMMAND_RATE_HZ
DEFAULT_DURATION_S = 2.0
DEFAULT_AMPLITUDE_MM = 0.5
MAX_COMMAND_LATENCY_S = 0.060
MAX_SCHEDULE_LATENESS_S = 0.060
MIN_ACCEPTED_RATE_HZ = 47.5
MAX_FORCE_N = 5.0
MAX_TORQUE_NM = 0.2
MIN_TRACKED_AMPLITUDE_MM = 0.25
MAX_TRACKING_RMSE_MM = 0.25
MODE7_REPORT_READY_TIMEOUT_S = 1.0
MODE7_REPORT_READY_SAMPLE_PERIOD_S = 0.05
MODE7_ZERO_HEARTBEAT_DURATION_S = 0.2
MAX_MODE7_HEARTBEAT_DRIFT_MM = 0.25
SUPPORTED_CONTROLLER_MODES = (0, 7)


def _cached_vector(value: Any, length: int, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (length,) or not np.all(np.isfinite(vector)):
        raise XArmError(f"invalid cached {name}: {value!r}")
    return vector


def _percentile(values: list[float], percentile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def _best_tracking_lag(
    target_offset_mm: np.ndarray,
    actual_offset_mm: np.ndarray,
) -> tuple[int, float]:
    maximum_lag = min(25, len(target_offset_mm) - 2)
    best_lag = 0
    best_rmse = math.inf
    for lag in range(maximum_lag + 1):
        target = target_offset_mm[: len(target_offset_mm) - lag or None]
        actual = actual_offset_mm[lag:]
        rmse = float(np.sqrt(np.mean(np.square(actual - target))))
        if rmse < best_rmse:
            best_lag = lag
            best_rmse = rmse
    return best_lag, best_rmse


def _ft_status_dict(client: XArmClient) -> dict[str, Any]:
    status = client.read_ft_sensor_status()
    return {
        "started": status.started,
        "app_mode": status.app_mode,
        "error_code": status.error_code,
        "sensor_type": status.sensor_type,
        "sensor_id": status.sensor_id,
        "frequency_hz": status.frequency_hz,
    }


def _active_mode_snapshot(client: XArmClient) -> dict[str, Any]:
    return {
        "controller_state": int(_read_required_payload(client, "get_state")),
        "controller_mode_cached": int(client.arm.mode),
        "ft_mode": int(_read_required_payload(client, "get_ft_sensor_mode")),
        "ft_status": _ft_status_dict(client),
        "command_buffer_count": int(client.arm.cmd_num),
        "error_code": int(client.arm.error_code),
        "warning_code": int(client.arm.warn_code),
        "reported_pose6_mm_rad": _cached_vector(
            client.arm.position, 6, "TCP pose"
        ).tolist(),
        "reported_wrench": _cached_vector(
            client.arm.ft_ext_force,
            6,
            "compensated F/T wrench",
        ).tolist(),
    }


def _wait_mode7_runnable_report(
    client: XArmClient,
) -> tuple[bool, list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    deadline = time.monotonic() + MODE7_REPORT_READY_TIMEOUT_S
    consecutive_ready_samples = 0
    while time.monotonic() < deadline:
        time.sleep(MODE7_REPORT_READY_SAMPLE_PERIOD_S)
        queried_state = int(_read_required_payload(client, "get_state"))
        record = {
            "queried_state": queried_state,
            "controller_state_cached": int(client.arm.state),
            "controller_mode_cached": int(client.arm.mode),
            "command_buffer_count": int(client.arm.cmd_num),
            "error_code": int(client.arm.error_code),
            "warning_code": int(client.arm.warn_code),
        }
        records.append(record)
        if int(client.arm.error_code) != 0 or int(client.arm.warn_code) != 0:
            raise XArmError(
                "controller error/warning while waiting for the mode-7 report: "
                f"{client.arm.error_code}/{client.arm.warn_code}"
            )
        if int(client.arm.mode) != 7 or int(client.arm.cmd_num) != 0:
            raise XArmError(
                "mode-7 report readiness changed controller mode or command buffer: "
                f"{record!r}"
            )
        if queried_state in (0, 1, 2) and int(client.arm.state) in (0, 1, 2):
            consecutive_ready_samples += 1
            if consecutive_ready_samples >= 2:
                return True, records
        else:
            consecutive_ready_samples = 0
    return False, records


def _prepare_admittance_controller_mode(
    client: XArmClient,
    report: dict[str, Any],
    *,
    controller_mode: int,
) -> None:
    if controller_mode not in SUPPORTED_CONTROLLER_MODES:
        raise ValueError(f"unsupported controller mode: {controller_mode}")
    client._prepare_native_admittance()
    report["mode_zero_admittance_snapshot"] = _active_mode_snapshot(client)
    if controller_mode == 0:
        return

    _status(client.arm.set_mode(7), "set_mode(7) with native admittance active")
    _status(client.arm.set_state(0), "set_state(0) after set_mode(7)")
    time.sleep(0.10)
    switched = _active_mode_snapshot(client)
    report["mode7_switch_snapshot"] = switched
    ft_status = switched["ft_status"]
    if (
        switched["controller_mode_cached"] != 7
        or switched["controller_state"] not in (0, 1, 2, 5)
        or switched["ft_mode"] != 1
        or not ft_status["started"]
        or ft_status["app_mode"] != 1
        or ft_status["error_code"] != 0
        or switched["command_buffer_count"] != 0
        or switched["error_code"] != 0
        or switched["warning_code"] != 0
    ):
        raise XArmError(
            "mode 7 did not preserve native admittance after the controller-mode "
            f"switch: {switched!r}"
        )

    ready, readiness_records = _wait_mode7_runnable_report(client)
    report["mode7_report_readiness_records"] = readiness_records
    if not ready:
        last_record = readiness_records[-1]
        if not (
            last_record["queried_state"] == 5
            and last_record["controller_state_cached"] == 5
            and last_record["controller_mode_cached"] == 7
        ):
            raise XArmError(
                "mode 7 and native admittance never produced a synchronized runnable "
                f"report within {MODE7_REPORT_READY_TIMEOUT_S} seconds: "
                f"{last_record!r}"
            )
        report["mode7_delayed_rearm_attempted"] = True
        # Controller state 5 is MODE_CHANGE. Reissuing set_mode(7) here would
        # create another mode-change event and clear the command path again.
        _status(client.arm.set_state(0), "set_state(0) after stable mode-7 state 5")
        report["mode7_immediate_command_after_rearm"] = True



def _execute_mode7_zero_target_heartbeat(
    client: XArmClient,
    report: dict[str, Any],
) -> None:
    target6 = _cached_vector(client.arm.position, 6, "TCP pose")
    start_position_mm = target6[:3].copy()
    command_count = int(round(MODE7_ZERO_HEARTBEAT_DURATION_S * COMMAND_RATE_HZ))
    records: list[dict[str, Any]] = []
    report["mode7_zero_target_heartbeat"] = {
        "command_count": command_count,
        "records": records,
    }
    stream_start = time.monotonic()
    for index in range(command_count):
        deadline = stream_start + index * COMMAND_PERIOD_S
        remaining = deadline - time.monotonic()
        if remaining > 0.0:
            time.sleep(remaining)
        _status(
            client.arm.set_position(
                *target6.tolist(),
                speed=client.config.safety.command_speed_mm_s,
                mvacc=client.config.safety.command_acc_mm_s2,
                wait=False,
                is_radian=True,
            ),
            f"set_position(mode-7 zero heartbeat {index})",
        )
        pose6 = _cached_vector(client.arm.position, 6, "TCP pose")
        wrench = _cached_vector(
            client.arm.ft_ext_force,
            6,
            "compensated F/T wrench",
        )
        force_norm_n = float(np.linalg.norm(wrench[:3]))
        torque_norm_nm = float(np.linalg.norm(wrench[3:]))
        record = {
            "index": index,
            "elapsed_s": time.monotonic() - stream_start,
            "reported_pose6_mm_rad": pose6.tolist(),
            "reported_wrench": wrench.tolist(),
            "controller_state_cached": int(client.arm.state),
            "controller_mode_cached": int(client.arm.mode),
            "command_buffer_count": int(client.arm.cmd_num),
            "error_code": int(client.arm.error_code),
            "warning_code": int(client.arm.warn_code),
        }
        records.append(record)
        allowed_states = (0, 1, 2, 5) if index == 0 else (0, 1, 2)
        if int(client.arm.mode) != 7 or int(client.arm.state) not in allowed_states:
            raise XArmError(
                "controller left the runnable mode-7 state during the zero-target "
                f"heartbeat: mode={client.arm.mode}, state={client.arm.state}"
            )
        if int(client.arm.error_code) != 0 or int(client.arm.warn_code) != 0:
            raise XArmError(
                "controller error/warning during the mode-7 zero-target heartbeat: "
                f"{client.arm.error_code}/{client.arm.warn_code}"
            )
        if int(client.arm.cmd_num) > 1:
            raise XArmError(
                "command buffer exceeded one during the mode-7 zero-target heartbeat"
            )
        if force_norm_n > MAX_FORCE_N or torque_norm_nm > MAX_TORQUE_NM:
            raise XArmError(
                "no-contact force limit exceeded during the mode-7 zero-target "
                f"heartbeat: force={force_norm_n:.3f} N, "
                f"torque={torque_norm_nm:.3f} Nm"
            )
    after = _active_mode_snapshot(client)
    drift_mm = float(
        np.linalg.norm(
            np.asarray(after["reported_pose6_mm_rad"], dtype=np.float64)[:3]
            - start_position_mm
        )
    )
    report["mode7_zero_target_heartbeat"].update(
        {
            "after": after,
            "translation_drift_mm": drift_mm,
        }
    )
    after_ft_status = after["ft_status"]
    if (
        after["controller_mode_cached"] != 7
        or after["controller_state"] not in (0, 1, 2)
        or after["ft_mode"] != 1
        or not after_ft_status["started"]
        or after_ft_status["app_mode"] != 1
        or after_ft_status["error_code"] != 0
        or after["command_buffer_count"] > 1
        or after["error_code"] != 0
        or after["warning_code"] != 0
        or drift_mm > MAX_MODE7_HEARTBEAT_DRIFT_MM
    ):
        raise XArmError(
            "mode-7 zero-target heartbeat did not retain native admittance: "
            f"{after!r}, drift_mm={drift_mm}"
        )


def _stop_and_restore_mode_zero(client: XArmClient) -> None:
    try:
        client.stop()
    finally:
        if bool(getattr(client.arm, "connected", False)) and int(client.arm.mode) != 0:
            _status(client.arm.set_mode(0), "set_mode(0) after admittance test")


def execute_admittance_mode_compatibility(
    client: XArmClient,
    report: dict[str, Any],
    *,
    controller_mode: int,
) -> dict[str, Any]:
    if not report["valid"]:
        raise XArmError("admittance preflight failed: " + "; ".join(report["errors"]))
    try:
        _prepare_admittance_controller_mode(
            client,
            report,
            controller_mode=controller_mode,
        )
        if controller_mode == 7:
            _execute_mode7_zero_target_heartbeat(client, report)
        report.update(
            {
                "executed": True,
                "compatibility_only": True,
                "controller_mode": controller_mode,
                "mode_admittance_compatible": True,
                "validated_50hz": False,
            }
        )
        return report
    finally:
        _stop_and_restore_mode_zero(client)


def execute_admittance_50hz_stream(
    client: XArmClient,
    report: dict[str, Any],
    *,
    duration_s: float,
    amplitude_mm: float,
    controller_mode: int = 0,
) -> dict[str, Any]:
    if not report["valid"]:
        raise XArmError("admittance preflight failed: " + "; ".join(report["errors"]))
    command_count = int(round(duration_s * COMMAND_RATE_HZ))
    if command_count < 2:
        raise ValueError("50 Hz stream requires at least two commands")
    start = client.read_state(read_gripper=False)
    start_position_m = start.api_pose_base[:3].copy()
    start_quaternion = start.api_pose_base[3:].copy()
    target_rpy_rad = quat_wxyz_to_euler_xyz(start_quaternion)
    records: list[dict[str, Any]] = []
    report["stream_records"] = records
    try:
        _prepare_admittance_controller_mode(
            client,
            report,
            controller_mode=controller_mode,
        )
        stream_start = time.monotonic()
        if controller_mode == 0:
            stream_start += COMMAND_PERIOD_S
        for index in range(command_count):
            deadline = stream_start + index * COMMAND_PERIOD_S
            remaining = deadline - time.monotonic()
            if remaining > 0.0:
                time.sleep(remaining)
            send_started = time.monotonic()
            scheduled_elapsed_s = index * COMMAND_PERIOD_S
            phase = scheduled_elapsed_s / duration_s
            target_offset_mm = amplitude_mm * math.sin(math.pi * phase) ** 2
            target_position_m = start_position_m.copy()
            target_position_m[2] += target_offset_mm * 1.0e-3
            target6 = np.concatenate((target_position_m * 1.0e3, target_rpy_rad))
            code = client.arm.set_position(
                *target6.tolist(),
                speed=client.config.safety.command_speed_mm_s,
                mvacc=client.config.safety.command_acc_mm_s2,
                wait=False,
                is_radian=True,
            )
            send_finished = time.monotonic()
            code = int(code[0] if isinstance(code, (tuple, list)) else code)
            if code != 0:
                raise XArmError(
                    f"50 Hz set_position command {index} failed with code {code}"
                )
            call_latency_s = send_finished - send_started
            schedule_lateness_s = send_started - deadline
            cached_pose6 = _cached_vector(client.arm.position, 6, "TCP pose")
            cached_wrench = _cached_vector(
                client.arm.ft_ext_force,
                6,
                "compensated F/T wrench",
            )
            force_norm_n = float(np.linalg.norm(cached_wrench[:3]))
            torque_norm_nm = float(np.linalg.norm(cached_wrench[3:]))
            record = {
                "index": index,
                "scheduled_elapsed_s": scheduled_elapsed_s,
                "actual_send_elapsed_s": send_started - stream_start,
                "schedule_lateness_s": schedule_lateness_s,
                "call_latency_s": call_latency_s,
                "target_offset_mm": target_offset_mm,
                "target_position_m": target_position_m.tolist(),
                "reported_pose6_mm_rad": cached_pose6.tolist(),
                "reported_offset_mm": float(cached_pose6[2] - start_position_m[2] * 1.0e3),
                "reported_wrench": cached_wrench.tolist(),
                "controller_state_cached": int(client.arm.state),
                "controller_mode_cached": int(client.arm.mode),
                "command_buffer_count": int(client.arm.cmd_num),
                "error_code": int(client.arm.error_code),
                "warning_code": int(client.arm.warn_code),
            }
            records.append(record)
            if call_latency_s > MAX_COMMAND_LATENCY_S:
                raise XArmError(
                    f"50 Hz command latency exceeded {MAX_COMMAND_LATENCY_S} seconds"
                )
            if schedule_lateness_s > MAX_SCHEDULE_LATENESS_S:
                raise XArmError(
                    f"50 Hz schedule lateness exceeded {MAX_SCHEDULE_LATENESS_S} seconds"
                )
            if int(client.arm.mode) != controller_mode:
                raise XArmError(
                    f"controller left mode {controller_mode} during 50 Hz stream"
                )
            if int(client.arm.error_code) != 0 or int(client.arm.warn_code) != 0:
                raise XArmError(
                    "controller error/warning during 50 Hz stream: "
                    f"{client.arm.error_code}/{client.arm.warn_code}"
                )
            if int(client.arm.cmd_num) > 1:
                raise XArmError("command buffer exceeded one during 50 Hz stream")
            if force_norm_n > MAX_FORCE_N or torque_norm_nm > MAX_TORQUE_NM:
                raise XArmError(
                    "no-contact force limit exceeded during 50 Hz stream: "
                    f"force={force_norm_n:.3f} N, torque={torque_norm_nm:.3f} Nm"
                )

        active_state = int(_read_required_payload(client, "get_state"))
        active_ft_mode = int(
            _read_required_payload(client, "get_ft_sensor_mode")
        )
        return_motion = _command_and_wait(
            client,
            label="50 Hz stream return to start",
            target_position_m=start_position_m,
            target_rpy_rad=target_rpy_rad,
            reference_quaternion=start_quaternion,
            expected_controller_mode=controller_mode,
        )
        target_offsets = np.asarray(
            [item["target_offset_mm"] for item in records], dtype=np.float64
        )
        actual_offsets = np.asarray(
            [item["reported_offset_mm"] for item in records], dtype=np.float64
        )
        send_times = np.asarray(
            [item["actual_send_elapsed_s"] for item in records], dtype=np.float64
        )
        achieved_rate_hz = float(
            (len(send_times) - 1) / (send_times[-1] - send_times[0])
        )
        best_lag_samples, best_tracking_rmse_mm = _best_tracking_lag(
            target_offsets,
            actual_offsets,
        )
        actual_peak_amplitude_mm = float(np.max(actual_offsets))
        call_latencies = [item["call_latency_s"] for item in records]
        schedule_lateness = [item["schedule_lateness_s"] for item in records]
        send_intervals = np.diff(send_times).tolist()
        acceptance = {
            "all_commands_accepted": len(records) == command_count,
            "achieved_rate": achieved_rate_hz >= MIN_ACCEPTED_RATE_HZ,
            "controller_state": active_state in (0, 1, 2),
            "controller_mode": int(client.arm.mode) == controller_mode,
            "ft_mode": active_ft_mode == 1,
            "tracked_amplitude": actual_peak_amplitude_mm >= MIN_TRACKED_AMPLITUDE_MM,
            "tracking_rmse": best_tracking_rmse_mm <= MAX_TRACKING_RMSE_MM,
            "return_error": float(
                np.linalg.norm(return_motion["final_position_error_mm"])
            )
            <= 0.25,
        }
        report.update(
            {
                "executed": True,
                "validated_50hz": all(acceptance.values()),
                "acceptance": acceptance,
                "command_rate_hz": COMMAND_RATE_HZ,
                "controller_mode": controller_mode,
                "command_count": command_count,
                "duration_s": duration_s,
                "amplitude_mm": amplitude_mm,
                "achieved_rate_hz": achieved_rate_hz,
                "call_latency_s": {
                    "median": _percentile(call_latencies, 50),
                    "p95": _percentile(call_latencies, 95),
                    "maximum": max(call_latencies),
                },
                "schedule_lateness_s": {
                    "median": _percentile(schedule_lateness, 50),
                    "p95": _percentile(schedule_lateness, 95),
                    "maximum": max(schedule_lateness),
                },
                "send_interval_s": {
                    "median": _percentile(send_intervals, 50),
                    "p95": _percentile(send_intervals, 95),
                    "maximum": max(send_intervals),
                },
                "active_controller_state_after_stream": active_state,
                "active_ft_mode_after_stream": active_ft_mode,
                "actual_peak_amplitude_mm": actual_peak_amplitude_mm,
                "best_tracking_lag_samples": best_lag_samples,
                "best_tracking_lag_ms": best_lag_samples * COMMAND_PERIOD_S * 1.0e3,
                "best_tracking_rmse_mm": best_tracking_rmse_mm,
                "maximum_force_norm_n": max(
                    float(np.linalg.norm(np.asarray(item["reported_wrench"])[:3]))
                    for item in records
                ),
                "maximum_torque_norm_nm": max(
                    float(np.linalg.norm(np.asarray(item["reported_wrench"])[3:]))
                    for item in records
                ),
                "maximum_command_buffer_count": max(
                    item["command_buffer_count"] for item in records
                ),
                "return_motion": return_motion,
                "records": records,
            }
        )
        return report
    finally:
        _stop_and_restore_mode_zero(client)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--duration-s", type=float, default=DEFAULT_DURATION_S)
    parser.add_argument("--amplitude-mm", type=float, default=DEFAULT_AMPLITUDE_MM)
    parser.add_argument(
        "--controller-mode",
        type=int,
        choices=SUPPORTED_CONTROLLER_MODES,
        default=0,
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--compatibility-only", action="store_true")
    parser.add_argument("--config-sha256")
    parser.add_argument("--acknowledge-admittance-50hz")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 1.0 <= args.duration_s <= 3.0:
        raise ValueError("--duration-s must be within [1.0, 3.0]")
    if not 0.2 <= args.amplitude_mm <= 0.5:
        raise ValueError("--amplitude-mm must be within [0.2, 0.5]")
    config = select_candidate(load_deployment_config(args.config), "base-z")
    if args.execute:
        if args.config_sha256 != config.sha256:
            raise ValueError(f"execute requires --config-sha256 {config.sha256}")
        if args.compatibility_only:
            required_acknowledgement = "INSERTJOCO_ADMITTANCE_COMPATIBILITY"
        else:
            required_acknowledgement = (
                "INSERTJOCO_MODE7_ADMITTANCE_50HZ"
                if args.controller_mode == 7
                else "INSERTJOCO_ADMITTANCE_50HZ"
            )
        if args.acknowledge_admittance_50hz != required_acknowledgement:
            raise ValueError(
                "execute requires --acknowledge-admittance-50hz "
                f"{required_acknowledgement}"
            )
    report: dict[str, Any] = {"executed": False}
    execution_error: Exception | None = None
    client = XArmClient(config)
    try:
        report = admittance_preflight(client)
        report.update(
            {
                "config_sha256": config.sha256,
                "requested_rate_hz": COMMAND_RATE_HZ,
                "requested_controller_mode": args.controller_mode,
                "requested_duration_s": args.duration_s,
                "requested_amplitude_mm": args.amplitude_mm,
                "executed": False,
            }
        )
        if args.execute:
            if args.compatibility_only:
                report = execute_admittance_mode_compatibility(
                    client,
                    report,
                    controller_mode=args.controller_mode,
                )
            else:
                report = execute_admittance_50hz_stream(
                    client,
                    report,
                    duration_s=args.duration_s,
                    amplitude_mm=args.amplitude_mm,
                    controller_mode=args.controller_mode,
                )
    except Exception as exc:
        execution_error = exc
        report.update(
            {
                "executed": bool(args.execute),
                "validated_50hz": False,
                "execution_error": f"{type(exc).__name__}: {exc}",
            }
        )
    finally:
        client.close()
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if execution_error is not None:
        raise execution_error


if __name__ == "__main__":
    main()
