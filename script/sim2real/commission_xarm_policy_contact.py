"""Commission a bounded policy contact stage with an automatic Mode-7 retreat."""

from __future__ import annotations

import argparse
import json
import time
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from script.sim2real.position_xarm_for_policy import (
    ORIENTATION_TOLERANCE_DEG,
    _orientation_error_deg,
    policy_start_pose,
)
from script.sim2real.retreat_xarm_direct import execute_direct_retreat
from script.sim2real.run_xarm_policy import _append_jsonl, _run_policy, _state_dict
from sim2real.config import DeploymentConfig, load_deployment_config
from sim2real.contract import INSERTION_DEPLOYMENT_CONTRACT
from sim2real.transforms import compose_pose_wxyz
from sim2real.xarm import XArmClient, XArmError


MAX_START_POSITION_ERROR_M = 0.001
STAGED_STOP_FORCE_N = 30.0
STAGED_STOP_TORQUE_NM = 2.0
RETREAT_DISTANCE_M = 0.005
RETREAT_TIMEOUT_S = 1.5
RETREAT_POSITION_TOLERANCE_M = 0.0005
RETREAT_FORCE_ABORT_N = 20.0
RETREAT_TORQUE_ABORT_NM = 2.0
RETREAT_ALLOWED_FORCE_INCREASE_N = 2.0
RETREAT_ALLOWED_TORQUE_INCREASE_NM = 0.2


def _contact_stage_config(config: DeploymentConfig) -> DeploymentConfig:
    return replace(
        config,
        native_admittance=replace(
            config.native_admittance,
            compliant_axis_verified=True,
            parameters_verified=True,
        ),
        safety=replace(
            config.safety,
            stop_force_norm_n=STAGED_STOP_FORCE_N,
            stop_torque_norm_nm=STAGED_STOP_TORQUE_NM,
        ),
    )


def contact_stage_preflight(
    client: XArmClient,
    config: DeploymentConfig,
    *,
    expected_start_offset_xy_m: tuple[float, float] = (0.0, 0.0),
) -> dict[str, Any]:
    state = client.read_state(read_gripper=False)
    target = policy_start_pose(
        config,
        start_offset_xy_m=expected_start_offset_xy_m,
    )
    position_error_m = float(np.linalg.norm(state.api_pose_base[:3] - target[:3]))
    orientation_error_deg = _orientation_error_deg(target[3:], state.api_pose_base[3:])
    force_norm_n = float(np.linalg.norm(state.wrist_wrench[:3]))
    torque_norm_nm = float(np.linalg.norm(state.wrist_wrench[3:]))
    problems: list[str] = []
    if position_error_m > MAX_START_POSITION_ERROR_M:
        problems.append(
            f"policy start position error is {position_error_m * 1.0e3:.3f} mm"
        )
    if orientation_error_deg > ORIENTATION_TOLERANCE_DEG:
        problems.append(
            f"policy start orientation error is {orientation_error_deg:.3f} deg"
        )
    if force_norm_n > STAGED_STOP_FORCE_N or torque_norm_nm > STAGED_STOP_TORQUE_NM:
        problems.append(
            "contact-stage start exceeds 30 N/2 Nm: "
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
    return {
        "valid": not problems,
        "errors": problems,
        "position_error_mm": position_error_m * 1.0e3,
        "orientation_error_deg": orientation_error_deg,
        "force_norm_n": force_norm_n,
        "torque_norm_nm": torque_norm_nm,
        "expected_start_offset_xy_mm": (
            np.asarray(expected_start_offset_xy_m) * 1.0e3
        ).tolist(),
        "state": _state_dict(state),
    }


def execute_active_admittance_retreat(
    client: XArmClient,
    config: DeploymentConfig,
    *,
    output: Path | None,
    distance_m: float = RETREAT_DISTANCE_M,
    timeout_s: float = RETREAT_TIMEOUT_S,
) -> dict[str, Any]:
    """Replace the last policy target with a fixed upward target at 50 Hz."""
    if not client.motion_prepared or not client.admittance_prepared:
        raise XArmError("active-admittance retreat requires a prepared controller")
    if not config.native_admittance.enabled:
        raise XArmError("active-admittance retreat requires native admittance")
    if config.native_admittance.controller_mode != 7:
        raise XArmError("active-admittance retreat requires controller mode 7")
    if not 0.0 < distance_m <= config.safety.max_translation_step_m[2]:
        raise ValueError(
            "retreat distance must be positive and within the configured Z target limit"
        )

    period = 1.0 / INSERTION_DEPLOYMENT_CONTRACT.control_rate_hz
    initial_state = client.read_state(read_gripper=False)
    initial_fingertip = compose_pose_wxyz(
        initial_state.api_pose_base,
        config.calibration.policy_from_api_pose,
    )
    initial_force_n = float(np.linalg.norm(initial_state.wrist_wrench[:3]))
    initial_torque_nm = float(np.linalg.norm(initial_state.wrist_wrench[3:]))
    if initial_force_n >= config.wrench.hard_force_norm_n:
        raise XArmError(
            "loaded retreat cannot start above the raw force hard limit: "
            f"{initial_force_n:.3f} N"
        )
    if initial_torque_nm >= config.wrench.hard_torque_norm_nm:
        raise XArmError(
            "loaded retreat cannot start above the raw torque hard limit: "
            f"{initial_torque_nm:.3f} Nm"
        )
    force_abort_n = min(
        config.wrench.hard_force_norm_n,
        max(
            RETREAT_FORCE_ABORT_N,
            initial_force_n + RETREAT_ALLOWED_FORCE_INCREASE_N,
        ),
    )
    torque_abort_nm = min(
        config.wrench.hard_torque_norm_nm,
        max(
            RETREAT_TORQUE_ABORT_NM,
            initial_torque_nm + RETREAT_ALLOWED_TORQUE_INCREASE_NM,
        ),
    )
    target_fingertip = initial_fingertip.copy()
    target_fingertip[2] += distance_m

    # The first zero-displacement target immediately overrides any remaining
    # downward policy target.  The following tick starts the fixed +Z retreat.
    hold_sent = client.command_fingertip_pose(
        initial_fingertip,
        current_api_pose=initial_state.api_pose_base,
        command_buffer_count=initial_state.command_buffer_count,
    )
    if not hold_sent:
        raise XArmError("could not immediately replace the last policy target")

    started = time.monotonic()
    next_tick = started
    step = 0
    maximum_force_n = 0.0
    maximum_torque_nm = 0.0
    maximum_command_buffer_count = initial_state.command_buffer_count
    final_state = initial_state
    completed = False
    while time.monotonic() - started < timeout_s:
        next_tick += period
        state = client.read_state(read_gripper=False)
        final_state = state
        force_norm_n = float(np.linalg.norm(state.wrist_wrench[:3]))
        torque_norm_nm = float(np.linalg.norm(state.wrist_wrench[3:]))
        maximum_force_n = max(maximum_force_n, force_norm_n)
        maximum_torque_nm = max(maximum_torque_nm, torque_norm_nm)
        maximum_command_buffer_count = max(
            maximum_command_buffer_count,
            state.command_buffer_count,
        )
        if state.controller_mode != 7:
            raise XArmError(
                f"controller left mode 7 during retreat: mode={state.controller_mode}"
            )
        if state.controller_state not in (0, 1, 2, 5):
            raise XArmError(
                "controller entered an invalid state during retreat: "
                f"state={state.controller_state}"
            )
        if state.error_code != 0 or state.warning_code != 0:
            raise XArmError(
                "controller error/warning during retreat: "
                f"{state.error_code}/{state.warning_code}"
            )
        if force_norm_n > force_abort_n:
            raise XArmError(
                "retreat force increased beyond its loaded-start allowance: "
                f"force={force_norm_n:.3f} N, abort={force_abort_n:.3f} N"
            )
        if torque_norm_nm > torque_abort_nm:
            raise XArmError(
                "retreat torque increased beyond its loaded-start allowance: "
                f"torque={torque_norm_nm:.3f} Nm, abort={torque_abort_nm:.3f} Nm"
            )
        current_fingertip = compose_pose_wxyz(
            state.api_pose_base,
            config.calibration.policy_from_api_pose,
        )
        actual_retreat_m = float(current_fingertip[2] - initial_fingertip[2])
        command_target = current_fingertip.copy()
        command_target[2] = min(
            target_fingertip[2],
            current_fingertip[2] + config.safety.max_translation_step_m[2],
        )
        row = {
            "mode": "active_admittance_retreat",
            "step": step,
            "elapsed_s": time.monotonic() - started,
            "command_sent": None,
            "actual_retreat_m": actual_retreat_m,
            "target_fingertip_pose_base": command_target.tolist(),
            "final_retreat_pose_base": target_fingertip.tolist(),
            "force_norm_n": force_norm_n,
            "torque_norm_nm": torque_norm_nm,
            **_state_dict(state),
        }
        if actual_retreat_m >= distance_m - RETREAT_POSITION_TOLERANCE_M:
            completed = True
            _append_jsonl(output, row)
            break
        row["command_sent"] = client.command_fingertip_pose(
            command_target,
            current_api_pose=state.api_pose_base,
            command_buffer_count=state.command_buffer_count,
        )
        _append_jsonl(output, row)
        step += 1
        remaining = next_tick - time.monotonic()
        if remaining > 0.0:
            time.sleep(remaining)

    final_fingertip = compose_pose_wxyz(
        final_state.api_pose_base,
        config.calibration.policy_from_api_pose,
    )
    actual_retreat_m = float(final_fingertip[2] - initial_fingertip[2])
    result = {
        "completed": completed,
        "requested_retreat_mm": distance_m * 1.0e3,
        "actual_retreat_mm": actual_retreat_m * 1.0e3,
        "elapsed_s": time.monotonic() - started,
        "steps": step,
        "maximum_force_n": maximum_force_n,
        "maximum_torque_nm": maximum_torque_nm,
        "maximum_command_buffer_count": maximum_command_buffer_count,
        "initial_force_n": initial_force_n,
        "initial_torque_nm": initial_torque_nm,
        "force_abort_n": force_abort_n,
        "torque_abort_nm": torque_abort_nm,
        "final_state": _state_dict(final_state),
    }
    _append_jsonl(output, {"mode": "active_admittance_retreat_summary", **result})
    if not completed:
        raise XArmError(
            "active-admittance retreat did not reach its target: "
            f"actual={actual_retreat_m * 1.0e3:.3f} mm, "
            f"requested={distance_m * 1.0e3:.3f} mm"
        )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--duration-s", type=float, default=1.0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--config-sha256")
    parser.add_argument("--acknowledge-contact-stage")
    parser.add_argument("--start-offset-x-mm", type=float, default=0.0)
    parser.add_argument("--start-offset-y-mm", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.5 <= args.duration_s <= 10.0:
        raise ValueError("--duration-s must be within [0.5, 10.0]")
    loaded = load_deployment_config(args.config)
    config = _contact_stage_config(loaded)
    if args.execute:
        if args.config_sha256 != loaded.sha256:
            raise ValueError(f"execute requires --config-sha256 {loaded.sha256}")
        if args.acknowledge_contact_stage != "INSERTJOCO_POLICY_CONTACT_STAGE":
            raise ValueError(
                "execute requires --acknowledge-contact-stage "
                "INSERTJOCO_POLICY_CONTACT_STAGE"
            )

    output = Path(args.output).expanduser().resolve()
    client = XArmClient(config)
    policy_error: Exception | None = None
    retreat_error: Exception | None = None
    retreat_result: dict[str, Any] | None = None
    try:
        client.enable_ft_sampling()
        report = contact_stage_preflight(
            client,
            config,
            expected_start_offset_xy_m=(
                args.start_offset_x_mm * 1.0e-3,
                args.start_offset_y_mm * 1.0e-3,
            ),
        )
        print(
            json.dumps(
                {
                    "executed": bool(args.execute),
                    "config_sha256": loaded.sha256,
                    "duration_s": args.duration_s,
                    **report,
                },
                sort_keys=True,
            )
        )
        if not report["valid"]:
            raise XArmError(
                "contact-stage preflight failed: " + "; ".join(report["errors"])
            )
        if args.execute:
            try:
                _run_policy(
                    client,
                    config,
                    mode="execute",
                    duration_s=args.duration_s,
                    output=output,
                    stop_on_exit=False,
                )
            except Exception as exc:
                policy_error = exc
            if client.motion_prepared or client.admittance_prepared:
                try:
                    retreat_result = execute_direct_retreat(client, config)
                    _append_jsonl(
                        output,
                        {"mode": "direct_mode0_retreat_summary", **retreat_result},
                    )
                except Exception as exc:
                    retreat_error = exc
            else:
                retreat_error = XArmError(
                    "policy exited without an active controller for automatic retreat"
                )
    finally:
        if client.motion_prepared or client.admittance_prepared:
            with suppress(Exception):
                client.stop()
        client.close()

    print(
        json.dumps(
            {
                "policy_error": None if policy_error is None else str(policy_error),
                "retreat_error": None if retreat_error is None else str(retreat_error),
                "retreat": retreat_result,
            },
            sort_keys=True,
        )
    )
    if retreat_error is not None:
        if policy_error is not None:
            raise XArmError(
                f"policy failed ({policy_error}); automatic retreat also failed "
                f"({retreat_error})"
            ) from policy_error
        raise retreat_error
    if policy_error is not None:
        raise policy_error


if __name__ == "__main__":
    main()
