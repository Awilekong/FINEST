"""Run InsertJoco read-only, shadow, or explicitly armed xArm deployment loops."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

from sim2real.action import ActionLimits, ActionPostprocessor
from sim2real.config import DeploymentConfig, load_deployment_config
from sim2real.contact import ContactDecision, ContactRecoverySupervisor
from sim2real.contract import INSERTION_DEPLOYMENT_CONTRACT
from sim2real.observation import ObservationBuilder
from sim2real.transforms import compose_pose_wxyz
from sim2real.wrench import WrenchProcessor
from sim2real.xarm import XArmClient, XArmError, XArmState


def _state_dict(state: XArmState) -> dict[str, Any]:
    return {
        "timestamp_s": state.timestamp_s,
        "api_pose_base": state.api_pose_base.tolist(),
        "joint_position_rad": state.joint_position_rad.tolist(),
        "wrist_wrench": state.wrist_wrench.tolist(),
        "gripper_position_mm": state.gripper_position_mm,
        "controller_state": state.controller_state,
        "controller_mode": state.controller_mode,
        "error_code": state.error_code,
        "warning_code": state.warning_code,
        "command_buffer_count": state.command_buffer_count,
    }


def _append_jsonl(path: Path | None, row: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True) + "\n")


def _wait_until(deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining > 0.0:
        time.sleep(remaining)


def _verify_artifact(config: DeploymentConfig) -> None:
    if not config.policy_artifact.is_file():
        raise FileNotFoundError(
            f"policy artifact does not exist: {config.policy_artifact}"
        )
    digest = hashlib.sha256()
    with config.policy_artifact.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != config.expected_artifact_sha256:
        raise ValueError(
            "policy artifact SHA256 mismatch: "
            f"expected {config.expected_artifact_sha256}, got {actual}"
        )


def _policy_action(module: Any, observation: np.ndarray, torch_module: Any):
    if torch_module is None:
        return module(observation)
    with torch_module.inference_mode():
        return (
            module(torch_module.from_numpy(observation).unsqueeze(0))
            .squeeze(0)
            .cpu()
            .numpy()
        )


def _warmup_policy(module: Any, torch_module: Any) -> None:
    """Pay one-time runtime costs without advancing recurrent policy state."""
    module.reset()
    dummy = np.zeros((INSERTION_DEPLOYMENT_CONTRACT.observation_dim,), dtype=np.float32)
    _policy_action(module, dummy, torch_module)
    module.reset()


def _contact_dict(decision: ContactDecision) -> dict[str, Any]:
    return {
        "mode": decision.mode.value,
        "compressive_force_n": decision.compressive_force_n,
        "signed_axial_force_n": decision.signed_axial_force_n,
        "lateral_force_norm_n": decision.lateral_force_norm_n,
        "requested_inward_step_m": decision.requested_inward_step_m,
        "inward_motion_blocked": decision.inward_motion_blocked,
        "unloading": decision.unloading,
        "entered_recovery": decision.entered_recovery,
        "exited_recovery": decision.exited_recovery,
        "recovery_step": decision.recovery_step,
        "emergency_reason": decision.emergency_reason,
    }


def _enforce_wrench_stops(
    config: DeploymentConfig,
    *,
    raw_wrench: np.ndarray,
    processed_wrench: np.ndarray,
) -> tuple[float, float, float, float]:
    raw_force_norm = float(np.linalg.norm(raw_wrench[:3]))
    raw_torque_norm = float(np.linalg.norm(raw_wrench[3:]))
    force_norm = float(np.linalg.norm(processed_wrench[:3]))
    torque_norm = float(np.linalg.norm(processed_wrench[3:]))
    if raw_force_norm > config.safety.stop_raw_force_norm_n:
        raise XArmError(
            f"raw force stop threshold exceeded: {raw_force_norm:.3f} N"
        )
    if raw_torque_norm > config.safety.stop_raw_torque_norm_nm:
        raise XArmError(
            f"raw torque stop threshold exceeded: {raw_torque_norm:.3f} Nm"
        )
    if force_norm > config.safety.stop_force_norm_n:
        raise XArmError(
            f"processed force stop threshold exceeded: {force_norm:.3f} N"
        )
    if torque_norm > config.safety.stop_torque_norm_nm:
        raise XArmError(
            f"processed torque stop threshold exceeded: {torque_norm:.3f} Nm"
        )
    return raw_force_norm, raw_torque_norm, force_norm, torque_norm


def _read_only(
    client: XArmClient,
    *,
    samples: int,
    output: Path | None,
) -> None:
    identity_errors = client.identity_errors()
    if identity_errors:
        raise XArmError("robot identity check failed: " + "; ".join(identity_errors))
    period = 1.0 / INSERTION_DEPLOYMENT_CONTRACT.control_rate_hz
    for index in range(samples):
        started = time.monotonic()
        state = client.read_state()
        row = {"mode": "read_only", "sample": index, **_state_dict(state)}
        print(json.dumps(row, sort_keys=True))
        _append_jsonl(output, row)
        _wait_until(started + period)


def _run_policy(
    client: XArmClient,
    config: DeploymentConfig,
    *,
    mode: str,
    duration_s: float,
    output: Path | None,
    stop_on_exit: bool = True,
) -> None:
    """Run the policy loop, optionally leaving an armed client to a safe caller.

    ``stop_on_exit=False`` is reserved for commissioning wrappers that must
    replace the last policy target with an upward Mode-7 retreat before force
    control is disabled.  Such callers remain responsible for always invoking
    :meth:`XArmClient.stop`, including after policy-loop exceptions.
    """
    _verify_artifact(config)
    if config.policy_artifact.suffix == ".npz":
        from sim2real.numpy_policy import load_numpy_policy

        module = load_numpy_policy(config.policy_artifact)
        metadata = module.metadata
        torch = None
    else:
        import torch

        from sim2real.policy_artifact import load_policy_artifact

        torch.set_num_threads(config.torch_num_threads)
        torch.set_num_interop_threads(1)
        module, metadata = load_policy_artifact(config.policy_artifact)
    if metadata.get("contract_id") != INSERTION_DEPLOYMENT_CONTRACT.contract_id:
        raise ValueError("policy artifact contract does not match the runtime")
    if float(metadata.get("control_rate_hz", -1.0)) != 50.0:
        raise ValueError("policy artifact control rate does not match the runtime")
    _warmup_policy(module, torch)
    identity_errors = client.identity_errors()
    if identity_errors:
        raise XArmError("robot identity check failed: " + "; ".join(identity_errors))
    ft_status = client.read_ft_sensor_status()
    if not ft_status.started or ft_status.error_code != 0:
        raise XArmError(
            "policy runtime requires valid F/T sampling: "
            f"started={ft_status.started}, error={ft_status.error_code}"
        )

    wrench = WrenchProcessor(config.wrench)
    period = 1.0 / INSERTION_DEPLOYMENT_CONTRACT.control_rate_hz
    for _ in range(config.wrench.tare_samples):
        started = time.monotonic()
        state = client.read_state(read_gripper=False)
        wrench.process(state.wrist_wrench)
        _wait_until(started + period)

    builder = ObservationBuilder(
        socket_position_base_m=config.calibration.socket_position_base_m,
        policy_from_api_pose=config.calibration.policy_from_api_pose,
    )
    postprocessor = ActionPostprocessor(
        ActionLimits(
            max_translation_step_m=config.safety.max_translation_step_m,
            max_yaw_step_rad=config.safety.max_yaw_step_rad,
            max_initial_down_tilt_rad=config.safety.max_initial_down_tilt_rad,
        )
    )
    contact_supervisor = ContactRecoverySupervisor(config.contact_recovery)
    observation_rng = np.random.default_rng(config.observation_noise.seed)
    socket_noise_std = np.asarray(
        config.observation_noise.socket_position_step_std_m,
        dtype=np.float64,
    )
    initial_state = client.read_state(read_gripper=False)
    initial_fingertip = compose_pose_wxyz(
        initial_state.api_pose_base, config.calibration.policy_from_api_pose
    )
    postprocessor.reset(initial_fingertip)
    module.reset()
    if mode == "execute":
        client.prepare_motion()

    controller_backend = (
        f"native_admittance_mode{config.native_admittance.controller_mode}_position"
        if config.native_admittance.enabled
        else "servo_cartesian_mode1"
    )

    started_run = time.monotonic()
    next_tick = started_run
    step = 0
    try:
        while time.monotonic() - started_run < duration_s:
            next_tick += period
            state = client.read_state(read_gripper=False)
            wrench_sample = wrench.process(state.wrist_wrench)
            (
                raw_force_norm,
                raw_torque_norm,
                force_norm,
                torque_norm,
            ) = _enforce_wrench_stops(
                config,
                raw_wrench=wrench_sample.raw,
                processed_wrench=wrench_sample.processed,
            )
            socket_noise = observation_rng.normal(0.0, socket_noise_std)
            observation = builder.build(
                api_pose_base=state.api_pose_base,
                timestamp_s=state.timestamp_s,
                processed_wrench=wrench_sample.processed,
                previous_applied_action=postprocessor.previous_applied_action,
                socket_position_noise_m=socket_noise,
            )
            raw_action = _policy_action(module, observation.observation, torch)
            action = postprocessor.process(raw_action, observation.fingertip_pose_base)
            desired_translation = (
                action.target_pose_base[:3] - observation.fingertip_pose_base[:3]
            )
            contact = contact_supervisor.step(
                desired_translation,
                wrench_sample.processed,
            )
            if contact.emergency_reason is not None:
                raise XArmError(contact.emergency_reason)
            guarded_target = action.target_pose_base.copy()
            guarded_target[:3] = (
                observation.fingertip_pose_base[:3] + contact.translation_m
            )
            guarded_effective_action = action.effective_action.copy()
            guarded_effective_action[:3] = contact.translation_m / np.asarray(
                INSERTION_DEPLOYMENT_CONTRACT.position_step_m
            )
            relative_target = guarded_target[:3] - np.asarray(
                config.calibration.socket_position_base_m
            )
            policy_bound = np.asarray(
                INSERTION_DEPLOYMENT_CONTRACT.policy_workspace_half_extent_m
            )
            if np.any(np.abs(relative_target) > policy_bound):
                raise XArmError(
                    "policy target left the trained socket-relative workspace"
                )
            command_sent: bool | None = None
            if mode == "execute":
                command_sent = client.command_fingertip_pose(
                    guarded_target,
                    current_api_pose=state.api_pose_base,
                    command_buffer_count=state.command_buffer_count,
                )
            row = {
                "mode": mode,
                "controller_backend": controller_backend,
                "command_sent": command_sent,
                "step": step,
                "elapsed_s": time.monotonic() - started_run,
                **_state_dict(state),
                "observation": observation.observation.tolist(),
                "processed_wrench": wrench_sample.processed.tolist(),
                "raw_force_norm_n": raw_force_norm,
                "raw_torque_norm_nm": raw_torque_norm,
                "socket_position_noise_m": socket_noise.tolist(),
                "raw_action": action.raw_action.tolist(),
                "filtered_action": action.filtered_action.tolist(),
                "effective_action": action.effective_action.tolist(),
                "guarded_effective_action": guarded_effective_action.tolist(),
                "policy_target_fingertip_pose_base": action.target_pose_base.tolist(),
                "target_fingertip_pose_base": guarded_target.tolist(),
                "translation_was_limited": action.translation_was_limited,
                "yaw_was_limited": action.yaw_was_limited,
                "contact_recovery": _contact_dict(contact),
            }
            _append_jsonl(output, row)
            if step % 25 == 0:
                print(
                    json.dumps(
                        {
                            "mode": mode,
                            "controller_backend": controller_backend,
                            "command_sent": command_sent,
                            "step": step,
                            "force_norm_n": force_norm,
                            "torque_norm_nm": torque_norm,
                            "position_rel_socket_m": (
                                observation.observation[:3].tolist()
                            ),
                            "raw_action": action.raw_action.tolist(),
                            "effective_action": action.effective_action.tolist(),
                            "guarded_effective_action": (
                                guarded_effective_action.tolist()
                            ),
                            "contact_recovery": _contact_dict(contact),
                        },
                        sort_keys=True,
                    )
                )
            step += 1
            # A single host scheduling stall must not turn into a controller
            # stop. Drop the missed wall-clock slot and resume from now; the
            # robot still receives only the newest online target and Mode 7
            # keeps an empty command queue.
            if time.monotonic() > next_tick + period:
                next_tick = time.monotonic()
            _wait_until(next_tick)
    finally:
        if mode == "execute" and stop_on_exit:
            with suppress(Exception):
                client.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--mode", choices=("read-only", "shadow", "execute"), required=True
    )
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--duration-s", type=float, default=10.0)
    parser.add_argument("--output")
    parser.add_argument("--config-sha256")
    parser.add_argument("--enable-motion", action="store_true")
    parser.add_argument("--acknowledge-policy-contact")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_deployment_config(args.config)
    if args.samples < 1 or args.duration_s <= 0.0:
        raise ValueError("samples and duration must be positive")
    mode = args.mode.replace("-", "_")
    if mode == "execute":
        if not args.enable_motion:
            raise ValueError("execute mode requires --enable-motion")
        if args.acknowledge_policy_contact != "INSERTJOCO_CONTACT":
            raise ValueError(
                "execute mode requires --acknowledge-policy-contact INSERTJOCO_CONTACT"
            )
        if args.config_sha256 != config.sha256:
            raise ValueError(f"execute mode requires --config-sha256 {config.sha256}")
    output = None if args.output is None else Path(args.output).expanduser().resolve()
    client = XArmClient(config)
    try:
        if mode == "read_only":
            _read_only(client, samples=args.samples, output=output)
        else:
            _run_policy(
                client,
                config,
                mode=mode,
                duration_s=args.duration_s,
                output=output,
            )
    finally:
        client.close()


if __name__ == "__main__":
    main()
