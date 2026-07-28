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
) -> None:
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
    identity_errors = client.identity_errors()
    if identity_errors:
        raise XArmError("robot identity check failed: " + "; ".join(identity_errors))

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
    initial_state = client.read_state(read_gripper=False)
    initial_fingertip = compose_pose_wxyz(
        initial_state.api_pose_base, config.calibration.policy_from_api_pose
    )
    postprocessor.reset(initial_fingertip)
    module.reset()
    if mode == "execute":
        client.prepare_motion()

    started_run = time.monotonic()
    next_tick = started_run
    step = 0
    try:
        while time.monotonic() - started_run < duration_s:
            next_tick += period
            state = client.read_state(read_gripper=False)
            wrench_sample = wrench.process(state.wrist_wrench)
            force_norm = float(np.linalg.norm(wrench_sample.processed[:3]))
            torque_norm = float(np.linalg.norm(wrench_sample.processed[3:]))
            if force_norm > config.safety.stop_force_norm_n:
                raise XArmError(
                    f"processed force stop threshold exceeded: {force_norm:.3f} N"
                )
            if torque_norm > config.safety.stop_torque_norm_nm:
                raise XArmError(
                    f"processed torque stop threshold exceeded: {torque_norm:.3f} Nm"
                )
            observation = builder.build(
                api_pose_base=state.api_pose_base,
                timestamp_s=state.timestamp_s,
                processed_wrench=wrench_sample.processed,
                previous_applied_action=postprocessor.previous_applied_action,
            )
            if torch is None:
                raw_action = module(observation.observation)
            else:
                with torch.inference_mode():
                    raw_action = (
                        module(torch.from_numpy(observation.observation).unsqueeze(0))
                        .squeeze(0)
                        .cpu()
                        .numpy()
                    )
            action = postprocessor.process(
                raw_action, observation.fingertip_pose_base
            )
            relative_target = (
                action.target_pose_base[:3]
                - np.asarray(config.calibration.socket_position_base_m)
            )
            policy_bound = np.asarray(
                INSERTION_DEPLOYMENT_CONTRACT.policy_workspace_half_extent_m
            )
            if np.any(np.abs(relative_target) > policy_bound):
                raise XArmError(
                    "policy target left the trained socket-relative workspace"
                )
            if mode == "execute":
                client.command_fingertip_pose(
                    action.target_pose_base,
                    current_api_pose=state.api_pose_base,
                )
            row = {
                "mode": mode,
                "step": step,
                "elapsed_s": time.monotonic() - started_run,
                **_state_dict(state),
                "observation": observation.observation.tolist(),
                "processed_wrench": wrench_sample.processed.tolist(),
                "raw_action": action.raw_action.tolist(),
                "filtered_action": action.filtered_action.tolist(),
                "effective_action": action.effective_action.tolist(),
                "target_fingertip_pose_base": action.target_pose_base.tolist(),
                "translation_was_limited": action.translation_was_limited,
                "yaw_was_limited": action.yaw_was_limited,
            }
            _append_jsonl(output, row)
            if step % 25 == 0:
                print(
                    json.dumps(
                        {
                            "mode": mode,
                            "step": step,
                            "force_norm_n": force_norm,
                            "torque_norm_nm": torque_norm,
                            "position_rel_socket_m": (
                                observation.observation[:3].tolist()
                            ),
                            "raw_action": action.raw_action.tolist(),
                            "effective_action": action.effective_action.tolist(),
                        },
                        sort_keys=True,
                    )
                )
            step += 1
            if time.monotonic() > next_tick + period:
                raise RuntimeError(
                    "50 Hz control loop missed more than one complete period"
                )
            _wait_until(next_tick)
    finally:
        if mode == "execute":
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
                "execute mode requires "
                "--acknowledge-policy-contact INSERTJOCO_CONTACT"
            )
        if args.config_sha256 != config.sha256:
            raise ValueError(
                f"execute mode requires --config-sha256 {config.sha256}"
            )
    output = (
        None if args.output is None else Path(args.output).expanduser().resolve()
    )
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
