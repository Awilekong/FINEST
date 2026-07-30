"""Run reset, wrist recording, policy execution, and direct retreat as one trial."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TextIO

from sim2real.config import load_deployment_config


RESET_ACKNOWLEDGEMENT = "INSERTJOCO_POLICY_START"
CONTACT_ACKNOWLEDGEMENT = "INSERTJOCO_POLICY_CONTACT_STAGE"
FAST_RESET_ROUTE_SPEED_MM_S = 20.0
FAST_RESET_DESCENT_SPEED_MM_S = 10.0
EXPECTED_STOP_FRAGMENTS = (
    "force stop threshold exceeded",
    "torque stop threshold exceeded",
)


def _run_tee(command: list[str], *, cwd: Path, output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=_python_environment(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            stream.write(line)
            stream.flush()
        return process.wait()


def _python_environment(repo_root: Path) -> dict[str, str]:
    environment = os.environ.copy()
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        str(repo_root) if not existing else str(repo_root) + os.pathsep + existing
    )
    return environment


def _wait_for_camera(
    process: subprocess.Popen[str],
    ready_file: Path,
    *,
    timeout_s: float,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if ready_file.is_file():
            return
        returncode = process.poll()
        if returncode is not None:
            raise RuntimeError(
                f"wrist recorder exited before becoming ready: {returncode}"
            )
        time.sleep(0.05)
    raise TimeoutError(f"wrist recorder did not become ready within {timeout_s}s")


def _stop_recorder(process: subprocess.Popen[str] | None) -> int | None:
    if process is None:
        return None
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
    try:
        return process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        process.terminate()
    try:
        return process.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        process.kill()
        return process.wait(timeout=3.0)


def _read_retreat_summary(path: Path) -> dict | None:
    if not path.is_file():
        return None
    summary = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("mode") == "direct_mode0_retreat_summary":
            summary = row
    return summary


def _read_policy_error(path: Path) -> str | None:
    if not path.is_file():
        return None
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "policy_error" in value:
            error = value["policy_error"]
            return None if error is None else str(error)
    return None


def _is_expected_policy_stop(error: str | None) -> bool:
    return error is not None and any(
        fragment in error for fragment in EXPECTED_STOP_FRAGMENTS
    )


def _write_summary(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="sim2real/configs/xarm7_lab_model120.yaml",
    )
    parser.add_argument("--policy-duration-s", type=float, default=10.0)
    parser.add_argument("--camera-max-duration-s", type=float, default=30.0)
    parser.add_argument("--camera-ready-timeout-s", type=float, default=10.0)
    parser.add_argument("--output-root", default="logs/sim2real")
    parser.add_argument("--start-offset-x-mm", type=float, default=0.0)
    parser.add_argument("--start-offset-y-mm", type=float, default=0.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0.5 <= args.policy_duration_s <= 10.0:
        raise ValueError("--policy-duration-s must be within [0.5, 10.0]")
    if not 5.0 <= args.camera_max_duration_s <= 60.0:
        raise ValueError("--camera-max-duration-s must be within [5, 60]")
    repo_root = Path(__file__).resolve().parents[2]
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = repo_root / config_path
    loaded = load_deployment_config(config_path)
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = repo_root / output_root
    trial_id = datetime.now().strftime("full_trial_%Y%m%d_%H%M%S")
    trial_dir = output_root / trial_id
    trial_dir.mkdir(parents=True, exist_ok=False)

    reset_output = trial_dir / "reset.json"
    reset_stdout = trial_dir / "reset.stdout.log"
    policy_output = trial_dir / "policy.jsonl"
    policy_stdout = trial_dir / "policy.stdout.log"
    camera_output_dir = trial_dir / "cameras"
    camera_stdout = trial_dir / "cameras.stdout.log"
    camera_ready = trial_dir / "cameras.ready.json"
    summary_output = trial_dir / "summary.json"

    python = sys.executable
    reset_command = [
        python,
        "-m",
        "script.sim2real.position_xarm_for_policy",
        "--config",
        str(config_path),
        "--output",
        str(reset_output),
        "--execute",
        "--config-sha256",
        loaded.sha256,
        "--acknowledge-policy-start",
        RESET_ACKNOWLEDGEMENT,
        "--start-offset-x-mm",
        str(args.start_offset_x_mm),
        "--start-offset-y-mm",
        str(args.start_offset_y_mm),
        "--route-speed-mm-s",
        str(FAST_RESET_ROUTE_SPEED_MM_S),
        "--descent-speed-mm-s",
        str(FAST_RESET_DESCENT_SPEED_MM_S),
    ]
    camera_command = [
        python,
        "-m",
        "script.sim2real.record_realsense_triplet",
        "--output-dir",
        str(camera_output_dir),
        "--duration-s",
        str(args.camera_max_duration_s),
        "--ready-file",
        str(camera_ready),
    ]
    policy_command = [
        python,
        "-m",
        "script.sim2real.commission_xarm_policy_contact",
        "--config",
        str(config_path),
        "--duration-s",
        str(args.policy_duration_s),
        "--output",
        str(policy_output),
        "--execute",
        "--config-sha256",
        loaded.sha256,
        "--acknowledge-contact-stage",
        CONTACT_ACKNOWLEDGEMENT,
        "--start-offset-x-mm",
        str(args.start_offset_x_mm),
        "--start-offset-y-mm",
        str(args.start_offset_y_mm),
    ]

    print(
        json.dumps(
            {
                "message": "Starting fast reset, three-camera recording, policy, and 100 mm retreat",
                "config_sha256": loaded.sha256,
                "trial_dir": str(trial_dir),
                "start_offset_xy_mm": [
                    args.start_offset_x_mm,
                    args.start_offset_y_mm,
                ],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    reset_returncode = _run_tee(
        reset_command,
        cwd=repo_root,
        output=reset_stdout,
    )
    if reset_returncode != 0:
        summary = {
            "completed": False,
            "phase": "reset",
            "reset_returncode": reset_returncode,
            "trial_dir": str(trial_dir),
        }
        _write_summary(summary_output, summary)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return reset_returncode

    camera_process: subprocess.Popen[str] | None = None
    camera_stream: TextIO | None = None
    policy_returncode: int | None = None
    camera_returncode: int | None = None
    workflow_error: str | None = None
    try:
        camera_stream = camera_stdout.open("w", encoding="utf-8")
        camera_process = subprocess.Popen(
            camera_command,
            cwd=repo_root,
            env=_python_environment(repo_root),
            stdout=camera_stream,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        _wait_for_camera(
            camera_process,
            camera_ready,
            timeout_s=args.camera_ready_timeout_s,
        )
        print("All three cameras ready; starting complete policy.", flush=True)
        policy_returncode = _run_tee(
            policy_command,
            cwd=repo_root,
            output=policy_stdout,
        )
    except Exception as exc:
        workflow_error = str(exc)
    finally:
        camera_returncode = _stop_recorder(camera_process)
        if camera_stream is not None:
            camera_stream.close()

    retreat = _read_retreat_summary(policy_output)
    policy_error = _read_policy_error(policy_stdout)
    expected_policy_stop = _is_expected_policy_stop(policy_error)
    retreat_completed = bool(retreat and retreat.get("executed"))
    completed = bool(
        retreat_completed
        and workflow_error is None
        and camera_returncode == 0
        and (policy_returncode == 0 or expected_policy_stop)
    )
    summary = {
        "completed": completed,
        "config_sha256": loaded.sha256,
        "start_offset_xy_mm": [
            args.start_offset_x_mm,
            args.start_offset_y_mm,
        ],
        "trial_dir": str(trial_dir),
        "reset_returncode": reset_returncode,
        "policy_returncode": policy_returncode,
        "policy_error": policy_error,
        "workflow_error": workflow_error,
        "expected_policy_stop": expected_policy_stop,
        "camera_returncode": camera_returncode,
        "videos": {
            role: str(camera_output_dir / f"{role}.avi")
            for role in ("robot_left", "robot_right", "wrist")
        },
        "camera_report": str(camera_output_dir / "cameras.json"),
        "reset_route_speed_mm_s": FAST_RESET_ROUTE_SPEED_MM_S,
        "reset_descent_speed_mm_s": FAST_RESET_DESCENT_SPEED_MM_S,
        "policy_log": str(policy_output),
        "retreat": retreat,
    }
    _write_summary(summary_output, summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0 if completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
