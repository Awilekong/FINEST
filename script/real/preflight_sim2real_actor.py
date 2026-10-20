"""Offline integrity and CPU-latency preflight for a Sim2Real actor bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from envs.deployment.sim2real_insert.runtime import (
    RobotState,
    Sim2RealController,
    configure_deployment_cpu,
    load_deployment_actor,
)
from envs.tasks.sim2real_insert.contract import SIM2REAL_INSERT_CONTRACT_V1 as CONTRACT


class _SyntheticClock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value

    def sleep(self, duration_s: float) -> None:
        self.value += max(0.0, float(duration_s))


class _SyntheticRobot:
    version = "offline"

    def __init__(self, clock: _SyntheticClock) -> None:
        self.clock = clock
        self.pose = np.array([0.0, 0.0, 0.07, 0.0, 1.0, 0.0, 0.0])
        self.commands: list[np.ndarray] = []
        self.holds = 0

    def get_state(self) -> RobotState:
        return RobotState(
            tcp_pose=self.pose.copy(),
            tcp_velocity=np.zeros(6),
            tcp_local_wrench=np.zeros(6),
            received_monotonic_s=self.clock(),
        )

    def send_target_pose(self, pose_wxyz: np.ndarray) -> None:
        self.commands.append(np.asarray(pose_wxyz, dtype=np.float64).copy())
        self.pose = self.commands[-1].copy()

    def hold_current_pose(self) -> None:
        self.holds += 1

    def stop(self) -> None:
        pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--actor", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=("circle", "square"))
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--max-p99-ms", type=float, default=20.0)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--report", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.iterations < 20:
        raise ValueError("Preflight requires at least 20 measured iterations")
    if not np.isfinite(args.max_p99_ms) or args.max_p99_ms <= 0.0:
        raise ValueError("--max-p99-ms must be finite and positive")
    configure_deployment_cpu(args.torch_threads)
    load_started = time.perf_counter()
    actor, manifest = load_deployment_actor(
        args.actor,
        args.manifest,
        task=args.task,
    )
    load_s = time.perf_counter() - load_started
    observation = torch.zeros(1, CONTRACT.actor_observation_dim)
    actor.reset()
    with torch.inference_mode():
        for _ in range(20):
            actor(observation)
    actor.reset()
    latencies_ms: list[float] = []
    output_finite = True
    with torch.inference_mode():
        for _ in range(args.iterations):
            started = time.perf_counter()
            output = actor(observation)
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
            output_finite &= output.shape == (1, CONTRACT.action_dim) and bool(
                torch.isfinite(output).all()
            )
    actor.reset()
    p99_ms = float(np.percentile(latencies_ms, 99.0))
    with tempfile.TemporaryDirectory(prefix="insertjoco_preflight_") as temp_dir:
        clock = _SyntheticClock()
        robot = _SyntheticRobot(clock)
        controller = Sim2RealController(
            robot=robot,
            actor_path=args.actor,
            manifest_path=args.manifest,
            hole_position_m=np.zeros(3),
            hole_quaternion_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            task=args.task,
            log_path=Path(temp_dir) / "controller.jsonl",
            clock=clock,
            sleeper=clock.sleep,
        )
        controller_result = controller.run(max_cycles=20)
        commands = np.stack(robot.commands) if robot.commands else np.empty((0, 7))
        command_finite = bool(np.isfinite(commands).all())
        controller_passed = (
            controller_result in {"max_cycles", "success"}
            and len(robot.commands) > 0
            and command_finite
            and robot.holds >= 1
        )
    passed = (
        output_finite
        and p99_ms < float(args.max_p99_ms)
        and controller_passed
    )
    report = {
        "passed": passed,
        "task": args.task,
        "actor_sha256": manifest["artifact"]["actor_sha256"],
        "iterations": args.iterations,
        "torch_threads": torch.get_num_threads(),
        "load_s": load_s,
        "latency_ms": {
            "mean": float(np.mean(latencies_ms)),
            "p50": float(np.percentile(latencies_ms, 50.0)),
            "p99": p99_ms,
            "max": float(np.max(latencies_ms)),
            "limit_p99": float(args.max_p99_ms),
        },
        "finite_6d_outputs": output_finite,
        "offline_controller": {
            "passed": controller_passed,
            "result": controller_result,
            "commands": len(robot.commands),
            "finite_commands": command_finite,
            "holds": robot.holds,
        },
    }
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    print(payload, end="")
    if args.report is not None:
        report_path = args.report.expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(payload, encoding="utf-8")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
