#!/usr/bin/env python3
"""Evaluate any compatible policy through the shared InsertJoco pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.config import load_config, validate_eval
from benchmark.console import console
from benchmark.logging import configure_logging
from benchmark.terminal import EvaluationTerminal


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("task_config/benchmark/eval.yaml"),
    )
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--task-id")
    parser.add_argument("--backend", choices=("cpu_sb3", "mjlab"))
    parser.add_argument("--device")
    parser.add_argument(
        "--task-mode",
        choices=("insert_only", "grasp_then_insert"),
    )
    parser.add_argument("--environment-config-path", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed-start", type=int)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument(
        "--video-policy",
        choices=("all", "failures", "successes", "every_n", "none"),
    )
    parser.add_argument("--video-every-n", type=int)
    parser.add_argument("--no-videos", action="store_true")
    parser.add_argument(
        "--action-execution",
        choices=(
            "sequential_non_overlapping",
            "receding_horizon",
            "temporal_ensemble",
        ),
    )
    parser.add_argument("--execution-horizon", type=int)
    parser.add_argument(
        "--check-server",
        action="store_true",
        help="Wait for the policy service, verify its handshake and ping, then exit.",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    endpoint = config.get("policy_endpoint") or config.get("server")
    if not isinstance(endpoint, dict):
        parser.error("Configuration must define policy_endpoint")
    if args.host is not None:
        endpoint["host"] = args.host
    if args.port is not None:
        endpoint["port"] = args.port
    if args.task_id is not None:
        config["benchmark"]["task_id"] = args.task_id
    if args.backend is not None:
        config["benchmark"]["backend"] = args.backend
    if args.device is not None:
        config["benchmark"]["device"] = args.device
    if args.task_mode is not None:
        config["evaluation"]["task_mode"] = args.task_mode
    if args.environment_config_path is not None:
        config["benchmark"]["environment_config"] = None
        config["benchmark"]["environment_config_path"] = str(
            args.environment_config_path
        )
    if args.output_dir is not None:
        config["evaluation"]["output_dir"] = str(args.output_dir)
    if args.seed_start is not None:
        config["evaluation"]["seed_start"] = args.seed_start
    if args.episodes is not None:
        config["evaluation"]["episodes"] = args.episodes
    if args.max_steps is not None:
        config["evaluation"]["max_steps"] = args.max_steps
    if args.video_policy is not None:
        config["evaluation"]["video_policy"] = args.video_policy
    if args.video_every_n is not None:
        config["evaluation"]["video_every_n"] = args.video_every_n
    if args.no_videos:
        config["evaluation"]["save_videos"] = False
    if args.action_execution is not None:
        config["evaluation"].setdefault("action_execution", {})[
            "strategy"
        ] = args.action_execution
    if args.execution_horizon is not None:
        config["evaluation"].setdefault("action_execution", {})[
            "execution_horizon"
        ] = args.execution_horizon
    if args.resume:
        config["evaluation"]["resume"] = True
    validate_eval(config)
    if args.validate_config:
        console.print("InsertJoco evaluation configuration is valid", style="success")
        return
    if args.check_server:
        from benchmark.protocol import WebSocketPolicyClient

        client = WebSocketPolicyClient(
            endpoint["host"],
            int(endpoint["port"]),
            connect_timeout_s=float(endpoint["connect_timeout_s"]),
        )
        try:
            transport = client.ping()
            EvaluationTerminal()(
                "policy_server_ready",
                {
                    "endpoint": client.uri,
                    "round_trip_ms": transport["round_trip_ms"],
                    "metadata_version": client.metadata["metadata_version"],
                },
            )
        finally:
            client.close()
        return
    from benchmark.evaluation import evaluate_policy

    evaluate_policy(config, event_callback=EvaluationTerminal())


if __name__ == "__main__":
    main()
