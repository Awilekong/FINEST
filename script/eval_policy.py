#!/usr/bin/env python3
"""Evaluate any compatible policy through the shared InsertJoco pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.config import validate_eval
from benchmark.console import console
from benchmark.logging import configure_logging
from benchmark.terminal import EvaluationTerminal
from finest_runtime import output_root


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
    )
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--seed-start", type=int)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--video-policy",
        choices=("all", "failures", "successes", "every_n", "none"),
    )
    parser.add_argument("--port", type=int)
    parser.add_argument(
        "--imitation-action-mode",
        choices=("direct", "rl_clamp_workspace"),
    )
    parser.add_argument(
        "--check-server",
        action="store_true",
        help="Wait for the policy service, verify its handshake and ping, then exit.",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from omegaconf import OmegaConf

    from envs.rl.common.profile import compose_profile

    profile, source = compose_profile(args.config, expected_mode="eval")
    if source.get("environment") is None:
        _, environment_source = compose_profile(
            args.config.parent / "environment.yaml",
            expected_mode="environment",
        )
        source = OmegaConf.merge(
            OmegaConf.create(OmegaConf.to_container(environment_source, resolve=False)),
            OmegaConf.create(OmegaConf.to_container(source, resolve=False)),
        )
    resolved = OmegaConf.to_container(source, resolve=True)
    if not isinstance(resolved, dict):
        raise TypeError("Task evaluation profile did not resolve to a mapping")
    environment = resolved.get("environment")
    policy_endpoint = resolved.get("policy_endpoint")
    evaluation = resolved.get("policy_evaluation")
    if not all(
        isinstance(value, dict) for value in (environment, policy_endpoint, evaluation)
    ):
        raise ValueError(
            "Task eval profile must define environment, policy_endpoint, "
            "and policy_evaluation"
        )
    environment = dict(environment)
    environment["task_mode"] = str(resolved.get("task_mode") or "")
    task_mode = environment.pop("task_mode")
    if profile.backend_name == "mjlab":
        from envs.rl.mjlab.config import canonical_environment

        environment = canonical_environment(environment)
    environment["task_mode"] = task_mode
    evaluation = dict(evaluation)
    if evaluation.get("output_dir") in {
        "eval_result",
        str(output_root() / "evaluation"),
    }:
        evaluation["output_dir"] = str(
            output_root()
            / "evaluation"
            / profile.task_id
            / profile.backend_name
            / profile.profile
            / environment["task_mode"]
        )
    config = {
        "policy_endpoint": policy_endpoint,
        "benchmark": {
            "backend": profile.backend_id.value,
            "device": evaluation.pop("device"),
            "profile": f"{profile.backend_name}/{profile.profile}",
            "environment_config": environment,
            "camera_keys": evaluation.pop("camera_keys"),
            "imitation_action_mode": args.imitation_action_mode or "direct",
        },
        "evaluation": evaluation,
        "grasp_planning": resolved.get("grasp_planning", {}),
    }
    endpoint = policy_endpoint
    if args.seed_start is not None:
        config["evaluation"]["seed_start"] = args.seed_start
    if args.episodes is not None:
        config["evaluation"]["episodes"] = args.episodes
    if args.max_steps is not None:
        config["evaluation"]["max_steps"] = args.max_steps
    if args.output_dir is not None:
        config["evaluation"]["output_dir"] = str(args.output_dir)
    if args.video_policy is not None:
        config["evaluation"]["video_policy"] = args.video_policy
        config["evaluation"]["save_videos"] = args.video_policy != "none"
    if args.port is not None:
        config["policy_endpoint"]["port"] = args.port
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
            request_timeout_s=float(endpoint["request_timeout_s"]),
            inference_timeout_s=float(endpoint["inference_timeout_s"]),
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
