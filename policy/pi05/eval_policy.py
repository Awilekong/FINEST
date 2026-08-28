"""InsertJoco π0.5 evaluation client for the shared benchmark harness.

π0.5 keeps its policy server and evaluation client as independent processes
(see serve_policy.py / serve_policy.sh), so unlike the other baselines this
client cannot pull ``environment_config`` from an in-process server. Instead
it resolves ``benchmark.environment_config_path`` (written by data collection
as ``source_params.yaml``) into a concrete ``environment_config`` dict itself,
then hands a schema-complete config to the shared ``benchmark.evaluation``
harness.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from benchmark.common import load_yaml
from benchmark.common import repo_path
from benchmark.config import validate_eval
from benchmark.console import console
from benchmark.logging import configure_logging

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/eval.yaml"
_DEFAULT_REQUEST_TIMEOUT_S = 10.0
_DEFAULT_INFERENCE_TIMEOUT_S = 30.0


def _apply_environment_overrides(
    environment: dict[str, Any],
    overrides: dict[str, Any],
    *,
    path: str = "",
) -> dict[str, Any]:
    """Deep-merge evaluation-only edits onto the collected environment profile.

    Narrowing a randomization range at evaluation time — holding the training
    data fixed and scoring the policy on a subset of what it was trained on —
    is the cheapest way to find out which factor is actually costing success.
    Every key must already exist in the profile: a typo that silently added a
    new key would leave the randomization untouched and quietly invalidate the
    comparison it was written to make.
    """

    merged = dict(environment)
    for key, value in overrides.items():
        where = f"{path}.{key}" if path else key
        if key not in merged:
            raise ValueError(
                f"benchmark.environment_overrides.{where} is not a key of the "
                "collected environment profile; check the spelling against "
                "the source_params.yaml this evaluation resolves"
            )
        current = merged[key]
        if isinstance(value, dict):
            if not isinstance(current, dict):
                raise ValueError(
                    f"benchmark.environment_overrides.{where} is a mapping but "
                    f"the profile holds {type(current).__name__}"
                )
            merged[key] = _apply_environment_overrides(current, value, path=where)
        else:
            console.print(f"environment override: {where} {current!r} -> {value!r}")
            merged[key] = value
    return merged


def _resolve_config(config_path: Path) -> dict[str, Any]:
    config = load_yaml(repo_path(config_path))

    policy_endpoint = config.get("policy_endpoint")
    if not isinstance(policy_endpoint, dict):
        raise ValueError("policy_endpoint is required")
    policy_endpoint.setdefault("request_timeout_s", _DEFAULT_REQUEST_TIMEOUT_S)
    policy_endpoint.setdefault("inference_timeout_s", _DEFAULT_INFERENCE_TIMEOUT_S)

    benchmark = config.get("benchmark")
    if not isinstance(benchmark, dict):
        raise ValueError("benchmark is required")
    declared_task_id = benchmark.pop("task_id", None)
    environment_config_path = benchmark.pop("environment_config_path", None)
    environment = benchmark.get("environment_config")
    if not isinstance(environment, dict):
        if not environment_config_path:
            raise ValueError(
                "benchmark.environment_config_path is required when "
                "environment_config is not already a resolved mapping"
            )
        source_params = load_yaml(repo_path(environment_config_path))
        environment = source_params.get("environment")
        if not isinstance(environment, dict):
            raise ValueError(
                f"{environment_config_path} is missing its 'environment' mapping"
            )
        environment = dict(environment)
    overrides = benchmark.pop("environment_overrides", None)
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise ValueError("benchmark.environment_overrides must be a mapping")
        environment = _apply_environment_overrides(environment, overrides)
    if declared_task_id is not None and str(environment.get("task_id")) != str(
        declared_task_id
    ):
        raise ValueError(
            f"benchmark.task_id={declared_task_id!r} does not match "
            f"environment task_id={environment.get('task_id')!r}"
        )

    evaluation = config.get("evaluation")
    if not isinstance(evaluation, dict):
        raise ValueError("evaluation is required")
    task_mode = evaluation.pop("task_mode", None)
    if task_mode is not None:
        environment["task_mode"] = task_mode
    # Action-chunk execution is a policy-server concern (see deploy_policy.yaml
    # / serve.yaml's `execution:` block); the eval client no longer configures it.
    evaluation.pop("action_execution", None)
    evaluation.setdefault(
        "max_candidate_seeds",
        max(int(evaluation["episodes"]) * 10, int(evaluation["episodes"])),
    )

    benchmark["environment_config"] = environment
    return config


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--port", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed-start", type=int)
    parser.add_argument(
        "--check-server",
        action="store_true",
        help="Wait for the policy service, verify its handshake and ping, then exit.",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = _resolve_config(args.config)
    if args.port is not None:
        config["policy_endpoint"]["port"] = args.port
    if args.output_dir is not None:
        config["evaluation"]["output_dir"] = str(args.output_dir)
    if args.seed_start is not None:
        config["evaluation"]["seed_start"] = args.seed_start
    if args.resume:
        config["evaluation"]["resume"] = True
    validate_eval(config)
    if args.validate_config:
        console.print("InsertJoco π0.5 evaluation configuration is valid", style="success")
        return

    endpoint = config["policy_endpoint"]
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
            console.print(
                f"policy server ready ws://{endpoint['host']}:{endpoint['port']} "
                f"round_trip_ms={transport['round_trip_ms']:.1f} "
                f"metadata_version={client.metadata['metadata_version']}",
                style="success",
            )
        finally:
            client.close()
        return

    from benchmark.evaluation import evaluate_policy
    from benchmark.terminal import EvaluationTerminal

    evaluate_policy(config, event_callback=EvaluationTerminal())


if __name__ == "__main__":
    main()
