"""Run one-command ACT server and closed-loop InsertJoco evaluation."""

from __future__ import annotations

import argparse
import threading
from pathlib import Path

from benchmark.config import load_config as load_benchmark_config
from benchmark.config import validate_eval
from benchmark.console import console
from benchmark.evaluation import evaluate_policy
from benchmark.logging import configure_logging

from .config import load_config as load_policy_config
from .deploy_policy import DEFAULT_CONFIG as DEFAULT_SERVER_CONFIG
from .deploy_policy import build_policy_server


DEFAULT_EVAL_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "task_config/benchmark/eval_original_round_2mm_20ep.yaml"
)


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-config", type=Path, default=DEFAULT_SERVER_CONFIG)
    parser.add_argument("--eval-config", type=Path, default=DEFAULT_EVAL_CONFIG)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--seed-start", type=int)
    parser.add_argument("--temporal-ensemble-decay", type=float)
    args = parser.parse_args()

    server_config = load_policy_config(args.server_config)
    if args.checkpoint is not None:
        server_config["policy"]["checkpoint"] = str(args.checkpoint)
    server = build_policy_server(server_config)

    eval_config = load_benchmark_config(args.eval_config)
    eval_config["policy_endpoint"]["host"] = server.host
    eval_config["policy_endpoint"]["port"] = server.port
    if not eval_config["benchmark"].get("allow_environment_mismatch", False):
        eval_config["benchmark"]["environment_config_path"] = None
        eval_config["benchmark"]["environment_config"] = server.metadata[
            "environment_config"
        ]
    if args.output_dir is not None:
        eval_config["evaluation"]["output_dir"] = str(args.output_dir)
    if args.episodes is not None:
        eval_config["evaluation"]["episodes"] = args.episodes
    if args.max_steps is not None:
        eval_config["evaluation"]["max_steps"] = args.max_steps
    if args.seed_start is not None:
        eval_config["evaluation"]["seed_start"] = args.seed_start
    if args.temporal_ensemble_decay is not None:
        eval_config["evaluation"]["action_execution"][
            "temporal_ensemble_decay"
        ] = args.temporal_ensemble_decay
    validate_eval(eval_config)

    stop_event = threading.Event()
    thread = threading.Thread(
        target=server.serve_until,
        args=(stop_event,),
        name="act-policy-server",
    )
    thread.start()
    try:
        summary = evaluate_policy(eval_config)
    finally:
        stop_event.set()
        thread.join(timeout=10.0)
        if thread.is_alive():
            raise RuntimeError("ACT policy server did not stop cleanly")
    console.print(
        "ACT closed-loop evaluation complete: "
        f"{summary['stable_success_count']}/{summary['episodes']} stable successes",
        style="success",
    )


if __name__ == "__main__":
    main()
