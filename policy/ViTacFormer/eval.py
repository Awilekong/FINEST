"""Run ViTacFormer inference and InsertJoco simulation in isolated processes."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from benchmark.common import atomic_write_json, repo_path
from benchmark.console import console
from benchmark.logging import configure_logging

from .config import load_config, validate_eval

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/eval.yaml"


def _tail(path: Path, lines: int = 20) -> str:
    if not path.is_file():
        return ""
    return "\n".join(path.read_text(encoding="utf-8").splitlines()[-lines:])


def _runtime_command(config: dict[str, Any], name: str) -> list[str]:
    if name == "simulator":
        conda_environment = os.environ.get("VITACFORMER_SIMULATOR_CONDA_ENV")
        if conda_environment:
            return [
                "conda",
                "run",
                "--no-capture-output",
                "-n",
                conda_environment,
                "python",
            ]
    command = [str(value) for value in config["runtime"][name]["command"]]
    if not command:
        raise ValueError(f"runtime.{name}.command must not be empty")
    return command


def _stop_process(process: subprocess.Popen, timeout_s: float) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _wait_for_server(
    process: subprocess.Popen,
    *,
    host: str,
    port: int,
    timeout_s: float,
) -> dict[str, Any]:
    from benchmark.protocol import WebSocketPolicyClient

    started = time.monotonic()
    while True:
        return_code = process.poll()
        if return_code is not None:
            raise RuntimeError(
                f"ViTacFormer policy server exited before readiness (exit={return_code})"
            )
        remaining = timeout_s - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError(
                f"ViTacFormer server unavailable at ws://{host}:{port}"
            )
        try:
            client = WebSocketPolicyClient(
                host,
                port,
                connect_timeout_s=min(2.0, remaining),
                request_timeout_s=min(10.0, remaining),
            )
            try:
                client.ping()
                return dict(client.metadata)
            finally:
                client.close()
        except (OSError, RuntimeError, TimeoutError):
            time.sleep(0.25)


def _serve(config: dict[str, Any]) -> None:
    from .vitacformer.runtime.server import build_policy_server

    server_config = config["policy_server"]
    server = build_policy_server(server_config)
    metadata_output = server_config["server"].get("metadata_output")
    if metadata_output:
        atomic_write_json(repo_path(metadata_output), server.metadata)
    console.print(
        f"ViTacFormer policy server listening at ws://{server.host}:{server.port}",
        style="success",
    )
    server.serve_forever()


def _orchestrate(config: dict[str, Any], config_path: Path) -> None:
    runtime = config["runtime"]
    policy_server = config["policy_server"]
    endpoint = policy_server["server"]
    simulator = config["simulator"]
    logs_dir = repo_path(runtime["logs_dir"])
    logs_dir.mkdir(parents=True, exist_ok=True)
    server_log = logs_dir / "policy_server.log"
    simulator_log = logs_dir / "simulator.log"

    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(REPO_ROOT), environment.get("PYTHONPATH", ""))
    ).rstrip(os.pathsep)
    environment.setdefault("MUJOCO_GL", "egl")

    server_command = [
        *_runtime_command(config, "policy"),
        "-m",
        "policy.ViTacFormer.eval",
        "--role",
        "server",
        "--config",
        str(config_path),
        "--checkpoint",
        str(policy_server["policy"]["checkpoint"]),
        "--port",
        str(int(endpoint["port"])),
        "--execution-strategy",
        str(policy_server["execution"]["strategy"]),
    ]
    if policy_server["execution"]["strategy"] == "temporal_ensemble":
        server_command.extend(
            [
                "--temporal-ensemble-decay",
                str(
                    float(
                        policy_server["execution"].get(
                            "temporal_ensemble_decay", 0.01
                        )
                    )
                ),
                "--query-interval",
                str(
                    int(policy_server["execution"].get("query_interval", 5))
                ),
            ]
        )
    console.print(f"Starting ViTacFormer policy runtime; log={server_log}")
    with server_log.open("w", encoding="utf-8") as stream:
        server = subprocess.Popen(
            server_command,
            cwd=REPO_ROOT,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
        )
    try:
        metadata = _wait_for_server(
            server,
            host=str(endpoint["host"]),
            port=int(endpoint["port"]),
            timeout_s=float(runtime["server_timeout_s"]),
        )
        console.print(
            "ViTacFormer server ready: "
            f"checkpoint_step={metadata.get('checkpoint_step', 'unknown')}"
        )
        simulator_command = [
            *_runtime_command(config, "simulator"),
            "-m",
            "script.eval_policy",
            "--config",
            str(repo_path(simulator["profile"])),
        ]
        if simulator.get("seed_start") is not None:
            simulator_command.extend(
                ["--seed-start", str(int(simulator["seed_start"]))]
            )
        if simulator.get("episodes") is not None:
            simulator_command.extend(["--episodes", str(int(simulator["episodes"]))])
        if simulator.get("max_steps") is not None:
            simulator_command.extend(["--max-steps", str(int(simulator["max_steps"]))])
        if simulator.get("output_dir") is not None:
            simulator_command.extend(["--output-dir", str(simulator["output_dir"])])
        if simulator.get("video_policy") is not None:
            simulator_command.extend(
                ["--video-policy", str(simulator["video_policy"])]
            )
        simulator_command.extend(
            [
                "--imitation-action-mode",
                str(simulator.get("imitation_action_mode", "direct")),
            ]
        )
        simulator_command.extend(["--port", str(int(endpoint["port"]))])
        if bool(simulator.get("resume", False)):
            simulator_command.append("--resume")
        console.print(f"Starting InsertJoco simulator runtime; log={simulator_log}")
        with simulator_log.open("w", encoding="utf-8") as stream:
            completed = subprocess.run(
                simulator_command,
                cwd=REPO_ROOT,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        if completed.returncode:
            raise RuntimeError(
                "InsertJoco evaluator failed "
                f"(exit={completed.returncode}):\n{_tail(simulator_log)}"
            )
        console.print(
            f"ViTacFormer closed-loop evaluation complete; log={simulator_log}",
            style="success",
        )
    except Exception:
        details = _tail(server_log)
        if details:
            console.print(f"ViTacFormer server log tail:\n{details}", style="error")
        raise
    finally:
        _stop_process(server, float(runtime["shutdown_timeout_s"]))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--simulator-profile", type=Path)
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
        "--execution-strategy",
        choices=("temporal_ensemble", "receding_horizon"),
    )
    parser.add_argument("--temporal-ensemble-decay", type=float)
    parser.add_argument("--query-interval", type=int)
    parser.add_argument(
        "--imitation-action-mode",
        choices=("direct", "rl_clamp_workspace"),
    )
    parser.add_argument("--logs-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument(
        "--role",
        choices=("orchestrate", "server"),
        default="orchestrate",
        help=argparse.SUPPRESS,
    )
    return parser


def main() -> None:
    configure_logging()
    args = _parser().parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    if args.checkpoint is not None:
        config["policy_server"]["policy"]["checkpoint"] = str(args.checkpoint)
    if args.simulator_profile is not None:
        config["simulator"]["profile"] = str(args.simulator_profile)
    if args.seed_start is not None:
        config["simulator"]["seed_start"] = args.seed_start
    for key in ("episodes", "max_steps", "video_policy"):
        value = getattr(args, key)
        if value is not None:
            config["simulator"][key] = value
    if args.output_dir is not None:
        config["simulator"]["output_dir"] = str(args.output_dir)
    if args.port is not None:
        config["policy_server"]["server"]["port"] = args.port
    if args.execution_strategy is not None:
        config["policy_server"]["execution"]["strategy"] = (
            args.execution_strategy
        )
    if args.temporal_ensemble_decay is not None:
        config["policy_server"]["execution"]["temporal_ensemble_decay"] = (
            args.temporal_ensemble_decay
        )
    if args.query_interval is not None:
        config["policy_server"]["execution"]["query_interval"] = (
            args.query_interval
        )
    if args.imitation_action_mode is not None:
        config["simulator"]["imitation_action_mode"] = args.imitation_action_mode
    if args.logs_dir is not None:
        config["runtime"]["logs_dir"] = str(args.logs_dir)
    if args.resume:
        config["simulator"]["resume"] = True
    validate_eval(config)
    if args.validate_config:
        console.print("ViTacFormer evaluation configuration is valid", style="success")
        return
    if args.role == "server":
        _serve(config)
        return
    _orchestrate(config, config_path)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, TimeoutError, TypeError, ValueError) as error:
        print(f"ViTacFormer evaluation failed: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None
