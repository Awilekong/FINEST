"""Run one RDP checkpoint through InsertJoco's independent evaluator."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from benchmark.protocol import WebSocketPolicyClient
from policy.RDP.inference import TRAINING_ROOT, load_dataset_contract

REPO_ROOT = Path(__file__).resolve().parents[2]


def _tail(path: Path, lines: int = 8) -> str:
    if not path.is_file():
        return ""
    return "\n".join(path.read_text(encoding="utf-8").splitlines()[-lines:])


def _wait_for_server(
    host: str,
    port: int,
    timeout_s: float,
    server: subprocess.Popen,
) -> None:
    started = time.monotonic()
    while True:
        return_code = server.poll()
        if return_code is not None:
            raise RuntimeError(
                "RDP policy server exited before readiness "
                f"exit={return_code}; check whether port {port} is occupied"
            )
        try:
            client = WebSocketPolicyClient(
                host, port, connect_timeout_s=min(5.0, timeout_s)
            )
            try:
                client.ping()
            finally:
                client.close()
            return
        except (OSError, RuntimeError, TimeoutError):
            if time.monotonic() - started >= timeout_s:
                raise TimeoutError(
                    f"RDP server unavailable at ws://{host}:{port}"
                ) from None
            time.sleep(0.5)


def evaluate(args: argparse.Namespace) -> dict:
    dataset_metadata, identity, _ = load_dataset_contract(
        args.dataset_dir,
        source_dataset_meta=args.source_dataset_meta,
        environment_config_path=args.environment_config_path,
    )
    task_id = str(identity["task_id"])
    task_mode = str(dataset_metadata["task_mode"])
    output_dir = args.output_dir.expanduser().resolve()
    runtime_dir = output_dir.parent / ".rdp_eval_runtime" / output_dir.name
    runtime_dir.mkdir(parents=True, exist_ok=True)
    server_log = runtime_dir / "server.log"
    evaluator_log = runtime_dir / "evaluator.log"

    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    environment["PYTHONPATH"] = os.pathsep.join(
        (
            str(REPO_ROOT),
            str(TRAINING_ROOT),
            environment.get("PYTHONPATH", ""),
        )
    ).rstrip(os.pathsep)
    environment["HYDRA_FULL_ERROR"] = "1"
    environment.setdefault("MUJOCO_GL", "egl")

    server_command = [
        sys.executable,
        "-m",
        "policy.RDP.deploy_policy",
        "--checkpoint",
        str(args.checkpoint),
        "--dataset-dir",
        str(args.dataset_dir),
        "--environment-config-path",
        str(args.environment_config_path),
        "--device",
        "cuda:0",
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if args.source_dataset_meta is not None:
        server_command.extend(
            ["--source-dataset-meta", str(args.source_dataset_meta)]
        )
    print(
        f"[RDP] eval started task={task_id} episodes={args.episodes} "
        f"checkpoint={args.checkpoint}",
        flush=True,
    )
    with server_log.open("w", encoding="utf-8") as server_stream:
        server = subprocess.Popen(
            server_command,
            cwd=REPO_ROOT,
            env=environment,
            stdout=server_stream,
            stderr=subprocess.STDOUT,
            text=True,
        )
    try:
        _wait_for_server(
            args.host,
            args.port,
            args.server_timeout_s,
            server,
        )
        evaluator_command = [
            sys.executable,
            str(REPO_ROOT / "script" / "eval_policy.py"),
            "--config",
            str(args.eval_config),
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--task-id",
            task_id,
            "--task-mode",
            task_mode,
            "--environment-config-path",
            str(args.environment_config_path),
            "--output-dir",
            str(output_dir),
            "--seed-start",
            str(args.seed_start),
            "--episodes",
            str(args.episodes),
            "--max-steps",
            str(args.max_steps),
            "--action-execution",
            "sequential_non_overlapping",
            "--video-policy",
            args.video_policy,
            "--video-every-n",
            str(args.video_every_n),
        ]
        if args.no_videos:
            evaluator_command.append("--no-videos")
        if args.resume:
            evaluator_command.append("--resume")
        with evaluator_log.open("w", encoding="utf-8") as evaluator_stream:
            result = subprocess.run(
                evaluator_command,
                cwd=REPO_ROOT,
                env=environment,
                stdout=evaluator_stream,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        if result.returncode != 0:
            details = _tail(evaluator_log)
            raise RuntimeError(
                f"InsertJoco evaluator failed exit={result.returncode}\n{details}"
            )
        summary_path = output_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        print(
            "[RDP] eval completed "
            f"success={summary['stable_success_count']}/{summary['episodes']} "
            f"rate={summary['stable_success_rate']:.2%} "
            f"invalid_physics={sum(json.loads(line)['invalid_physics'] for line in (output_dir / 'episodes.jsonl').read_text(encoding='utf-8').splitlines() if line.strip())} "
            f"output={output_dir}",
            flush=True,
        )
        return summary
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        if server.returncode not in (0, -15):
            details = _tail(server_log)
            if details:
                print(
                    f"[RDP] server log tail:\n{details}",
                    file=sys.stderr,
                    flush=True,
                )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--source-dataset-meta", type=Path)
    parser.add_argument(
        "--environment-config-path", type=Path, required=True
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--eval-config",
        type=Path,
        default=REPO_ROOT / "task_config" / "benchmark" / "eval.yaml",
    )
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--seed-start", type=int, default=200000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument(
        "--video-policy",
        choices=("all", "failures", "successes", "every_n", "none"),
        default="failures",
    )
    parser.add_argument("--video-every-n", type=int, default=1)
    parser.add_argument("--no-videos", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--server-timeout-s", type=float, default=300.0)
    return parser


def main() -> None:
    args = _parser().parse_args()
    try:
        evaluate(args)
    except (OSError, RuntimeError, TimeoutError, TypeError, ValueError) as error:
        print(f"[RDP] eval failed: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
