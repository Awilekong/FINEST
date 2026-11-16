"""Run one RDP checkpoint through InsertJoco's independent evaluator."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

# MuJoCo chooses its OpenGL platform while its Python modules are imported.
# RDP evaluation is always headless, so override inherited GLFW/empty values
# before importing the benchmark/MJLab stack.
os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"

from benchmark.config import load_config as load_yaml
from benchmark.common import atomic_write_json, atomic_write_yaml
from benchmark.config import validate_eval
from benchmark.evaluation import evaluate_policy
from benchmark.protocol import WebSocketPolicyClient
from policy.RDP.continuous_transition import (
    continuous_insertion_entry,
    gear_assembly_entry_thresholds,
)
from policy.RDP.inference import TRAINING_ROOT, load_dataset_contract

REPO_ROOT = Path(__file__).resolve().parents[2]


def _benchmark_device(backend: str, explicit_device: str | None) -> str:
    if explicit_device:
        return explicit_device
    return "cuda:0" if backend == "mjlab" else "cpu"


def _tail(path: Path, lines: int = 8) -> str:
    if not path.is_file():
        return ""
    return "\n".join(path.read_text(encoding="utf-8").splitlines()[-lines:])


def _annotate_rdp_action_clipping(
    output_dir: Path,
    summary: dict,
) -> dict:
    """Add RDP-only gripper clipping metrics without changing the evaluator."""
    step_path = output_dir / "steps.jsonl"
    per_episode: dict[int, dict[str, int]] = {}
    prediction_steps = 0
    clipped_steps = 0
    for line in step_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        step = json.loads(line)
        diagnostics = step.get("action_execution") or {}
        if diagnostics.get("predicted_gripper_width") is None:
            continue
        episode_index = int(step["episode_index"])
        counts = per_episode.setdefault(
            episode_index,
            {"prediction_steps": 0, "clipped_steps": 0},
        )
        counts["prediction_steps"] += 1
        prediction_steps += 1
        if bool(diagnostics.get("gripper_width_clipped", False)):
            counts["clipped_steps"] += 1
            clipped_steps += 1

    diagnostics_summary = {
        "schema_version": 1,
        "gripper_width_prediction_steps": prediction_steps,
        "gripper_width_clipped_steps": clipped_steps,
        "gripper_width_clipping_rate": (
            clipped_steps / prediction_steps if prediction_steps else 0.0
        ),
        "episodes_with_gripper_width_clipping": sum(
            counts["clipped_steps"] > 0 for counts in per_episode.values()
        ),
        "per_episode": [
            {"episode_index": episode_index, **per_episode[episode_index]}
            for episode_index in sorted(per_episode)
        ],
    }
    diagnostics_name = "rdp_action_diagnostics.json"
    atomic_write_json(output_dir / diagnostics_name, diagnostics_summary)
    summary.update(
        {
            "action_clipping": clipped_steps > 0,
            "gripper_width_prediction_steps": prediction_steps,
            "gripper_width_clipped_steps": clipped_steps,
            "gripper_width_clipping_rate": diagnostics_summary[
                "gripper_width_clipping_rate"
            ],
            "episodes_with_gripper_width_clipping": diagnostics_summary[
                "episodes_with_gripper_width_clipping"
            ],
            "rdp_action_diagnostics": diagnostics_name,
        }
    )
    atomic_write_json(output_dir / "summary.json", summary)
    return summary


def _annotate_rdp_transition(
    output_dir: Path,
    summary: dict,
    *,
    mode: str,
    preinsert_max_steps: int,
    task_id: str,
    grasp_planning: dict,
) -> dict:
    """Record when the shared evaluator observed insertion entry."""
    entry_steps: dict[int, int] = {}
    for line in (output_dir / "steps.jsonl").read_text(
        encoding="utf-8"
    ).splitlines():
        if not line.strip():
            continue
        step = json.loads(line)
        if step.get("demonstration_phase") != "insert":
            continue
        episode_index = int(step["episode_index"])
        entry_steps.setdefault(episode_index, int(step["step"]))

    episodes = int(summary["episodes"])
    gear_continuous = mode == "continuous" and task_id == "gear_assembly"
    diagnostics = {
        "schema_version": 1,
        "mode": mode,
        "criterion": (
            "gear_assembly_socket_region"
            if gear_continuous
            else "reset_handoff_pose"
        ),
        "preinsert_max_steps": preinsert_max_steps,
        "requires_grasp": True,
        "requires_handoff_pose": not gear_continuous,
        "requires_motion_stability": mode == "strict",
        "preserves_policy_session": True,
        "gear_assembly_entry_thresholds": (
            gear_assembly_entry_thresholds(grasp_planning)
            if gear_continuous
            else None
        ),
        "insertion_entry_count": len(entry_steps),
        "insertion_entry_rate": len(entry_steps) / episodes if episodes else 0.0,
        "per_episode": [
            {
                "episode_index": episode_index,
                "insertion_entry_step": entry_steps.get(episode_index),
            }
            for episode_index in range(episodes)
        ],
    }
    diagnostics_name = "rdp_transition_diagnostics.json"
    atomic_write_json(output_dir / diagnostics_name, diagnostics)
    summary.update(
        {
            "rdp_insertion_entry_mode": mode,
            "preinsert_max_steps": preinsert_max_steps,
            "insertion_entry_count": diagnostics["insertion_entry_count"],
            "insertion_entry_rate": diagnostics["insertion_entry_rate"],
            "rdp_transition_diagnostics": diagnostics_name,
        }
    )
    atomic_write_json(output_dir / "summary.json", summary)
    return summary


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
    dataset_metadata, identity, environment_config = load_dataset_contract(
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
    resolved_environment_path = runtime_dir / "training_environment.yaml"
    atomic_write_yaml(
        resolved_environment_path,
        {"environment": environment_config},
    )

    benchmark_device = _benchmark_device(
        args.benchmark_backend,
        args.benchmark_device,
    )
    if args.benchmark_backend == "mjlab" and not benchmark_device.startswith(
        "cuda"
    ):
        raise ValueError("MJLab benchmark evaluation requires a CUDA device")
    if args.benchmark_backend == "mjlab":
        # Keep the policy server and the one-environment MJLab evaluator on
        # the GPU selected by --gpu-id. Both processes then address it as
        # cuda:0 inside the restricted visible-device namespace.
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(args.gpu_id)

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
    environment["MUJOCO_GL"] = "egl"
    environment["MUJOCO_EGL_DEVICE_ID"] = str(args.gpu_id)
    environment["PYOPENGL_PLATFORM"] = "egl"

    server_command = [
        sys.executable,
        "-m",
        "policy.RDP.deploy_policy",
        "--checkpoint",
        str(args.checkpoint),
        "--dataset-dir",
        str(args.dataset_dir),
        "--environment-config-path",
        str(resolved_environment_path),
        "--device",
        "cuda:0",
        "--backend",
        args.benchmark_backend,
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
        f"[RDP] eval started task={task_id} mode={task_mode} "
        f"insertion_entry={args.insertion_entry_mode} "
        f"backend={args.benchmark_backend} "
        f"device={benchmark_device} episodes={args.episodes} "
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
        private_config = load_yaml(args.eval_config.resolve())
        endpoint = dict(private_config.get("policy_endpoint") or {})
        endpoint.update({"host": args.host, "port": args.port})
        endpoint.setdefault("connect_timeout_s", args.server_timeout_s)
        endpoint.setdefault("request_timeout_s", 10.0)
        endpoint.setdefault("inference_timeout_s", 30.0)
        environment_config = dict(environment_config)
        environment_config["task_mode"] = task_mode
        private_evaluation = dict(private_config.get("evaluation") or {})
        grasp_planning = dict(private_config.get("grasp_planning") or {})
        if task_mode == "grasp_then_insert":
            grasp_planning["max_planning_steps"] = args.preinsert_max_steps
        evaluator_config = {
            "policy_endpoint": endpoint,
            "benchmark": {
                "backend": args.benchmark_backend,
                "device": benchmark_device,
                "profile": "rdp/private_training_eval",
                "environment_config": environment_config,
                "camera_keys": list(
                    (private_config.get("benchmark") or {}).get(
                        "camera_keys",
                        ["front", "wrist"],
                    )
                ),
            },
            "evaluation": {
                "seed_start": args.seed_start,
                "episodes": args.episodes,
                "max_candidate_seeds": max(args.episodes * 10, args.episodes),
                "max_steps": args.max_steps,
                "stable_success_steps": int(
                    private_evaluation.get("stable_success_steps", 30)
                ),
                "stop_on_stable_success": bool(
                    private_evaluation.get("stop_on_stable_success", True)
                ),
                "save_videos": not args.no_videos,
                "video_policy": args.video_policy,
                "video_every_n": args.video_every_n,
                "save_terminal_frame": bool(
                    private_evaluation.get("save_terminal_frame", True)
                ),
                "video_crf": int(private_evaluation.get("video_crf", 23)),
                "output_dir": str(output_dir),
                "namespace_by_policy": False,
                "resume": args.resume,
            },
            "grasp_planning": grasp_planning,
        }
        validate_eval(evaluator_config)
        with (
            continuous_insertion_entry(
                args.benchmark_backend,
                enabled=(
                    task_mode == "grasp_then_insert"
                    and args.insertion_entry_mode == "continuous"
                ),
            ),
            evaluator_log.open("w", encoding="utf-8") as evaluator_stream,
            redirect_stdout(evaluator_stream),
            redirect_stderr(evaluator_stream),
        ):
            summary = evaluate_policy(evaluator_config)
        summary = _annotate_rdp_action_clipping(output_dir, summary)
        summary = _annotate_rdp_transition(
            output_dir,
            summary,
            mode=args.insertion_entry_mode,
            preinsert_max_steps=args.preinsert_max_steps,
            task_id=task_id,
            grasp_planning=grasp_planning,
        )
        print(
            "[RDP] eval completed "
            f"success={summary['stable_success_count']}/{summary['episodes']} "
            f"rate={summary['stable_success_rate']:.2%} "
            f"insertion_entry={summary['insertion_entry_count']}/"
            f"{summary['episodes']} "
            f"gripper_clipped={summary['gripper_width_clipped_steps']}/"
            f"{summary['gripper_width_prediction_steps']} "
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
        "--environment-config-path",
        type=Path,
        help=(
            "Optional resolved environment to cross-check against the training "
            "dataset. Omit it to evaluate in the environment snapshot embedded "
            "in dataset_meta.json."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--eval-config",
        type=Path,
        default=REPO_ROOT / "policy" / "RDP" / "eval_policy.yaml",
    )
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument(
        "--benchmark-backend",
        choices=("cpu_sb3", "mjlab"),
        default="cpu_sb3",
    )
    parser.add_argument(
        "--benchmark-device",
        help="Evaluator device; defaults to cpu for cpu_sb3 and cuda:0 for mjlab.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--seed-start", type=int, default=200000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument(
        "--preinsert-max-steps",
        type=int,
        default=1500,
        help=(
            "Maximum grasp-to-insertion-entry control steps for "
            "grasp_then_insert evaluation (default: 1500)."
        ),
    )
    parser.add_argument(
        "--insertion-entry-mode",
        choices=("continuous", "strict"),
        default="continuous",
        help=(
            "continuous preserves grasp and pose checks but does not require "
            "the RDP trajectory to stop at the intermediate handoff pose."
        ),
    )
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
