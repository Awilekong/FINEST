"""Evaluate stable RDP latest checkpoints while LDP training continues."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _checkpoint_epoch(path: Path) -> int:
    import dill
    import torch

    with path.open("rb") as stream:
        payload = torch.load(
            stream,
            pickle_module=dill,
            map_location="cpu",
            weights_only=False,
        )
    pickled_epoch = payload.get("pickles", {}).get("epoch")
    if pickled_epoch is None:
        raise ValueError(f"Checkpoint has no epoch: {path}")
    return int(dill.loads(pickled_epoch))


def _copy_verified_checkpoint(source: Path, destination: Path) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.tmp-{os.getpid()}"
    )
    shutil.copy2(source, temporary)
    try:
        epoch = _checkpoint_epoch(temporary)
        os.replace(temporary, destination)
        return epoch
    finally:
        temporary.unlink(missing_ok=True)


def _evaluate_checkpoint(
    args: argparse.Namespace,
    checkpoint: Path,
    epoch: int,
) -> None:
    output = args.eval_root / f"epoch_{epoch:04d}"
    if (output / "summary.json").is_file():
        return
    command = [
        sys.executable,
        "-m",
        "policy.RDP.eval_rdp",
        "--checkpoint",
        str(checkpoint),
        "--dataset-dir",
        str(args.dataset_dir),
        "--output-dir",
        str(output),
        "--gpu-id",
        str(args.gpu_id),
        "--benchmark-backend",
        str(args.benchmark_backend),
        "--port",
        str(args.port),
        "--episodes",
        str(args.episodes),
        "--max-steps",
        str(args.max_steps),
        "--no-videos",
        "--video-policy",
        "none",
    ]
    if args.environment_config_path is not None:
        command.extend(
            [
                "--environment-config-path",
                str(args.environment_config_path),
            ]
        )
    if args.benchmark_device is not None:
        command.extend(
            ["--benchmark-device", str(args.benchmark_device)]
        )
    if args.source_dataset_meta is not None:
        command.extend(
            ["--source-dataset-meta", str(args.source_dataset_meta)]
        )
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": str(args.gpu_id),
            "MUJOCO_GL": "egl",
            "MUJOCO_EGL_DEVICE_ID": str(args.gpu_id),
            "PYOPENGL_PLATFORM": "egl",
        }
    )
    result = subprocess.run(command, check=False, env=environment)
    if result.returncode != 0:
        raise RuntimeError(
            f"Checkpoint evaluation failed epoch={epoch} "
            f"exit={result.returncode}"
        )


def watch(args: argparse.Namespace) -> None:
    latest = args.checkpoint_dir / "latest.ckpt"
    args.eval_root.mkdir(parents=True, exist_ok=True)
    checkpoint_archive = args.eval_root / "checkpoints"
    previous_signature: tuple[int, int] | None = None
    handled_signature: tuple[int, int] | None = None
    evaluated_epochs: set[int] = set()
    failures = 0
    stable_after_stop = False
    while True:
        signature = None
        if latest.is_file():
            stat = latest.stat()
            signature = (int(stat.st_size), int(stat.st_mtime_ns))
        stable = signature is not None and signature == previous_signature
        if stable and signature != handled_signature:
            temporary_copy = checkpoint_archive / ".candidate.ckpt"
            try:
                epoch = _copy_verified_checkpoint(latest, temporary_copy)
                if (
                    epoch >= 0
                    and epoch % args.every_epochs == 0
                    and epoch not in evaluated_epochs
                ):
                    archived = checkpoint_archive / f"epoch_{epoch:04d}.ckpt"
                    os.replace(temporary_copy, archived)
                    _evaluate_checkpoint(args, archived, epoch)
                    evaluated_epochs.add(epoch)
                else:
                    temporary_copy.unlink(missing_ok=True)
                handled_signature = signature
            except (OSError, RuntimeError, ValueError) as error:
                failures += 1
                handled_signature = signature
                print(
                    f"[RDP] checkpoint eval warning: {error}",
                    file=sys.stderr,
                    flush=True,
                )
        previous_signature = signature

        stopping = args.stop_file.is_file()
        if stopping and stable:
            if stable_after_stop:
                break
            stable_after_stop = True
        else:
            stable_after_stop = False
        time.sleep(args.poll_seconds)

    status = {
        "evaluated_epochs": sorted(evaluated_epochs),
        "warning_count": failures,
    }
    (args.eval_root / "watcher_status.json").write_text(
        json.dumps(status, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"[RDP] checkpoint watcher completed evals={len(evaluated_epochs)} "
        f"warnings={failures}",
        flush=True,
    )
    if failures:
        raise SystemExit(1)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--source-dataset-meta", type=Path)
    parser.add_argument("--environment-config-path", type=Path)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path, required=True)
    parser.add_argument("--gpu-id", required=True)
    parser.add_argument(
        "--benchmark-backend",
        choices=("cpu_sb3", "mjlab"),
        default="cpu_sb3",
    )
    parser.add_argument("--benchmark-device")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--every-epochs", type=int, default=50)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    return parser


if __name__ == "__main__":
    watch(_parser().parse_args())
