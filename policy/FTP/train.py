"""Launch InsertJoco FTP-1 fine-tuning from a checked YAML configuration."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile

from benchmark.common import repo_path

from policy.FTP.checkpoint_policy import find_latest_complete_checkpoint
from policy.FTP.config import Ftp1TrainConfig
from policy.FTP.config import load_train_config


DEFAULT_TRAIN_CONFIG = Path(__file__).resolve().parent / "configs/train_circle_2mm.yaml"
FTP1_CHECKPOINT_NAMESPACE = "ftp1"


def _experiment_checkpoint_dir(config: Ftp1TrainConfig) -> Path:
    return (
        Path(config.training.checkpoint_base_dir)
        / FTP1_CHECKPOINT_NAMESPACE
        / config.experiment.name
    ).resolve()


def _latest_checkpoint_step(checkpoint_dir: Path) -> int:
    latest_step, _ = find_latest_complete_checkpoint(checkpoint_dir)
    return latest_step


def _resume_layout(checkpoint_dir: Path) -> tuple[Path, str]:
    checkpoint_dir = checkpoint_dir.resolve()
    _latest_checkpoint_step(checkpoint_dir)
    if checkpoint_dir.parent.name != FTP1_CHECKPOINT_NAMESPACE:
        raise ValueError(
            "--resume-from must point to an FTP-1 experiment directory with "
            "layout <checkpoint_base_dir>/ftp1/<experiment_name>"
        )
    return checkpoint_dir.parent.parent, checkpoint_dir.name


def _parse_devices(value: str) -> tuple[int, ...]:
    try:
        devices = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("devices must be comma-separated integers") from exc
    if not devices or len(set(devices)) != len(devices):
        raise argparse.ArgumentTypeError("devices must be a non-empty unique list")
    return devices


def _apply_overrides(config: Ftp1TrainConfig, args: argparse.Namespace) -> Ftp1TrainConfig:
    payload = config.model_dump()
    if args.num_train_steps is not None:
        payload["training"]["num_train_steps"] = args.num_train_steps
    if args.smoke:
        payload["experiment"]["name"] = "insertjoco_circle_2mm_smoke"
        payload["runtime"].update(
            {
                "cuda_visible_devices": [payload["runtime"]["cuda_visible_devices"][0]],
                "local_batch_size": 1,
                "num_workers": 0,
                "val_num_workers": 0,
                "use_torch_compile": False,
            }
        )
        payload["training"].update(
            {
                "num_train_steps": 1,
                "log_interval": 1,
                "val_interval": 1,
                "save_interval": 1,
                "keep_period": 1,
                "wandb_enabled": False,
            }
        )
        payload["optimization"]["warmup_steps"] = 0
        if args.checkpoint_base_dir is None:
            smoke_root = Path("/home/YongweiZhang/tmp/ftp1")
            smoke_root.mkdir(parents=True, exist_ok=True)
            payload["training"]["checkpoint_base_dir"] = tempfile.mkdtemp(
                prefix="insertjoco_smoke_checkpoints.",
                dir=smoke_root,
            )

    if args.experiment_name is not None:
        payload["experiment"]["name"] = args.experiment_name
    if args.checkpoint_base_dir is not None:
        payload["training"]["checkpoint_base_dir"] = str(args.checkpoint_base_dir)
    if args.resume_from is not None:
        checkpoint_base_dir, experiment_name = _resume_layout(args.resume_from)
        payload["experiment"]["name"] = experiment_name
        payload["training"].update(
            {
                "checkpoint_base_dir": str(checkpoint_base_dir),
                "overwrite": False,
                "resume": True,
            }
        )
    elif args.resume:
        payload["training"].update({"overwrite": False, "resume": True})
    if args.cuda_visible_devices is not None:
        payload["runtime"]["cuda_visible_devices"] = list(args.cuda_visible_devices)
    if args.local_batch_size is not None:
        payload["runtime"]["local_batch_size"] = args.local_batch_size
    if args.num_workers is not None:
        payload["runtime"]["num_workers"] = args.num_workers
    if args.val_num_workers is not None:
        payload["runtime"]["val_num_workers"] = args.val_num_workers
    if args.use_torch_compile is not None:
        payload["runtime"]["use_torch_compile"] = args.use_torch_compile
    if (
        args.smoke
        and payload["optimization"]["ema_decay"] is not None
        and payload["optimization"]["ema_rank"]
        >= len(payload["runtime"]["cuda_visible_devices"])
    ):
        payload["optimization"]["ema_rank"] = 0
    return Ftp1TrainConfig.model_validate(payload)


def _verify_prerequisites(config: Ftp1TrainConfig) -> None:
    dataset_config_path = repo_path(config.dataset.config_path)
    zarr_path = repo_path(config.dataset.zarr_path)
    base_checkpoint = Path(config.model.base_checkpoint)
    assets_dir = (
        Path(config.dataset.assets_base_dir) / "ftp1" / config.dataset.repo_id
    )
    required_files = [
        dataset_config_path,
        zarr_path / ".zgroup",
        assets_dir / "norm_params_snapshot.json",
        assets_dir / "share_norm_stats_all_t0_zscore.json",
        assets_dir / "tactile_input_config.json",
    ]
    if config.training.resume:
        _latest_checkpoint_step(_experiment_checkpoint_dir(config))
    else:
        required_files.append(base_checkpoint / "model.safetensors")
    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError(f"FTP-1 training prerequisites are missing: {missing}")


def _run_worker(config: Ftp1TrainConfig) -> None:
    from policy.FTP import train_ftp1
    from policy.FTP.ftp1_config import build_train_config
    from policy.FTP.terminal import install_training_terminal

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    openpi_config = build_train_config(config, world_size=world_size)
    train_ftp1.init_logging()
    install_training_terminal(
        train_ftp1,
        log_interval=config.training.log_interval,
    )
    train_ftp1.train_loop(openpi_config)


def _worker_command(args: argparse.Namespace, config: Ftp1TrainConfig) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "policy.FTP.train",
        "--config",
        str(args.config.resolve()),
        "--run-worker",
        "--experiment-name",
        config.experiment.name,
        "--checkpoint-base-dir",
        config.training.checkpoint_base_dir,
        "--num-train-steps",
        str(config.training.num_train_steps),
        "--cuda-visible-devices",
        ",".join(str(device) for device in config.runtime.cuda_visible_devices),
        "--local-batch-size",
        str(config.runtime.local_batch_size),
        "--num-workers",
        str(config.runtime.num_workers),
        "--val-num-workers",
        str(config.runtime.val_num_workers),
    ]
    if args.smoke:
        command.append("--smoke")
    if config.training.resume:
        command.append("--resume")
    command.append(
        "--use-torch-compile"
        if config.runtime.use_torch_compile
        else "--no-use-torch-compile"
    )
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--experiment-name")
    parser.add_argument("--checkpoint-base-dir", type=Path)
    parser.add_argument(
        "--num-train-steps",
        "--training-num_train_steps",
        dest="num_train_steps",
        type=int,
        metavar="STEPS",
        help="override training.num_train_steps from the YAML config",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        metavar="CHECKPOINT_DIR",
        help=(
            "resume from the latest checkpoint under an FTP-1 experiment "
            "directory, e.g. checkpoints/ftp1/<experiment_name>"
        ),
    )
    parser.add_argument("--resume", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cuda-visible-devices", type=_parse_devices)
    parser.add_argument("--local-batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--val-num-workers", type=int)
    parser.add_argument(
        "--use-torch-compile",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--run-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    config = _apply_overrides(load_train_config(args.config), args)
    _verify_prerequisites(config)
    if config.training.resume and not args.run_worker:
        checkpoint_dir = _experiment_checkpoint_dir(config)
        latest_step = _latest_checkpoint_step(checkpoint_dir)
        print(
            f"FTP-1 resume checkpoint: {checkpoint_dir / str(latest_step)}",
            flush=True,
        )
    if args.validate_config:
        global_batch_size = (
            config.runtime.local_batch_size * len(config.runtime.cuda_visible_devices)
        )
        print(f"FTP-1 training config is valid: {args.config.resolve()}")
        print(
            f"devices={config.runtime.cuda_visible_devices}, "
            f"local_batch_size={config.runtime.local_batch_size}, "
            f"global_batch_size={global_batch_size}, "
            f"steps={config.training.num_train_steps}"
        )
        return
    if args.run_worker:
        _run_worker(config)
        return

    devices = config.runtime.cuda_visible_devices
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(str(device) for device in devices)
    if args.smoke:
        environment["FTP1_SMOKE_TEST"] = "1"
        print(
            "FTP-1 smoke output directory: "
            f"{config.training.checkpoint_base_dir}",
            flush=True,
        )
    else:
        environment.pop("FTP1_SMOKE_TEST", None)

    worker_command = _worker_command(args, config)
    if len(devices) > 1:
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc_per_node={len(devices)}",
            "-m",
            "policy.FTP.train",
            *worker_command[3:],
        ]
        os.execvpe(command[0], command, environment)
    os.environ.update(environment)
    _run_worker(config)


if __name__ == "__main__":
    main()
