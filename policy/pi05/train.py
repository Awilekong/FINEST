"""Train InsertJoco π0.5 with OpenPI's PyTorch implementation."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
from pathlib import Path
from types import ModuleType

from benchmark.common import repo_path
from benchmark.console import console

from .checkpoint import install_checkpoint_hooks
from .checkpoint import latest_checkpoint_step
from .config import Pi05TrainConfig
from .config import load_train_config
from .openpi_config import build_openpi_train_config
from .openpi_config import configure_dataset_root
from .openpi_runtime import vendored_openpi_revision
from .openpi_runtime import vendored_openpi_root
from .openpi_runtime import verify_openpi_import
from .terminal import install_training_terminal


DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/train_smoke.yaml"


def _weight_bearing_model_config(model_config: dict[str, object]) -> dict[str, object]:
    """Remove preprocessing-only fields from a model weight contract."""

    return {
        key: value
        for key, value in model_config.items()
        if key != "discrete_state_input"
    }


def _checkpoint_directory(config: Pi05TrainConfig) -> Path:
    return (
        repo_path(config.training.checkpoint_base_dir)
        / config.experiment.config_name
        / config.experiment.name
    ).resolve()


def _prepare_run_directory(config: Pi05TrainConfig) -> Path:
    """Perform destructive run-directory setup once, before torchrun."""

    checkpoint_dir = _checkpoint_directory(config)
    if config.training.resume:
        step = latest_checkpoint_step(checkpoint_dir)
        if step is None:
            raise FileNotFoundError(
                f"No complete checkpoint found for resume: {checkpoint_dir}"
            )
        return checkpoint_dir

    if checkpoint_dir.exists():
        if not config.training.overwrite:
            raise FileExistsError(
                "π0.5 checkpoint directory already exists and overwrite=false: "
                f"{checkpoint_dir}"
            )
        shutil.rmtree(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True)
    return checkpoint_dir


def _disable_rank_local_overwrite(config: Pi05TrainConfig) -> Pi05TrainConfig:
    payload = config.model_dump()
    payload["training"]["overwrite"] = False
    return Pi05TrainConfig.model_validate(payload)


def _apply_overrides(
    config: Pi05TrainConfig,
    args: argparse.Namespace,
) -> Pi05TrainConfig:
    payload = config.model_dump()
    if args.experiment_name is not None:
        payload["experiment"]["name"] = args.experiment_name
    if args.base_checkpoint is not None:
        payload["base_checkpoint"]["directory"] = str(args.base_checkpoint)
    if args.checkpoint_base_dir is not None:
        payload["training"]["checkpoint_base_dir"] = str(args.checkpoint_base_dir)
    if args.num_train_steps is not None:
        payload["training"]["num_train_steps"] = args.num_train_steps
    if args.global_batch_size is not None:
        payload["optimization"]["global_batch_size"] = args.global_batch_size
    if args.wandb:
        payload["training"]["wandb_enabled"] = True
    if args.no_wandb:
        payload["training"]["wandb_enabled"] = False
    if args.no_checkpoint:
        payload["training"]["checkpoint_enabled"] = False
    if args.resume:
        payload["training"]["resume"] = True
        payload["training"]["overwrite"] = False
    if args.overwrite:
        payload["training"]["overwrite"] = True
        payload["training"]["resume"] = False
    return Pi05TrainConfig.model_validate(payload)


def _load_upstream_trainer(openpi_root: Path) -> ModuleType:
    if not (openpi_root / "scripts/train_pytorch.py").is_file():
        raise FileNotFoundError(f"OpenPI training script not found: {openpi_root}")
    sys.path.insert(0, str(openpi_root))
    return importlib.import_module("scripts.train_pytorch")


def _verify_runtime(
    openpi_root: Path,
    base_checkpoint: Path,
    config: Pi05TrainConfig,
) -> None:
    import transformers

    patch_root = openpi_root / "src/openpi/models_pytorch/transformers_replace"
    transformers_root = Path(transformers.__file__).resolve().parent
    mismatches = [
        str(source.relative_to(patch_root))
        for source in patch_root.rglob("*.py")
        if not (transformers_root / source.relative_to(patch_root)).is_file()
        or source.read_bytes()
        != (transformers_root / source.relative_to(patch_root)).read_bytes()
    ]
    if mismatches:
        raise RuntimeError(
            "OpenPI transformers patch is missing or stale: "
            f"{mismatches}. Run policy/pi05/prepare_base.sh first."
        )
    metadata_path = base_checkpoint / "insertjoco_conversion_meta.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Strict-load metadata is missing from pi05_base: {metadata_path}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("strict_load") is not True:
        raise ValueError("PyTorch pi05_base has not passed strict loading")
    mapping = metadata.get("parameter_mapping", {})
    if mapping.get("unexpected_keys") != [] or mapping.get(
        "zero_initialized_unused"
    ) != ["paligemma_with_expert.gemma_expert.lm_head.weight"]:
        raise ValueError("PyTorch pi05_base parameter mapping was not fully validated")
    base_model_config = metadata.get("model")
    if (
        not isinstance(base_model_config, dict)
        or _weight_bearing_model_config(base_model_config)
        != _weight_bearing_model_config(config.model.model_dump())
    ):
        raise ValueError("PyTorch pi05_base model contract does not match training")
    if metadata.get("openpi_commit") != vendored_openpi_revision():
        raise ValueError(
            "PyTorch pi05_base was prepared with another OpenPI revision; "
            "run policy/pi05/prepare_base.sh again"
        )


def _verify_training_prerequisites(
    config: Pi05TrainConfig,
    *,
    world_size: int,
) -> Path:
    configure_dataset_root(config)
    base_checkpoint = Path(config.base_checkpoint.directory).expanduser().resolve()
    if not (base_checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(
            f"PyTorch pi05_base is not prepared: {base_checkpoint}"
        )
    openpi_root = vendored_openpi_root()
    verify_openpi_import()
    _verify_runtime(openpi_root, base_checkpoint, config)
    if config.optimization.global_batch_size % world_size:
        raise ValueError(
            "global_batch_size must be divisible by the DDP world size: "
            f"{config.optimization.global_batch_size} % {world_size}"
        )
    return openpi_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment-name")
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--checkpoint-base-dir", type=Path)
    parser.add_argument("--num-train-steps", type=int)
    parser.add_argument("--global-batch-size", type=int)
    wandb_group = parser.add_mutually_exclusive_group()
    wandb_group.add_argument("--wandb", action="store_true")
    wandb_group.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--prepare-run", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-prepared", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    config = _apply_overrides(load_train_config(args.config), args)
    if args.validate_config:
        console.print("π0.5 training configuration is valid", style="success")
        return
    if args.run_prepared:
        checkpoint_dir = _checkpoint_directory(config)
        if not checkpoint_dir.is_dir():
            raise FileNotFoundError(
                f"Prepared π0.5 run directory is missing: {checkpoint_dir}"
            )
        config = _disable_rank_local_overwrite(config)

    world_size = int(
        os.environ.get(
            "WORLD_SIZE",
            os.environ.get("PI05_EXPECTED_WORLD_SIZE", "1"),
        )
    )
    openpi_root = _verify_training_prerequisites(
        config,
        world_size=world_size,
    )
    if args.prepare_run:
        _prepare_run_directory(config)
        return
    if world_size > 1 and config.training.overwrite:
        raise RuntimeError(
            "Distributed overwrite must be prepared once by policy/pi05/train.sh"
        )

    upstream_trainer = _load_upstream_trainer(openpi_root)
    install_checkpoint_hooks(
        upstream_trainer,
        max_to_keep=config.training.max_to_keep,
        enabled=config.training.checkpoint_enabled,
    )
    train_config = build_openpi_train_config(config)
    upstream_trainer.init_logging()
    install_training_terminal(
        upstream_trainer,
        log_interval=config.training.log_interval,
    )
    upstream_trainer.train_loop(train_config)


if __name__ == "__main__":
    main()
