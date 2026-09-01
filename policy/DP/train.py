"""InsertJoco wrapper for RoboTwin Diffusion Policy training."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from benchmark.common import atomic_write_json
from benchmark.common import atomic_write_yaml
from benchmark.common import canonical_hash
from benchmark.common import file_sha256
from benchmark.common import repo_path
from benchmark.console import console
from benchmark.logging import configure_logging
from policy.workflow import resolve_il_workflow
from policy.checkpoint_manifest import package_checkpoint

from .config import load_config
from .config import validate_train
from .contract import dp_contract_for_task_mode
from .contract import validate_contract_metadata
from .robotwin_adapter import VENDORED_DP_ROOT  # noqa: F401 - installs import path


DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/train.yaml"
CONFIG_ROOT = Path(__file__).resolve().parent / "diffusion_policy/config"


def _set(cfg: Any, key: str, value: Any) -> None:
    from omegaconf import OmegaConf

    OmegaConf.update(cfg, key, value, merge=False, force_add=True)


def _compose_robotwin_config(config: dict[str, Any], dataset_meta: dict[str, Any]) -> Any:
    try:
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
    except ImportError as error:
        raise ImportError("DP training requires hydra-core and omegaconf") from error

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    config_name = str(config["model"]["config_name"])
    if config_name.endswith(".yaml"):
        config_name = config_name[:-5]
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_ROOT.resolve())):
        cfg = compose(config_name=config_name)

    task_id = str(dataset_meta["environment_identity"]["task_id"])
    task_variant = str(dataset_meta["environment_identity"].get("task_variant") or task_id)
    model = config["model"]
    training = config["training"]
    loader = config["dataloader"]
    experiment = config["experiment"]
    dataset = config["dataset"]
    contract = dp_contract_for_task_mode(
        str(config["task_mode"]),
        state_variant=str(model.get("state_variant", "force")),
    )

    _set(cfg, "task.name", task_id)
    _set(cfg, "task_name", task_id)
    _set(cfg, "task.dataset.zarr_path", str(repo_path(dataset["directory"])))
    _set(cfg, "task.dataset.val_ratio", float(dataset["validation_ratio"]))
    obs_shape_meta = {
        "agent_pos": {"shape": [contract.state_dim], "type": "low_dim"},
    }
    for model_camera_key in contract.model_camera_keys:
        obs_shape_meta[model_camera_key] = {
            "shape": list(contract.image_shape_chw),
            "type": "rgb",
        }
    shape_meta = {
        "obs": obs_shape_meta,
        "action": {"shape": [contract.action_dim]},
    }
    _set(cfg, "shape_meta", shape_meta)
    _set(cfg, "task.shape_meta", shape_meta)
    _set(cfg, "policy.shape_meta", shape_meta)
    _set(cfg, "policy.obs_encoder.shape_meta", shape_meta)
    _set(cfg, "horizon", int(model["horizon"]))
    _set(cfg, "n_obs_steps", int(model["n_obs_steps"]))
    _set(cfg, "n_action_steps", int(model["n_action_steps"]))
    _set(cfg, "dataset_obs_steps", int(model["n_obs_steps"]))
    _set(cfg, "policy.horizon", int(model["horizon"]))
    _set(cfg, "policy.n_obs_steps", int(model["n_obs_steps"]))
    _set(cfg, "policy.n_action_steps", int(model["n_action_steps"]))
    _set(cfg, "policy.num_inference_steps", int(model["num_inference_steps"]))
    _set(cfg, "dataloader.batch_size", int(loader["batch_size"]))
    _set(cfg, "dataloader.num_workers", int(loader["num_workers"]))
    _set(cfg, "val_dataloader.batch_size", int(loader["batch_size"]))
    _set(cfg, "val_dataloader.num_workers", int(loader["num_workers"]))
    _set(cfg, "training.device", str(experiment["device"]))
    _set(cfg, "training.seed", int(experiment["seed"]))
    _set(cfg, "training.num_epochs", int(training["num_epochs"]))
    _set(cfg, "training.max_train_steps", training.get("max_train_steps"))
    _set(cfg, "training.max_val_steps", training.get("max_val_steps"))
    _set(cfg, "training.checkpoint_every", int(training["checkpoint_every_epochs"]))
    _set(cfg, "training.val_every", int(training["validation_every_epochs"]))
    _set(cfg, "training.sample_every", int(training["sample_every_epochs"]))
    _set(cfg, "training.resume", bool(training["resume"]))
    _set(cfg, "training.debug", bool(training["debug"]))
    _set(cfg, "logging.mode", "disabled")
    _set(cfg, "exp_name", str(experiment["name"]))
    _set(cfg, "setting", task_variant)
    _set(cfg, "expert_data_num", int(dataset_meta["episode_count"]))
    _set(cfg, "head_camera_type", "insertjoco_front")
    OmegaConf.resolve(cfg)
    return cfg


def train_dp(config: dict[str, Any]) -> dict[str, Any]:
    try:
        import hydra
    except ImportError as error:
        raise ImportError("DP training requires hydra-core") from error

    validate_train(config)
    dataset_dir = repo_path(config["dataset"]["directory"])
    dataset_meta_path = dataset_dir / "dataset_meta.json"
    if not dataset_meta_path.is_file():
        raise FileNotFoundError(f"Converted DP metadata is missing: {dataset_meta_path}")
    dataset_meta = json.loads(dataset_meta_path.read_text(encoding="utf-8"))
    contract = validate_contract_metadata(dataset_meta.get("dp_contract", {}))
    state_variant = str(config["model"].get("state_variant", "force"))
    expected_contract = dp_contract_for_task_mode(
        str(config["task_mode"]),
        state_variant=state_variant,
    )
    if contract != expected_contract:
        raise ValueError("DP training task_mode does not match converted dataset")
    if dataset_meta.get("demonstration_mode") != config["task_mode"]:
        raise ValueError("DP training task_mode does not match demonstration_mode")

    output = repo_path(config["experiment"]["output_dir"])
    resume = bool(config["training"]["resume"])
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f"DP training output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    cfg = _compose_robotwin_config(config, dataset_meta)
    atomic_write_yaml(output / "resolved_wrapper_config.yaml", config)
    try:
        from omegaconf import OmegaConf

        atomic_write_yaml(
            output / "resolved_robotwin_config.yaml",
            OmegaConf.to_container(cfg, resolve=True),
        )
    except Exception:
        pass

    workspace_cls = hydra.utils.get_class(cfg._target_)
    workspace = workspace_cls(cfg, output_dir=str(output))
    console.print(
        f"🚀 DP training started · task={dataset_meta['environment_identity']['task_id']} "
        f"· episodes={dataset_meta['episode_count']} · output={output}"
    )
    previous_cwd = Path.cwd()
    os.chdir(output)
    try:
        workspace.run()
        saving_thread = getattr(workspace, "_saving_thread", None)
        if saving_thread is not None:
            saving_thread.join()
    finally:
        os.chdir(previous_cwd)
    checkpoint = output / "checkpoints" / "last.ckpt"
    latest_checkpoint = output / "checkpoints" / "latest.ckpt"
    workspace.save_checkpoint(path=checkpoint, use_thread=False)
    if latest_checkpoint.exists() or latest_checkpoint.is_symlink():
        latest_checkpoint.unlink()
    try:
        latest_checkpoint.hardlink_to(checkpoint)
    except OSError:
        latest_checkpoint.symlink_to(checkpoint.name)

    metadata = {
        "schema_version": contract.schema_version,
        "task_mode": config["task_mode"],
        "policy": "dp",
        "dp_contract": contract.to_metadata(),
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "checkpoint_step": int(getattr(workspace, "global_step", 0)),
        "checkpoint_epoch": int(getattr(workspace, "epoch", 0)),
        "environment_identity": dataset_meta["environment_identity"],
        "environment_config": dataset_meta["environment_config"],
        "effective_reset_contract": dataset_meta.get("effective_reset_contract"),
        "dataset_path": str(dataset_dir),
        "dataset_meta_sha256": canonical_hash(dataset_meta),
        "episode_count": int(dataset_meta["episode_count"]),
        "total_steps": int(dataset_meta["total_steps"]),
        "training_config_sha256": canonical_hash(config),
    }
    atomic_write_json(output / "checkpoint_meta.json", metadata)
    atomic_write_json(checkpoint.with_name(checkpoint.name + ".meta.json"), metadata)
    console.print(f"⭐ DP training completed · checkpoint={checkpoint}", style="success")
    return metadata


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--experiment-name")
    parser.add_argument("--device")
    parser.add_argument("--num-epochs", type=int)
    parser.add_argument("--max-train-steps", type=int)
    parser.add_argument("--checkpoint-every-epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--task")
    parser.add_argument("--profile")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    if any(
        value is not None
        for value in (args.task, args.profile, args.episodes, args.seed)
    ):
        if any(
            value is None
            for value in (args.task, args.profile, args.episodes, args.seed)
        ):
            parser.error(
                "--task, --profile, --episodes, and --seed must be provided together"
            )
        workflow = resolve_il_workflow(
            policy_directory="DP",
            task_id=args.task,
            profile_ref=args.profile,
            episode_count=args.episodes,
            seed=args.seed,
        )
        config["task_mode"] = workflow.task_mode
        config["experiment"]["seed"] = args.seed
        config["experiment"]["name"] = (
            f"{workflow.task_id}-{workflow.backend}-{workflow.profile}"
        )
        config["experiment"]["output_dir"] = str(workflow.training_run)
        config["dataset"]["directory"] = str(workflow.processed_dataset)
    if args.output_dir is not None:
        config["experiment"]["output_dir"] = str(args.output_dir)
    if args.dataset_dir is not None:
        config["dataset"]["directory"] = str(args.dataset_dir)
    if args.experiment_name is not None:
        config["experiment"]["name"] = args.experiment_name
    if args.device is not None:
        config["experiment"]["device"] = args.device
    if args.num_epochs is not None:
        config["training"]["num_epochs"] = args.num_epochs
    if args.max_train_steps is not None:
        config["training"]["max_train_steps"] = args.max_train_steps
    if args.checkpoint_every_epochs is not None:
        config["training"]["checkpoint_every_epochs"] = args.checkpoint_every_epochs
    if args.resume:
        config["training"]["resume"] = True
    validate_train(config)
    if args.validate_config:
        console.print("DP training configuration is valid", style="success")
        return
    metadata = train_dp(config)
    dataset_meta = json.loads(
        (
            repo_path(config["dataset"]["directory"]) / "dataset_meta.json"
        ).read_text(encoding="utf-8")
    )
    contract = validate_contract_metadata(dataset_meta.get("dp_contract", {}))
    state_variant = str(config["model"].get("state_variant", "force"))
    state_fields = [
        "eef_pos",
        "eef_quat_wxyz",
        "gripper_width",
    ]
    if state_variant == "force":
        state_fields.insert(2, "wrist_wrench_processed")
    package_checkpoint(
        policy_name="dp",
        native_weight=metadata["checkpoint_path"],
        run_directory=config["experiment"]["output_dir"],
        training_config=config,
        dataset_metadata=dataset_meta,
        prediction_horizon=int(config["model"]["n_action_steps"]),
        observation_requirements={
            "state_fields": state_fields,
            "image_fields": list(contract.camera_names),
        },
    )


if __name__ == "__main__":
    main()
