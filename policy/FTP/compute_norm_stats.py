"""Compute the official FTP-1 normalization assets for an InsertJoco Zarr dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from openpi.normalization import apply_norm_stats
import openpi.training.config as ftp_config
import openpi.training.data_loader as ftp_data_loader
from policy.FTP.config import load_train_config
from policy.FTP.contract import FTP1_ACTION_UAS_INDICES
from policy.FTP.contract import FTP1_STATE_UAS_INDICES
from policy.FTP.ftp1_config import DEFAULT_TRAIN_CONFIG
from policy.FTP.ftp1_config import build_train_config


def build_norm_config(config_path: Path) -> ftp_config.FTP1TrainConfig:
    """Build normalization from the same checked YAML used by training."""
    profile = load_train_config(config_path)
    return build_train_config(
        profile,
        world_size=1,
        batch_size=profile.normalization.batch_size,
        num_workers=profile.normalization.num_workers,
        val_num_workers=0,
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _summarize_split(
    dataset: Any, split: str, batch_size: int
) -> dict[str, Any] | None:
    if dataset is None:
        return None

    domains = []
    for domain_name, domain_dataset in zip(
        dataset.domain_list,
        dataset.domain_dataset_list,
        strict=True,
    ):
        episode_ids = {
            int(domain_dataset.episodes_idxs[index]) for index in domain_dataset.indices
        }
        frame_count = len(domain_dataset)
        domains.append(
            {
                "domain_name": domain_name,
                "tasks": len(domain_dataset.zarr_file_list),
                "trajectories": len(episode_ids),
                "frames": frame_count,
                "steps_per_epoch": (frame_count + batch_size - 1) // batch_size,
            }
        )

    frame_count = sum(domain["frames"] for domain in domains)
    return {
        "split_name": split,
        "batch_size": batch_size,
        "domains": domains,
        "total": {
            "tasks": sum(domain["tasks"] for domain in domains),
            "trajectories": sum(domain["trajectories"] for domain in domains),
            "frames": frame_count,
            "steps_per_epoch": (frame_count + batch_size - 1) // batch_size,
        },
    }


def _assert_finite_tree(value: Any, path: str = "params") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite_tree(item, f"{path}.{key}")
        return
    if isinstance(value, str):
        return
    array = np.asarray(value)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"Generated normalization values are not finite: {path}")


def _validate_generated_stats(train_dataset: Any) -> dict[str, Any]:
    if len(train_dataset.domain_dataset_list) != 1:
        raise ValueError("InsertJoco normalization validation requires exactly one domain")
    domain_dataset = train_dataset.domain_dataset_list[0]
    domain_stats = domain_dataset.norm_stats
    shared_stats = train_dataset.norm_stats
    if domain_stats is None or shared_stats is None:
        raise ValueError("Normalization stats were not loaded after generation")

    expected_state = list(FTP1_STATE_UAS_INDICES)
    expected_action = list(FTP1_ACTION_UAS_INDICES)
    if domain_stats["norm_dim"].get("state") != expected_state:
        raise ValueError(
            f"State norm dimensions differ from the fixed protocol: {domain_stats['norm_dim'].get('state')}"
        )
    if domain_stats["norm_dim"].get("actions") != expected_action:
        raise ValueError(
            f"Action norm dimensions differ from the fixed protocol: {domain_stats['norm_dim'].get('actions')}"
        )
    tactile_dims = domain_stats["norm_dim"].get("tactile", {})
    if tactile_dims != {"FrankaTorque_state_6": list(range(6))}:
        raise ValueError(f"Unexpected tactile normalization dimensions: {tactile_dims}")
    if any(shared_stats[key] for key in ("params", "norm_dim", "data_dim")):
        raise ValueError("Shared stats must be empty when independent_norm_mode=all")
    _assert_finite_tree(domain_stats["params"])

    train_dataset.set_skip_normalization(True)
    raw = train_dataset[0]
    train_dataset.set_skip_normalization(False)
    normalized = train_dataset[0]
    reconstructed = apply_norm_stats(
        normalized,
        shared_stats,
        unnormalize=True,
        use_keys=["state", "actions", "tactile"],
    )
    reconstructed = apply_norm_stats(
        reconstructed,
        domain_stats,
        unnormalize=True,
        use_keys=["state", "actions", "tactile"],
    )
    for key in ("state", "actions"):
        np.testing.assert_allclose(reconstructed[key], raw[key], atol=1.0e-5, rtol=1.0e-5)
    tactile_key = "right_tactile_grippertorque"
    np.testing.assert_allclose(
        reconstructed["tactile"][tactile_key],
        raw["tactile"][tactile_key],
        atol=1.0e-5,
        rtol=1.0e-5,
    )
    if not np.any(np.abs(normalized["state"] - raw["state"]) > 1.0e-6):
        raise ValueError("Loaded stats did not change the active state values")
    if not np.any(np.abs(normalized["actions"] - raw["actions"]) > 1.0e-6):
        raise ValueError("Loaded stats did not change the active action values")
    if not np.any(
        np.abs(normalized["tactile"][tactile_key] - raw["tactile"][tactile_key])
        > 1.0e-6
    ):
        raise ValueError("Loaded stats did not change the tactile values")

    return {
        "state_norm_dim": expected_state,
        "action_norm_dim": expected_action,
        "tactile_norm_dim": tactile_dims,
        "shared_stats_empty": True,
        "roundtrip_sample_index": 0,
        "roundtrip_atol": 1.0e-5,
        "roundtrip_rtol": 1.0e-5,
    }


def main(config: ftp_config.TrainConfig) -> None:
    """Generate stats using the same loader and UAS construction used for training."""
    if not isinstance(config, ftp_config.FTP1TrainConfig):
        raise TypeError("Normalization requires the FTP-1 train configuration")
    config.finalize_config()

    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.repo_id is None:
        raise ValueError("FTP-1 normalization requires repo_id")

    output_dir = Path(config.assets_dirs) / data_config.repo_id
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing normalization assets: {output_dir}"
        )
    output_dir.mkdir(parents=True)

    train_dataset, val_dataset = ftp_data_loader.create_torch_dataset(
        data_config,
        config.model.action_horizon,
        config.model,
    )
    train_stats = _summarize_split(train_dataset, "TRAIN", config.batch_size)
    val_stats = _summarize_split(val_dataset, "VAL", config.batch_size)

    train_dataset.generate_norm_stats(
        batch_size=config.norm_batch_size,
        independent_norm_mode=config.independent_norm_mode,
        norm_time_dim=config.norm_time_dim,
        norm_type=config.norm_type,
        sample_ratio=config.norm_sample_ratio,
        num_workers=config.norm_num_workers,
        image_tactile_norm_mode=config.norm_image_tactile_mode,
        image_channel_pool_max_size=config.norm_image_channel_pool_max_size,
        image_channel_batch_samples=config.norm_image_channel_batch_samples,
    )
    train_dataset.load_norm_stats(
        independent_norm_mode=config.independent_norm_mode,
        norm_time_dim=config.norm_time_dim,
        norm_type=config.norm_type,
    )
    validation = _validate_generated_stats(train_dataset)

    contact_stats = None
    if not config.skip_contact_detection:
        contact_stats = train_dataset.generate_contact_detection_thresholds()
    action_group_stats = train_dataset.generate_action_group_frequency_stats(
        batch_size=config.norm_batch_size,
        sample_ratio=config.norm_sample_ratio,
        num_workers=config.norm_num_workers,
        split="train",
    )
    train_dataset.generate_tactile_input_config()

    norm_snapshot = ftp_config.get_norm_params_snapshot(config)
    if norm_snapshot is not None:
        (output_dir / "norm_params_snapshot.json").write_text(
            json.dumps(_jsonable(norm_snapshot), indent=2),
            encoding="utf-8",
        )

    stats_document = {
        "repo_id": data_config.repo_id,
        "assets_directory": str(data_config.assets_dirs),
        "normalization_config": {
            "norm_time_dim": config.norm_time_dim,
            "norm_type": config.norm_type,
            "independent_norm_mode": config.independent_norm_mode,
            "norm_sample_ratio": config.norm_sample_ratio,
            "norm_batch_size": config.norm_batch_size,
            "norm_num_workers": config.norm_num_workers,
            "contact_detection_threshold_k": config.contact_detection_threshold_k,
        },
        "train_split": train_stats,
        "val_split": val_stats,
        "contact_detection_thresholds": contact_stats,
        "action_group_frequency_stats": action_group_stats,
        "action_group_frequency_stats_path": str(
            train_dataset.default_action_group_frequency_stats_path
        ),
        "normalization_validation": validation,
    }
    (output_dir / "dataset_stats.json").write_text(
        json.dumps(_jsonable(stats_document), indent=2),
        encoding="utf-8",
    )

    _, reloaded_val_dataset = ftp_data_loader.create_torch_dataset(
        data_config,
        config.model.action_horizon,
        config.model,
    )
    if reloaded_val_dataset is not None:
        reloaded_val_dataset.load_norm_stats(
            independent_norm_mode=config.independent_norm_mode,
            norm_time_dim=config.norm_time_dim,
            norm_type=config.norm_type,
        )

    print(f"FTP-1 normalization assets: {output_dir}")
    print(f"Train frames: {train_stats['total']['frames']}")
    print(f"Validation frames: {val_stats['total']['frames'] if val_stats else 0}")


def _run_cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG)
    parser.add_argument("--validate-config", action="store_true")
    args = parser.parse_args()
    config = build_norm_config(args.config)
    if args.validate_config:
        print(f"FTP-1 normalization config is valid: {args.config.resolve()}")
        print(
            f"repo_id={config.repo_id}, batch_size={config.norm_batch_size}, "
            f"sample_ratio={config.norm_sample_ratio}, "
            f"num_workers={config.norm_num_workers}"
        )
        return
    main(config)


if __name__ == "__main__":
    _run_cli()
