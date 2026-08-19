"""Audit the Circle-2mm Zarr and its FTP-1 loader-derived training tensors."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import zarr

from openpi.models_pytorch.ftp1_model_config import FTP1_ACTION_HORIZON
from openpi.models_pytorch.ftp1_model_config import FTP1_RESERVED_ACTION_DIM
from openpi.models_pytorch.ftp1_model_config import FTP1_SINGLE_ARM_ACTION_REP_DIM
import openpi.training.config as ftp_config
import openpi.training.data_loader as ftp_data_loader
from policy.FTP.contract import FTP1_ACTION_UAS_INDICES
from policy.FTP.contract import FTP1_STATE_UAS_INDICES
from policy.FTP.contract import FTP1_ZARR_CONTRACT_V2
from policy.FTP.ftp1_config import build_train_config
from policy.FTP.ftp1_config import load_default_train_config


EXPECTED_FRAMES = 17_603
EXPECTED_EPISODES = 100
EXPECTED_ACTION_DIM = 120
EXPECTED_ACTIVE_ACTION_UAS = FTP1_ACTION_UAS_INDICES
EXPECTED_ACTIVE_STATE_UAS = FTP1_STATE_UAS_INDICES
DEFAULT_PROBE_INDICES = (0, 1, 1847, 8801, EXPECTED_FRAMES - 2, EXPECTED_FRAMES - 1)
INSERTJOCO_TRAIN_CONFIG = load_default_train_config()
REPO_ID = INSERTJOCO_TRAIN_CONFIG.dataset.repo_id
ZARR_PATH = Path(INSERTJOCO_TRAIN_CONFIG.dataset.zarr_path)


def _hash_array(value: Any) -> dict[str, Any]:
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("utf-8"))
    digest.update(str(array.shape).encode("utf-8"))
    digest.update(array.tobytes())
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": digest.hexdigest(),
    }


def _assert_finite(name: str, value: Any) -> None:
    array = np.asarray(value)
    if np.issubdtype(array.dtype, np.number) and not np.all(np.isfinite(array)):
        raise ValueError(f"Non-finite values found in {name}")


def _audit_raw_zarr(path: Path) -> dict[str, Any]:
    root = zarr.open_group(str(path), mode="r")
    data = root["data"]
    episode_ends = np.asarray(root["meta/episode_ends"][:], dtype=np.int64)
    actual_keys = set(data.array_keys())
    expected_keys = set(FTP1_ZARR_CONTRACT_V2.data_keys)
    if actual_keys != expected_keys:
        raise ValueError(
            f"Zarr keys differ: missing={sorted(expected_keys - actual_keys)}, "
            f"extra={sorted(actual_keys - expected_keys)}"
        )
    if episode_ends.shape != (EXPECTED_EPISODES,):
        raise ValueError(f"Expected {EXPECTED_EPISODES} episodes, got {episode_ends.shape}")
    if episode_ends[-1] != EXPECTED_FRAMES or np.any(np.diff(episode_ends) <= 0):
        raise ValueError("episode_ends are not strictly increasing to the expected frame count")

    expected_shapes = {
        "camera_ego_rgb": (EXPECTED_FRAMES, 224, 224, 3),
        "right_wrist_camera_rgb": (EXPECTED_FRAMES, 224, 224, 3),
        "right_wrist_pose": (EXPECTED_FRAMES, 6),
        "right_arm_joints": (EXPECTED_FRAMES, 7),
        "right_hand_joints": (EXPECTED_FRAMES, 1),
        "right_hand_joints_idx": (EXPECTED_FRAMES, 1),
        "right_tactile_data_grippertorque": (EXPECTED_FRAMES, 1, 6),
        "right_tactile_area_grippertorque": (EXPECTED_FRAMES, 1),
        "right_tactile_sensor_grippertorque": (EXPECTED_FRAMES,),
        "right_tactile_type_grippertorque": (EXPECTED_FRAMES,),
        "sub_task_instruction": (EXPECTED_FRAMES,),
        "timestamps": (EXPECTED_FRAMES,),
    }
    for key, expected_shape in expected_shapes.items():
        if data[key].shape != expected_shape:
            raise ValueError(f"{key}: expected shape {expected_shape}, got {data[key].shape}")

    for key in (
        "right_wrist_pose",
        "right_arm_joints",
        "right_hand_joints",
        "right_tactile_data_grippertorque",
        "timestamps",
    ):
        _assert_finite(key, data[key][:])

    constant_checks = {
        "right_hand_joints_idx": (28, data["right_hand_joints_idx"][:]),
        "right_tactile_area_grippertorque": (
            15,
            data["right_tactile_area_grippertorque"][:],
        ),
        "right_tactile_sensor_grippertorque": (
            "FrankaTorque",
            data["right_tactile_sensor_grippertorque"][:],
        ),
        "right_tactile_type_grippertorque": (
            "state",
            data["right_tactile_type_grippertorque"][:],
        ),
        "sub_task_instruction": (
            FTP1_ZARR_CONTRACT_V2.task_instruction,
            data["sub_task_instruction"][:],
        ),
    }
    for key, (expected, values) in constant_checks.items():
        if not np.all(values == expected):
            raise ValueError(f"{key} is not uniformly {expected!r}")

    starts = np.concatenate((np.array([0]), episode_ends[:-1]))
    timestamps = np.asarray(data["timestamps"][:])
    for episode_index, (start, end) in enumerate(zip(starts, episode_ends, strict=True)):
        episode_timestamps = timestamps[start:end]
        if not np.isclose(episode_timestamps[0], 0.0, atol=1e-9):
            raise ValueError(f"episode {episode_index} does not start at timestamp zero")
        if episode_timestamps.size > 1 and not np.allclose(
            np.diff(episode_timestamps),
            FTP1_ZARR_CONTRACT_V2.control_dt,
            atol=1e-9,
        ):
            raise ValueError(f"episode {episode_index} timestamp spacing is not 0.02 s")

    episode_lengths = np.diff(np.concatenate((np.array([0]), episode_ends)))
    return {
        "path": str(path.resolve()),
        "frames": EXPECTED_FRAMES,
        "episodes": EXPECTED_EPISODES,
        "episode_length_min": int(episode_lengths.min()),
        "episode_length_max": int(episode_lengths.max()),
        "keys": sorted(actual_keys),
    }


def _load_dataset() -> tuple[Any, Any, ftp_config.FTP1TrainConfig]:
    config = build_train_config(
        INSERTJOCO_TRAIN_CONFIG,
        batch_size=1,
        num_workers=0,
        val_num_workers=0,
    )
    expected_dim = 2 * FTP1_SINGLE_ARM_ACTION_REP_DIM + 9 + FTP1_RESERVED_ACTION_DIM
    if config.model.action_dim != EXPECTED_ACTION_DIM or expected_dim != EXPECTED_ACTION_DIM:
        raise ValueError(f"FTP-1 action_dim is not {EXPECTED_ACTION_DIM}")
    if config.model.action_horizon != FTP1_ACTION_HORIZON:
        raise ValueError(f"FTP-1 action_horizon is not {FTP1_ACTION_HORIZON}")

    snapshot_path = config.assets_dirs / REPO_ID / "norm_params_snapshot.json"
    saved_snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    current_snapshot = ftp_config.get_norm_params_snapshot(config)
    if current_snapshot is None:
        raise TypeError("No FTP-1 normalization snapshot was constructed")
    differences = ftp_config.check_norm_params_snapshot_matches(
        saved_snapshot,
        current_snapshot,
    )
    if differences:
        raise ValueError("Normalization contract mismatch:\n" + "\n".join(differences))

    data_config = config.data.create(config.assets_dirs, config.model)
    train_dataset, val_dataset = ftp_data_loader.create_torch_dataset(
        data_config,
        config.model.action_horizon,
        config.model,
    )
    train_dataset.load_norm_stats(
        independent_norm_mode=config.independent_norm_mode,
        norm_time_dim=config.norm_time_dim,
        norm_type=config.norm_type,
    )
    if len(train_dataset) != EXPECTED_FRAMES:
        raise ValueError(f"FTP-1 loader expected {EXPECTED_FRAMES} samples, got {len(train_dataset)}")
    if val_dataset is not None and len(val_dataset) != 0:
        raise ValueError(f"Expected an empty validation split, got {len(val_dataset)} samples")
    return train_dataset, val_dataset, config


def _validate_sample(sample: dict[str, Any], index: int) -> tuple[int, ...]:
    expected_images = {"camera_ego_rgb_0", "right_wrist_camera_rgb_0"}
    if set(sample["image"]) != expected_images:
        raise ValueError(f"sample {index}: image keys are {sorted(sample['image'])}")
    if sample["state"].shape != (1, EXPECTED_ACTION_DIM):
        raise ValueError(f"sample {index}: invalid state shape {sample['state'].shape}")
    if sample["state_dim_mask"].shape != (1, EXPECTED_ACTION_DIM):
        raise ValueError(
            f"sample {index}: invalid state_dim_mask shape {sample['state_dim_mask'].shape}"
        )
    if sample["actions"].shape != (FTP1_ACTION_HORIZON, EXPECTED_ACTION_DIM):
        raise ValueError(f"sample {index}: invalid actions shape {sample['actions'].shape}")
    if sample["action_mask"].shape != (FTP1_ACTION_HORIZON, EXPECTED_ACTION_DIM):
        raise ValueError(f"sample {index}: invalid action_mask shape {sample['action_mask'].shape}")
    tactile_keys = set(sample["tactile"])
    if tactile_keys != {"right_tactile_grippertorque"}:
        raise ValueError(f"sample {index}: tactile keys are {sorted(tactile_keys)}")
    if sample["tactile"]["right_tactile_grippertorque"].shape != (1, 1, 6):
        raise ValueError(f"sample {index}: invalid tactile shape")
    tactile_area = np.asarray(
        sample["tactile_function_area"]["right_tactile_grippertorque"]
    )
    if tactile_area.shape != (1,) or tactile_area[0] != 15:
        raise ValueError(f"sample {index}: tactile function area is not 15")
    if sample["tactile_sensor"]["right_tactile_grippertorque"] != "FrankaTorque":
        raise ValueError(f"sample {index}: tactile sensor is not FrankaTorque")
    if sample["tactile_type"]["right_tactile_grippertorque"] != "state":
        raise ValueError(f"sample {index}: tactile type is not state")

    for key in ("state", "actions", "action_mask"):
        _assert_finite(f"sample {index} {key}", sample[key])
    for key, value in sample["tactile"].items():
        _assert_finite(f"sample {index} tactile {key}", value)
    active_action = tuple(
        np.flatnonzero(np.any(np.asarray(sample["action_mask"]) > 0, axis=0)).tolist()
    )
    active_state = tuple(
        np.flatnonzero(np.any(np.asarray(sample["state_dim_mask"]), axis=0)).tolist()
    )
    if active_action != EXPECTED_ACTIVE_ACTION_UAS:
        raise ValueError(f"sample {index}: active action UAS dimensions are {active_action}")
    if active_state != EXPECTED_ACTIVE_STATE_UAS:
        raise ValueError(f"sample {index}: active state UAS dimensions are {active_state}")
    inactive_state = np.ones(EXPECTED_ACTION_DIM, dtype=np.bool_)
    inactive_state[list(EXPECTED_ACTIVE_STATE_UAS)] = False
    inactive_action = np.ones(EXPECTED_ACTION_DIM, dtype=np.bool_)
    inactive_action[list(EXPECTED_ACTIVE_ACTION_UAS)] = False
    if np.any(np.asarray(sample["state"])[..., inactive_state] != 0):
        raise ValueError(f"sample {index}: inactive state UAS dimensions are not zero")
    if np.any(np.asarray(sample["actions"])[..., inactive_action] != 0):
        raise ValueError(f"sample {index}: inactive action UAS dimensions are not zero")
    return active_action


def _probe_samples(train_dataset: Any, indices: tuple[int, ...]) -> dict[str, Any]:
    probes: dict[str, Any] = {}
    for index in indices:
        sample = train_dataset[index]
        _validate_sample(sample, index)
        probes[str(index)] = {
            "state": _hash_array(sample["state"]),
            "state_dim_mask": _hash_array(sample["state_dim_mask"]),
            "actions": _hash_array(sample["actions"]),
            "action_mask": _hash_array(sample["action_mask"]),
            "camera_ego_rgb_0": _hash_array(sample["image"]["camera_ego_rgb_0"]),
            "right_wrist_camera_rgb_0": _hash_array(
                sample["image"]["right_wrist_camera_rgb_0"]
            ),
            "right_tactile_grippertorque": _hash_array(
                sample["tactile"]["right_tactile_grippertorque"]
            ),
            "prompt": sample["prompt"],
        }
    return probes


def _full_loader_scan(train_dataset: Any) -> dict[str, Any]:
    train_dataset.set_ignore_rgb(True)
    active_action_uas: set[int] = set()
    active_state_uas: set[int] = set()
    inactive_action = np.ones(EXPECTED_ACTION_DIM, dtype=np.bool_)
    inactive_action[list(EXPECTED_ACTIVE_ACTION_UAS)] = False
    inactive_state = np.ones(EXPECTED_ACTION_DIM, dtype=np.bool_)
    inactive_state[list(EXPECTED_ACTIVE_STATE_UAS)] = False
    for index in range(len(train_dataset)):
        sample = train_dataset[index]
        for key in ("state", "actions", "action_mask"):
            _assert_finite(f"sample {index} {key}", sample[key])
        for key, value in sample["tactile"].items():
            _assert_finite(f"sample {index} tactile {key}", value)
        sample_active_action = tuple(
            np.flatnonzero(
                np.any(np.asarray(sample["action_mask"]) > 0, axis=0)
            ).tolist()
        )
        sample_active_state = tuple(
            np.flatnonzero(
                np.any(np.asarray(sample["state_dim_mask"]), axis=0)
            ).tolist()
        )
        if sample_active_action != EXPECTED_ACTIVE_ACTION_UAS:
            raise ValueError(
                f"sample {index}: active action UAS dimensions are {sample_active_action}"
            )
        if sample_active_state != EXPECTED_ACTIVE_STATE_UAS:
            raise ValueError(
                f"sample {index}: active state UAS dimensions are {sample_active_state}"
            )
        active_action_uas.update(sample_active_action)
        active_state_uas.update(sample_active_state)
        if np.any(np.asarray(sample["actions"])[..., inactive_action] != 0):
            raise ValueError(f"sample {index}: inactive action UAS dimensions are not zero")
        if np.any(np.asarray(sample["state"])[..., inactive_state] != 0):
            raise ValueError(f"sample {index}: inactive state UAS dimensions are not zero")
        if index and index % 2000 == 0:
            print(f"FTP-1 loader scan: {index}/{len(train_dataset)}", flush=True)
    active_action = tuple(sorted(active_action_uas))
    active_state = tuple(sorted(active_state_uas))
    if active_action != EXPECTED_ACTIVE_ACTION_UAS:
        raise ValueError(f"Full scan active action UAS dimensions are {active_action}")
    if active_state != EXPECTED_ACTIVE_STATE_UAS:
        raise ValueError(f"Full scan active state UAS dimensions are {active_state}")
    return {
        "samples_scanned": len(train_dataset),
        "all_numeric_tensors_finite": True,
        "active_action_uas_indices": list(active_action),
        "active_state_uas_indices": list(active_state),
    }


def _model_ready_batch(config: ftp_config.FTP1TrainConfig) -> dict[str, Any]:
    data_config = config.data.create(config.assets_dirs, config.model)
    train_loader, val_loader = ftp_data_loader.create_torch_data_loader(
        data_config,
        model_config=config.model,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        shuffle=False,
        num_batches=1,
        num_workers=config.num_workers,
        val_num_workers=config.val_num_workers,
        seed=config.seed,
        framework="pytorch",
        domain_batch_split=True,
        load_zarr_norm_stats=True,
    )
    observation, actions = next(iter(train_loader))
    if actions.shape != (1, FTP1_ACTION_HORIZON, EXPECTED_ACTION_DIM):
        raise ValueError(f"Model-ready actions have invalid shape {tuple(actions.shape)}")
    if val_loader is not None:
        raise ValueError("Validation loader should be absent for the frozen 100/0 split")
    return {
        "actions": _hash_array(actions.numpy()),
        "state_shape": list(observation.state.shape),
        "tokenized_prompt_shape": list(observation.tokenized_prompt.shape),
        "image_keys": sorted(observation.images),
        "tactile_keys": sorted(observation.tactiles),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-loader-scan", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    raw_report = _audit_raw_zarr(ZARR_PATH)
    train_dataset, val_dataset, config = _load_dataset()
    report = {
        "status": "passed",
        "openpi_source": str(Path(ftp_data_loader.__file__).resolve()),
        "raw_zarr": raw_report,
        "ftp1_loader": {
            "train_samples": len(train_dataset),
            "validation_samples": 0 if val_dataset is None else len(val_dataset),
            "action_dim": config.model.action_dim,
            "action_horizon": config.model.action_horizon,
            "probe_indices": list(DEFAULT_PROBE_INDICES),
            "probes": _probe_samples(train_dataset, DEFAULT_PROBE_INDICES),
            "model_ready_batch": _model_ready_batch(config),
        },
    }
    if args.full_loader_scan:
        report["ftp1_loader"]["full_scan"] = _full_loader_scan(train_dataset)

    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
