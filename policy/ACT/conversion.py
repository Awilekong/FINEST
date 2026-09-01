"""ACT-specific conversion from benchmark episodes to ACT v3 HDF5."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.common import array_sha256
from benchmark.common import EventCallback
from benchmark.common import atomic_write_json
from benchmark.common import atomic_write_yaml
from benchmark.common import canonical_hash
from benchmark.common import emit_event
from benchmark.common import prepare_staging_output
from benchmark.common import publish_staging_output
from benchmark.common import repo_path
from .contract import ACT_CONTRACT_V3
from .contract import ACT_CONTRACT_V4
from .contract import ACT_CONTRACT_V5
from .contract import ActContract
from .contract import act_contract_for_task_mode
from .contract import validate_contract_metadata
from .contract import validate_environment_identity
from .contract import validate_rollout_contract
from benchmark.contract import BENCHMARK_DATASET_CONTRACT_V1
from benchmark.contract import BENCHMARK_DATASET_CONTRACT_V2
from benchmark.contract import BENCHMARK_DATASET_CONTRACT_V3
from benchmark.contract import SINGLE_ARM_DELTA_POSE_6D
from benchmark.contract import SINGLE_ARM_DELTA_POSE_GRIPPER_7D
from policy.proprioception import tcp_pose_9d


def _decode_video(path: Path, length: int, contract: ActContract) -> np.ndarray:
    import av

    frames: list[np.ndarray] = []
    with av.open(str(path), mode="r") as container:
        for frame in container.decode(video=0):
            if len(frames) >= length:
                break
            frames.append(frame.to_ndarray(format="rgb24"))
    if len(frames) != length:
        raise ValueError(f"{path} decoded {len(frames)} frames, expected {length}")
    value = np.stack(frames).astype(np.uint8, copy=False)
    expected = (length, *contract.image_shape_hwc)
    if value.shape != expected:
        raise ValueError(f"{path} has image shape {value.shape}, expected {expected}")
    return value


def _assign_split(
    records: list[dict[str, Any]], ratio: float, seed: int, contract: ActContract
) -> dict[str, Any]:
    if not 0.0 < ratio <= 1.0:
        raise ValueError("train_ratio must be in (0, 1]")
    count = len(records)
    if ratio == 1.0:
        train_positions = set(range(count))
    else:
        train_count = int(count * ratio)
        if not 0 < train_count < count:
            raise ValueError("train_ratio creates an empty train or validation split")
        permutation = np.random.default_rng(seed).permutation(count)
        train_positions = {int(index) for index in permutation[:train_count]}
    for position, record in enumerate(records):
        record["split"] = "train" if position in train_positions else "validation"
    payload = {
        "schema_version": contract.schema_version,
        "seed": int(seed),
        "train_ratio": float(ratio),
        "by_episode": True,
        "episodes": records,
    }
    payload["split_sha256"] = canonical_hash(payload)
    return payload


def _write_hdf5(
    path: Path,
    *,
    state: np.ndarray,
    action: np.ndarray,
    images: dict[str, np.ndarray],
    record: dict[str, Any],
    compression_level: int,
    contract: ActContract,
) -> None:
    import h5py

    numeric_chunks = (min(64, len(state)),)
    with h5py.File(path, "w") as root:
        observations = root.create_group("observations")
        image_group = observations.create_group("images")
        observations.create_dataset(
            "state",
            data=state,
            chunks=(*numeric_chunks, state.shape[1]),
            compression="gzip",
            compression_opts=compression_level,
        )
        root.create_dataset(
            "action",
            data=action,
            chunks=(*numeric_chunks, action.shape[1]),
            compression="gzip",
            compression_opts=compression_level,
        )
        for camera, frames in images.items():
            image_group.create_dataset(
                camera,
                data=frames,
                chunks=(1, *frames.shape[1:]),
                compression="gzip",
                compression_opts=compression_level,
            )
        root.attrs["schema_version"] = contract.schema_version
        root.attrs["source_episode"] = record["source_episode"]
        root.attrs["capture_phase"] = contract.capture_phase
        root.attrs["action_target"] = contract.training_action_target


def convert_dataset(
    source_dir: Path,
    output_dir: Path,
    *,
    train_ratio: float,
    split_seed: int,
    task_mode: str | None = None,
    compression_level: int = 4,
    overwrite: bool = False,
    event_callback: EventCallback | None = None,
) -> dict[str, Any]:
    import zarr

    source_dir = repo_path(source_dir)
    output_dir = repo_path(output_dir)
    dataset_meta = json.loads((source_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    legacy_act_v3 = "act_contract" in dataset_meta
    if legacy_act_v3:
        if dataset_meta.get("schema_version") != ACT_CONTRACT_V3.schema_version:
            raise ValueError("Legacy raw ACT dataset is not schema v3")
        validate_contract_metadata(dataset_meta["act_contract"])
        raw_schema_version = ACT_CONTRACT_V3.schema_version
        capture_phase = ACT_CONTRACT_V3.capture_phase
        action_dataset_name = "action_applied_ema_6d"
        contract = ACT_CONTRACT_V3
    else:
        raw_version = int(dataset_meta.get("schema_version", -1))
        if raw_version == BENCHMARK_DATASET_CONTRACT_V1.schema_version:
            raw_contract = BENCHMARK_DATASET_CONTRACT_V1
            expected_action_spec = SINGLE_ARM_DELTA_POSE_6D
            action_dataset_name = "applied_action"
            contract = ACT_CONTRACT_V3
        elif raw_version == BENCHMARK_DATASET_CONTRACT_V2.schema_version:
            raw_contract = BENCHMARK_DATASET_CONTRACT_V2
            expected_action_spec = SINGLE_ARM_DELTA_POSE_GRIPPER_7D
            action_dataset_name = "demonstration_action"
            contract = ACT_CONTRACT_V4
            if dataset_meta.get("demonstration_mode") != "grasp_then_insert":
                raise ValueError("Raw v2 dataset must declare grasp_then_insert mode")
        elif raw_version == BENCHMARK_DATASET_CONTRACT_V3.schema_version:
            raw_contract = BENCHMARK_DATASET_CONTRACT_V3
            expected_action_spec = SINGLE_ARM_DELTA_POSE_GRIPPER_7D
            action_dataset_name = "demonstration_action"
            expected_task_mode = str(dataset_meta.get("demonstration_mode") or "")
            contract = act_contract_for_task_mode(expected_task_mode)
        else:
            raise ValueError(f"Unsupported InsertJoco raw schema v{raw_version}")
        if dataset_meta.get("benchmark_contract") != raw_contract.to_metadata():
            raise ValueError(
                f"Raw dataset does not implement InsertJoco v{raw_version} contract"
            )
        if dataset_meta.get("action_spec") != expected_action_spec.to_metadata():
            raise ValueError("Raw dataset action contract does not match its schema")
        raw_schema_version = raw_contract.schema_version
        capture_phase = raw_contract.capture_phase
    expected_task_mode = str(
        dataset_meta.get("demonstration_mode")
        or (
            "grasp_then_insert"
            if contract.policy_action_dim == 7
            else "insert_only"
        )
    )
    if task_mode is not None and task_mode != expected_task_mode:
        raise ValueError(
            f"ACT conversion task_mode={task_mode!r} does not match "
            f"raw dataset mode {expected_task_mode!r}"
        )
    validate_environment_identity(dataset_meta["environment_identity"])
    if canonical_hash(dataset_meta["environment_config"]) != dataset_meta[
        "environment_identity"
    ]["environment_sha256"]:
        raise ValueError("Raw ACT dataset environment config hash mismatch")
    manifest_path = source_dir / "manifest.jsonl"
    entries = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    success_entries = sorted(
        (entry for entry in entries if entry["status"] == "success"),
        key=lambda entry: entry["path"],
    )
    if not success_entries:
        raise ValueError(f"No successful expert episodes in {source_dir}")

    records = []
    rollout_contract: dict[str, Any] | None = None
    for episode_id, entry in enumerate(success_entries):
        expected_source = f"success/episode_{episode_id:06d}"
        if entry["path"] != expected_source:
            raise ValueError(
                f"Success episodes are not contiguous: expected {expected_source}"
            )
        meta_path = source_dir / entry["path"] / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        identity = dataset_meta["environment_identity"]
        expected_meta = {
            "schema_version": raw_schema_version,
            "attempt_index": int(entry["attempt_index"]),
            "seed": int(entry["seed"]),
            "stable_success": True,
            "stable_success_steps": int(dataset_meta["stable_success_steps"]),
            "capture_phase": capture_phase,
            "task_id": identity["task_id"],
            "task_variant": identity["task_variant"],
            "asset_id": identity["asset_id"],
        }
        mismatches = [
            key for key, value in expected_meta.items() if meta.get(key) != value
        ]
        if mismatches:
            raise ValueError(f"Raw episode metadata mismatch: {mismatches}")
        episode_rollout_contract = {
            "control_dt": float(meta["control_dt"]),
            "render_fps": int(meta["render_fps"]),
            "policy_observation_slices": meta["policy_observation_slices"],
            "actor_observation_dim": int(meta["actor_observation_dim"]),
            "action_ema_factor": float(meta["action_ema_factor"]),
            "action_ema_enabled": bool(meta["action_ema_enabled"]),
            "camera_fovy_degrees": meta["camera_fovy_degrees"],
        }
        validate_rollout_contract(episode_rollout_contract)
        if rollout_contract is None:
            rollout_contract = episode_rollout_contract
        elif canonical_hash(episode_rollout_contract) != canonical_hash(rollout_contract):
            raise ValueError("Raw episodes have different rollout contracts")
        length = int(meta["stable_success_step"]) + 1
        records.append(
            {
                "episode_id": episode_id,
                "source_episode": entry["path"],
                "attempt_index": int(entry["attempt_index"]),
                "environment_seed": int(entry["seed"]),
                "stable_success_step": int(meta["stable_success_step"]),
                "converted_length": length,
            }
        )
    split = _assign_split(records, train_ratio, split_seed, contract)
    staging = prepare_staging_output(output_dir, overwrite)
    episode_output = staging / "episodes"
    episode_output.mkdir()
    converted: list[dict[str, Any]] = []
    total_steps = 0
    emit_event(
        event_callback,
        "conversion_started",
        source=source_dir,
        output=output_dir,
        episodes=len(records),
    )
    try:
        for record in records:
            source_episode = source_dir / record["source_episode"]
            length = int(record["converted_length"])
            replay = zarr.open_group(str(source_episode / "replay.zarr"), mode="r")
            wrench = np.asarray(
                replay["data/wrist_wrench_processed"][:length], dtype=np.float32
            )
            if contract.schema_version == ACT_CONTRACT_V5.schema_version:
                proprio = tcp_pose_9d(
                    replay["data/eef_pos"][:length],
                    replay["data/eef_quat_wxyz"][:length],
                )
                gripper = np.asarray(
                    replay["data/gripper_width"][:length], dtype=np.float32
                )
                state = np.concatenate((proprio, wrench, gripper), axis=1)
            else:
                joint = np.asarray(
                    replay["data/joint_pos"][:length], dtype=np.float32
                )
                state = np.concatenate((joint, wrench), axis=1)
                if contract.schema_version == ACT_CONTRACT_V4.schema_version:
                    gripper = np.asarray(
                        replay["data/gripper_width"][:length], dtype=np.float32
                    )
                    state = np.concatenate((state, gripper), axis=1)
            action = np.asarray(
                replay[f"data/{action_dataset_name}"][:length], dtype=np.float32
            )
            if state.shape != (length, contract.state_dim):
                raise ValueError(f"Invalid ACT state in {source_episode}: {state.shape}")
            if action.shape != (length, contract.policy_action_dim):
                raise ValueError(f"Invalid ACT action in {source_episode}: {action.shape}")
            if not np.isfinite(state).all() or not np.isfinite(action).all():
                raise ValueError(f"Non-finite state/action in {source_episode}")
            frame_index = np.asarray(replay["data/frame_index"][:length]).reshape(-1)
            if not np.array_equal(frame_index, np.arange(length)):
                raise ValueError(f"Non-contiguous frames in {source_episode}")
            success = np.asarray(replay["data/success"][:length]).reshape(-1)
            stable_steps = int(dataset_meta["stable_success_steps"])
            if length < stable_steps or not success[-stable_steps:].all():
                raise ValueError(f"Episode does not end in stable success: {source_episode}")
            images = {
                camera: _decode_video(
                    source_episode / "videos" / f"{camera}.mp4", length, contract
                )
                for camera in contract.camera_names
            }
            target = episode_output / f"episode_{record['episode_id']:06d}.hdf5"
            _write_hdf5(
                target,
                state=state,
                action=action,
                images=images,
                record=record,
                compression_level=compression_level,
                contract=contract,
            )
            converted.append(
                {
                    **record,
                    "state_sha256": array_sha256(state),
                    "action_sha256": array_sha256(action),
                    **{
                        f"{camera}_sha256": array_sha256(frames)
                        for camera, frames in images.items()
                    },
                }
            )
            total_steps += length
            emit_event(
                event_callback,
                "conversion_episode_completed",
                episode_id=record["episode_id"],
                steps=length,
                completed=len(converted),
                episodes=len(records),
            )

        split["episodes"] = converted
        split["split_sha256"] = canonical_hash({key: value for key, value in split.items() if key != "split_sha256"})
        atomic_write_json(staging / "split.json", split)
        summary = {
            "schema_version": contract.schema_version,
            "act_contract": contract.to_metadata(),
            "environment_identity": dataset_meta["environment_identity"],
            "environment_config": dataset_meta["environment_config"],
            "effective_reset_contract": dataset_meta.get(
                "effective_reset_contract"
            ),
            "rollout_contract": rollout_contract,
            "source_dataset": str(source_dir),
            "source_dataset_meta_sha256": canonical_hash(dataset_meta),
            "expert_checkpoint_sha256": dataset_meta["expert_checkpoint_sha256"],
            "expert_params_sha256": dataset_meta["expert_params_sha256"],
            "vecnormalize_sha256": dataset_meta["vecnormalize_sha256"],
            "source_git_revision": dataset_meta.get("git_revision"),
            "source_git_dirty": dataset_meta.get("git_dirty"),
            "demonstration_mode": dataset_meta.get(
                "demonstration_mode", "insert_only"
            ),
            "task_mode": expected_task_mode,
            "episode_count": len(converted),
            "total_steps": total_steps,
            "split_sha256": split["split_sha256"],
        }
        atomic_write_json(staging / "dataset_meta.json", summary)
        atomic_write_yaml(staging / "conversion_config.yaml", {
            "source_dir": str(source_dir),
            "train_ratio": train_ratio,
            "split_seed": split_seed,
            "task_mode": expected_task_mode,
            "compression_level": compression_level,
        })
        publish_staging_output(staging, output_dir, overwrite)
        emit_event(event_callback, "conversion_completed", output=output_dir, **summary)
        return summary
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
