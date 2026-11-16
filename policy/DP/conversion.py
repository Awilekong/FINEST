"""Convert InsertJoco successful expert episodes into RoboTwin DP Zarr."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.common import EventCallback
from benchmark.common import atomic_write_json
from benchmark.common import atomic_write_yaml
from benchmark.common import canonical_hash
from benchmark.common import emit_event
from benchmark.common import prepare_staging_output
from benchmark.common import publish_staging_output
from benchmark.common import repo_path
from benchmark.contract import BENCHMARK_DATASET_CONTRACT_V1
from benchmark.contract import BENCHMARK_DATASET_CONTRACT_V2
from benchmark.contract import BENCHMARK_DATASET_CONTRACT_V3
from benchmark.contract import SINGLE_ARM_DELTA_POSE_6D
from benchmark.contract import SINGLE_ARM_DELTA_POSE_GRIPPER_7D
from .contract import DP_CONTRACT_V1, DpContract, dp_contract_for_task_mode
from policy.proprioception import tcp_pose_9d


def _decode_video(
    path: Path,
    length: int,
    *,
    height: int,
    width: int,
) -> np.ndarray:
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {path}")
    frames: list[np.ndarray] = []
    try:
        while len(frames) < length:
            ok, bgr = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[:2] != (height, width):
                rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
            frames.append(rgb)
    finally:
        capture.release()
    if len(frames) != length:
        raise ValueError(f"{path} decoded {len(frames)} frames, expected {length}")
    value = np.stack(frames).astype(np.uint8, copy=False)
    expected = (length, height, width, 3)
    if value.shape != expected:
        raise ValueError(f"{path} has image shape {value.shape}, expected {expected}")
    return value


_decode_front_video = _decode_video


def _success_entries(source_dir: Path) -> list[dict[str, Any]]:
    manifest = source_dir / "manifest.jsonl"
    entries = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    success = sorted(
        (entry for entry in entries if entry.get("status") == "success"),
        key=lambda entry: str(entry["path"]),
    )
    if not success:
        raise ValueError(f"No successful expert episodes in {source_dir}")
    for episode_id, entry in enumerate(success):
        expected = f"success/episode_{episode_id:06d}"
        if entry.get("path") != expected:
            raise ValueError(
                f"Success episodes are not contiguous: expected {expected}, "
                f"got {entry.get('path')!r}"
            )
    return success


def _validate_source_metadata(
    dataset_meta: dict[str, Any],
    contract: DpContract = DP_CONTRACT_V1,
    *,
    task_mode: str | None = None,
) -> None:
    raw_version = int(dataset_meta.get("schema_version", -1))
    benchmark_contract = {
        1: BENCHMARK_DATASET_CONTRACT_V1,
        2: BENCHMARK_DATASET_CONTRACT_V2,
        3: BENCHMARK_DATASET_CONTRACT_V3,
    }.get(raw_version)
    if benchmark_contract is None:
        raise ValueError("Unsupported raw dataset schema for DP")
    action_spec = (
        SINGLE_ARM_DELTA_POSE_6D
        if contract.action_dim == 6
        else SINGLE_ARM_DELTA_POSE_GRIPPER_7D
    )
    expected_task_mode = task_mode or (
        "insert_only" if contract.schema_version == 1 else "grasp_then_insert"
    )
    if int(dataset_meta.get("schema_version", -1)) != benchmark_contract.schema_version:
        raise ValueError("Raw dataset schema does not match DP task_mode")
    if dataset_meta.get("benchmark_contract") != benchmark_contract.to_metadata():
        raise ValueError("Raw dataset does not implement the selected InsertJoco contract")
    if dataset_meta.get("action_spec") != action_spec.to_metadata():
        raise ValueError("Raw dataset action contract does not match DP task_mode")
    if dataset_meta.get("demonstration_mode", "insert_only") != expected_task_mode:
        raise ValueError("Raw dataset demonstration_mode does not match DP task_mode")
    identity = dataset_meta.get("environment_identity")
    environment = dataset_meta.get("environment_config")
    if not isinstance(identity, dict) or not isinstance(environment, dict):
        raise ValueError("Raw dataset must declare environment identity and config")
    if not identity.get("task_id") or not identity.get("environment_sha256"):
        raise ValueError("Raw dataset environment identity is incomplete")
    if canonical_hash(environment) != identity["environment_sha256"]:
        raise ValueError("Raw dataset environment config hash mismatch")


def _create_arrays(
    root: Any,
    *,
    height: int,
    width: int,
    compression_level: int,
    contract: DpContract = DP_CONTRACT_V1,
) -> dict[str, Any]:
    import numcodecs

    compressor = numcodecs.Blosc(
        cname="zstd",
        clevel=int(compression_level),
        shuffle=numcodecs.Blosc.BITSHUFFLE,
    )
    data = root.create_group("data")
    meta = root.create_group("meta")
    arrays = {
        "state": data.create_dataset(
            "state",
            shape=(0, contract.state_dim),
            chunks=(1024, contract.state_dim),
            dtype="float32",
            compressor=compressor,
            overwrite=True,
        ),
        "action": data.create_dataset(
            "action",
            shape=(0, contract.action_dim),
            chunks=(1024, contract.action_dim),
            dtype="float32",
            compressor=compressor,
            overwrite=True,
        ),
        "meta_group": meta,
        "compressor": compressor,
    }
    for dataset_camera_key in contract.dataset_camera_keys:
        arrays[dataset_camera_key] = data.create_dataset(
            dataset_camera_key,
            shape=(0, height, width, 3),
            chunks=(1, height, width, 3),
            dtype="uint8",
            compressor=compressor,
            overwrite=True,
        )
    return arrays


def _append(array: Any, value: np.ndarray) -> tuple[int, int]:
    start = int(array.shape[0])
    end = start + int(value.shape[0])
    array.resize((end, *array.shape[1:]))
    array[start:end] = value
    return start, end


def convert_dataset(
    source_dir: Path,
    output_dir: Path,
    *,
    image_height: int = DP_CONTRACT_V1.image_height,
    image_width: int = DP_CONTRACT_V1.image_width,
    compression_level: int = 3,
    overwrite: bool = False,
    event_callback: EventCallback | None = None,
    task_mode: str = "insert_only",
) -> dict[str, Any]:
    import zarr

    contract = dp_contract_for_task_mode(task_mode)
    benchmark_contract = BENCHMARK_DATASET_CONTRACT_V3
    source_dir = repo_path(source_dir)
    output_dir = repo_path(output_dir)
    dataset_meta = json.loads((source_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    _validate_source_metadata(dataset_meta, contract, task_mode=task_mode)
    if (image_height, image_width) != (
        contract.image_height,
        contract.image_width,
    ):
        raise ValueError(
            "DP v1 image size is frozen at "
            f"{contract.image_height}x{contract.image_width}"
        )
    success_entries = _success_entries(source_dir)
    staging = prepare_staging_output(output_dir, overwrite)
    converted: list[dict[str, Any]] = []
    episode_ends: list[int] = []
    total_steps = 0
    rollout_contract: dict[str, Any] | None = None
    emit_event(
        event_callback,
        "conversion_started",
        source=source_dir,
        output=output_dir,
        episodes=len(success_entries),
    )
    try:
        root = zarr.open_group(str(staging), mode="w")
        arrays = _create_arrays(
            root,
            height=image_height,
            width=image_width,
            compression_level=compression_level,
            contract=contract,
        )
        for episode_id, entry in enumerate(success_entries):
            source_episode = source_dir / str(entry["path"])
            meta = json.loads((source_episode / "meta.json").read_text(encoding="utf-8"))
            expected = {
                "schema_version": benchmark_contract.schema_version,
                "attempt_index": int(entry["attempt_index"]),
                "seed": int(entry["seed"]),
                "stable_success": True,
                "capture_phase": benchmark_contract.capture_phase,
                "task_id": dataset_meta["environment_identity"]["task_id"],
            }
            mismatches = [key for key, value in expected.items() if meta.get(key) != value]
            if mismatches:
                raise ValueError(f"Raw episode metadata mismatch: {mismatches}")
            this_rollout = {
                "control_dt": float(meta["control_dt"]),
                "render_fps": int(meta["render_fps"]),
                "policy_observation_slices": meta["policy_observation_slices"],
                "actor_observation_dim": int(meta["actor_observation_dim"]),
                "action_ema_factor": float(meta["action_ema_factor"]),
                "action_ema_enabled": bool(meta["action_ema_enabled"]),
                "camera_fovy_degrees": meta["camera_fovy_degrees"],
            }
            if this_rollout["action_ema_enabled"] is not True:
                raise ValueError("DP expert collection must record environment action EMA")
            if rollout_contract is None:
                rollout_contract = this_rollout
            elif canonical_hash(rollout_contract) != canonical_hash(this_rollout):
                raise ValueError("Raw episodes have different rollout contracts")

            length = int(meta["stable_success_step"]) + 1
            replay = zarr.open_group(str(source_episode / "replay.zarr"), mode="r")
            proprio = tcp_pose_9d(
                replay["data/eef_pos"][:length],
                replay["data/eef_quat_wxyz"][:length],
            )
            wrench = np.asarray(
                replay["data/wrist_wrench_processed"][:length], dtype=np.float32
            )
            gripper = np.asarray(
                replay["data/gripper_width"][:length], dtype=np.float32
            )
            state = np.concatenate((proprio, wrench, gripper), axis=1)
            action = np.asarray(
                replay[f"data/{contract.training_action_target}"][:length],
                dtype=np.float32,
            )
            if state.shape != (length, contract.state_dim):
                raise ValueError(f"Invalid DP state in {source_episode}: {state.shape}")
            if action.shape != (length, contract.action_dim):
                raise ValueError(f"Invalid DP action in {source_episode}: {action.shape}")
            if not np.isfinite(state).all() or not np.isfinite(action).all():
                raise ValueError(f"Non-finite state/action in {source_episode}")
            frame_index = np.asarray(replay["data/frame_index"][:length]).reshape(-1)
            if not np.array_equal(frame_index, np.arange(length)):
                raise ValueError(f"Non-contiguous frames in {source_episode}")
            success = np.asarray(replay["data/success"][:length]).reshape(-1)
            stable_steps = int(dataset_meta["stable_success_steps"])
            if length < stable_steps or not success[-stable_steps:].all():
                raise ValueError(f"Episode does not end in stable success: {source_episode}")
            camera_names = set(str(name) for name in meta.get("camera_names", ()))
            missing_cameras = sorted(set(contract.camera_names) - camera_names)
            if missing_cameras:
                raise ValueError(
                    f"Raw episode {source_episode} is missing cameras: "
                    f"{missing_cameras}"
                )
            images = {
                dataset_camera_key: _decode_video(
                    source_episode / "videos" / f"{camera_name}.mp4",
                    length,
                    height=image_height,
                    width=image_width,
                )
                for camera_name, dataset_camera_key in zip(
                    contract.camera_names,
                    contract.dataset_camera_keys,
                )
            }
            starts = {
                "state": _append(arrays["state"], state),
                "action": _append(arrays["action"], action),
            }
            starts.update(
                {
                    dataset_camera_key: _append(
                        arrays[dataset_camera_key],
                        images[dataset_camera_key],
                    )
                    for dataset_camera_key in contract.dataset_camera_keys
                }
            )
            if len(set(starts.values())) != 1:
                raise RuntimeError("DP converted arrays became misaligned")
            total_steps += length
            episode_ends.append(total_steps)
            converted.append(
                {
                    "episode_id": episode_id,
                    "source_episode": entry["path"],
                    "attempt_index": int(entry["attempt_index"]),
                    "environment_seed": int(entry["seed"]),
                    "stable_success_step": int(meta["stable_success_step"]),
                    "converted_length": length,
                    "episode_end": total_steps,
                }
            )
            emit_event(
                event_callback,
                "conversion_episode_completed",
                episode_id=episode_id,
                steps=length,
                completed=len(converted),
                episodes=len(success_entries),
            )

        arrays["meta_group"].create_dataset(
            "episode_ends",
            data=np.asarray(episode_ends, dtype=np.int64),
            chunks=(min(1024, len(episode_ends)),),
            compressor=arrays["compressor"],
            overwrite=True,
        )
        summary = {
            "schema_version": contract.schema_version,
            "schema_name": contract.schema_name,
            "policy": "dp",
            "task_mode": task_mode,
            "dp_contract": contract.to_metadata(),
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
            "demonstration_mode": task_mode,
            "episode_count": len(converted),
            "total_steps": total_steps,
            "episodes": converted,
        }
        root.attrs["schema_name"] = contract.schema_name
        root.attrs["schema_version"] = contract.schema_version
        root.attrs["task_id"] = dataset_meta["environment_identity"]["task_id"]
        atomic_write_json(staging / "dataset_meta.json", summary)
        atomic_write_yaml(
            staging / "conversion_config.yaml",
            {
                "source_dir": str(source_dir),
                "image_height": image_height,
                "image_width": image_width,
                "compression_level": compression_level,
                "task_mode": task_mode,
            },
        )
        publish_staging_output(staging, output_dir, overwrite)
        emit_event(event_callback, "conversion_completed", output=output_dir, **summary)
        return summary
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
