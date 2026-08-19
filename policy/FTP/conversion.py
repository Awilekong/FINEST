"""Convert InsertJoco raw expert episodes to FTP-1-compatible Zarr."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.common import (
    EventCallback,
    atomic_write_json,
    canonical_hash,
    emit_event,
    prepare_staging_output,
    publish_staging_output,
    repo_path,
)
from benchmark.contract import BENCHMARK_DATASET_CONTRACT_V1, SINGLE_ARM_DELTA_POSE_6D

from .config import ConvertConfig
from .contract import FTP1_ZARR_CONTRACT_V2
from .replay_buffer import ReplayBufferWriter


@dataclass(frozen=True)
class EpisodeRecord:
    episode_id: int
    path: str
    attempt_index: int
    seed: int
    source_steps: int
    stable_success_step: int
    converted_length: int


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return value


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _episode_records(
    source_dir: Path,
    *,
    require_complete: bool,
    max_episodes: int | None,
) -> tuple[list[EpisodeRecord], dict[str, Any]]:
    contract = FTP1_ZARR_CONTRACT_V2
    dataset_meta = _load_json(source_dir / "dataset_meta.json")
    expected_identity = {
        "task_id": contract.task_id,
        "task_variant": contract.task_variant,
        "asset_id": contract.asset_id,
    }
    if dataset_meta.get("schema_name") != BENCHMARK_DATASET_CONTRACT_V1.schema_name:
        raise ValueError("Raw dataset schema_name is not insertjoco.raw_episode")
    if dataset_meta.get("benchmark_contract") != BENCHMARK_DATASET_CONTRACT_V1.to_metadata():
        raise ValueError("Raw dataset does not implement InsertJoco contract v1")
    if dataset_meta.get("action_spec") != SINGLE_ARM_DELTA_POSE_6D.to_metadata():
        raise ValueError("FTP-1 conversion requires the single-arm 6D source contract")
    identity = dataset_meta.get("environment_identity", {})
    mismatches = [
        key for key, expected in expected_identity.items() if identity.get(key) != expected
    ]
    if mismatches:
        raise ValueError(f"Raw dataset environment identity mismatch: {mismatches}")
    if canonical_hash(dataset_meta["environment_config"]) != identity.get(
        "environment_sha256"
    ):
        raise ValueError("Raw dataset environment config hash mismatch")

    summary = _load_json(source_dir / "collection_summary.json")
    if require_complete and not bool(summary.get("complete")):
        raise ValueError("Raw collection is not complete")
    successes = sorted(
        (
            entry
            for entry in _load_manifest(source_dir / "manifest.jsonl")
            if entry.get("status") == "success"
        ),
        key=lambda entry: entry["path"],
    )
    if len(successes) != int(summary["success_episodes"]):
        raise ValueError("Manifest success count does not match collection summary")
    if not successes:
        raise ValueError(f"No successful expert episodes in {source_dir}")
    if max_episodes is not None:
        if max_episodes > len(successes):
            raise ValueError(
                f"Requested {max_episodes} episodes, but only {len(successes)} exist"
            )
        successes = successes[:max_episodes]

    stable_success_steps = int(dataset_meta["stable_success_steps"])
    records: list[EpisodeRecord] = []
    for episode_id, entry in enumerate(successes):
        expected_path = f"success/episode_{episode_id:06d}"
        if entry["path"] != expected_path:
            raise ValueError(
                f"Success episodes are not contiguous: expected {expected_path}"
            )
        meta = _load_json(source_dir / expected_path / "meta.json")
        expected_meta = {
            "schema_name": BENCHMARK_DATASET_CONTRACT_V1.schema_name,
            "schema_version": BENCHMARK_DATASET_CONTRACT_V1.schema_version,
            "attempt_index": int(entry["attempt_index"]),
            "seed": int(entry["seed"]),
            "stable_success": True,
            "stable_success_steps": stable_success_steps,
            "capture_phase": BENCHMARK_DATASET_CONTRACT_V1.capture_phase,
            "task_id": contract.task_id,
            "task_variant": contract.task_variant,
            "asset_id": contract.asset_id,
            "camera_names": list(contract.source_cameras),
            "render_fps": contract.fps,
            "action_spec_id": SINGLE_ARM_DELTA_POSE_6D.spec_id,
        }
        meta_mismatches = [
            key for key, expected in expected_meta.items() if meta.get(key) != expected
        ]
        if meta_mismatches:
            raise ValueError(
                f"Raw episode metadata mismatch in {expected_path}: {meta_mismatches}"
            )
        if not np.isclose(float(meta["control_dt"]), contract.control_dt):
            raise ValueError(f"Raw episode control_dt mismatch in {expected_path}")
        if int(entry["stable_success_step"]) != int(meta["stable_success_step"]):
            raise ValueError(f"Manifest stable-success mismatch in {expected_path}")
        if int(entry["steps"]) != int(meta["steps"]):
            raise ValueError(f"Manifest step count mismatch in {expected_path}")
        converted_length = int(meta["stable_success_step"]) + 1
        if not stable_success_steps <= converted_length <= int(meta["steps"]):
            raise ValueError(f"Invalid converted length in {expected_path}")
        records.append(
            EpisodeRecord(
                episode_id=episode_id,
                path=expected_path,
                attempt_index=int(entry["attempt_index"]),
                seed=int(entry["seed"]),
                source_steps=int(meta["steps"]),
                stable_success_step=int(meta["stable_success_step"]),
                converted_length=converted_length,
            )
        )
    return records, dataset_meta


def _decode_video(path: Path, *, length: int) -> np.ndarray:
    import av
    import cv2

    contract = FTP1_ZARR_CONTRACT_V2
    height, width, channels = contract.output_image_shape_hwc
    output = np.empty((length, height, width, channels), dtype=np.uint8)
    decoded = 0
    with av.open(str(path), mode="r") as container:
        for frame in container.decode(video=0):
            if decoded == length:
                break
            image = frame.to_ndarray(format="rgb24")
            if image.shape != contract.source_image_shape_hwc:
                raise ValueError(
                    f"Unexpected source image shape in {path}: {image.shape}"
                )
            output[decoded] = cv2.resize(
                image,
                (width, height),
                interpolation=cv2.INTER_AREA,
            )
            decoded += 1
    if decoded != length:
        raise ValueError(f"Video {path} has only {decoded} frames; expected {length}")
    return output


def _read_array(data, key: str, *, length: int, shape: tuple[int, ...]) -> np.ndarray:
    if key not in data:
        raise KeyError(f"Raw replay is missing data/{key}")
    value = np.asarray(data[key][:length])
    expected = (length, *shape)
    if value.shape != expected:
        raise ValueError(f"data/{key} must have shape {expected}, got {value.shape}")
    return value


def _convert_episode(
    episode_dir: Path,
    *,
    length: int,
    source_steps: int,
    stable_success_steps: int,
) -> dict[str, np.ndarray]:
    import zarr
    from scipy.spatial.transform import Rotation

    contract = FTP1_ZARR_CONTRACT_V2
    replay = zarr.open_group(str(episode_dir / "replay.zarr"), mode="r")
    data = replay["data"]
    for key in (
        "timestamp",
        "frame_index",
        "success",
        "eef_pos",
        "eef_quat_wxyz",
        "joint_pos",
        "gripper_width",
        "wrist_wrench_processed",
    ):
        if data[key].shape[0] != source_steps:
            raise ValueError(
                f"data/{key} length mismatch in {episode_dir}: "
                f"expected {source_steps}, got {data[key].shape[0]}"
            )

    frame_index = _read_array(data, "frame_index", length=length, shape=(1,)).reshape(-1)
    if not np.array_equal(frame_index, np.arange(length)):
        raise ValueError(f"Non-contiguous frame indices in {episode_dir}")
    timestamps = _read_array(data, "timestamp", length=length, shape=(1,)).reshape(-1)
    expected_timestamps = np.arange(length, dtype=np.float64) * contract.control_dt
    if not np.allclose(timestamps, expected_timestamps, atol=1.0e-8):
        raise ValueError(f"Unexpected timestamps in {episode_dir}")
    success = _read_array(data, "success", length=length, shape=(1,)).reshape(-1)
    if length < stable_success_steps or not success[-stable_success_steps:].all():
        raise ValueError(f"Episode does not end in stable success: {episode_dir}")

    position = _read_array(data, "eef_pos", length=length, shape=(3,)).astype(
        np.float32
    )
    quat_wxyz = _read_array(
        data,
        "eef_quat_wxyz",
        length=length,
        shape=(4,),
    ).astype(np.float64)
    quat_norm = np.linalg.norm(quat_wxyz, axis=1, keepdims=True)
    if not np.isfinite(quat_wxyz).all() or np.any(quat_norm < 1.0e-8):
        raise ValueError(f"Invalid EEF quaternion in {episode_dir}")
    quat_xyzw = quat_wxyz[:, [1, 2, 3, 0]] / quat_norm
    rotation = Rotation.from_quat(quat_xyzw)
    rotvec = rotation.as_rotvec()
    if not np.allclose(
        Rotation.from_rotvec(rotvec).as_matrix(),
        rotation.as_matrix(),
        atol=1.0e-7,
    ):
        raise ValueError(f"Quaternion-to-rotvec round trip failed in {episode_dir}")
    wrist_pose = np.concatenate((position, rotvec.astype(np.float32)), axis=1)

    arm_joints = _read_array(
        data,
        "joint_pos",
        length=length,
        shape=(7,),
    ).astype(np.float32)
    hand_joints = _read_array(
        data,
        "gripper_width",
        length=length,
        shape=(1,),
    ).astype(np.float32)
    tactile = _read_array(
        data,
        "wrist_wrench_processed",
        length=length,
        shape=(6,),
    ).astype(np.float32)[:, None, :]
    front = _decode_video(episode_dir / "videos/front.mp4", length=length)
    wrist = _decode_video(episode_dir / "videos/wrist.mp4", length=length)

    episode = {
        "timestamps": timestamps.astype(np.float64),
        "camera_ego_rgb": front,
        "right_wrist_camera_rgb": wrist,
        "right_wrist_pose": wrist_pose.astype(np.float32),
        "right_arm_joints": arm_joints,
        "right_hand_joints": hand_joints,
        "right_hand_joints_idx": np.full(
            (length, 1), contract.gripper_hand_slot, dtype=np.int32
        ),
        "right_tactile_data_grippertorque": tactile,
        "right_tactile_area_grippertorque": np.full(
            (length, 1), contract.tactile_area, dtype=np.int32
        ),
        "right_tactile_sensor_grippertorque": np.full(
            (length,),
            contract.tactile_sensor,
            dtype=f"<U{len(contract.tactile_sensor)}",
        ),
        "right_tactile_type_grippertorque": np.full(
            (length,),
            contract.tactile_type,
            dtype=f"<U{len(contract.tactile_type)}",
        ),
        "sub_task_instruction": np.full(
            (length,),
            contract.task_instruction,
            dtype=f"<U{len(contract.task_instruction)}",
        ),
    }
    _validate_converted_episode(episode, length=length)
    return episode


def _validate_converted_episode(
    episode: dict[str, np.ndarray],
    *,
    length: int,
) -> None:
    contract = FTP1_ZARR_CONTRACT_V2
    if tuple(episode) != contract.data_keys:
        raise ValueError(
            f"FTP-1 key contract mismatch: expected {contract.data_keys}, got {tuple(episode)}"
        )
    expected_shapes = {
        "timestamps": (length,),
        "camera_ego_rgb": (length, *contract.output_image_shape_hwc),
        "right_wrist_camera_rgb": (length, *contract.output_image_shape_hwc),
        "right_wrist_pose": (length, 6),
        "right_arm_joints": (length, 7),
        "right_hand_joints": (length, 1),
        "right_hand_joints_idx": (length, 1),
        "right_tactile_data_grippertorque": (length, 1, 6),
        "right_tactile_area_grippertorque": (length, 1),
        "right_tactile_sensor_grippertorque": (length,),
        "right_tactile_type_grippertorque": (length,),
        "sub_task_instruction": (length,),
    }
    for key, expected_shape in expected_shapes.items():
        if episode[key].shape != expected_shape:
            raise ValueError(
                f"FTP-1 {key} must have shape {expected_shape}, got {episode[key].shape}"
            )
    for key, value in episode.items():
        if value.dtype.kind not in {"U", "S"} and not np.isfinite(value).all():
            raise ValueError(f"FTP-1 {key} contains NaN or Inf")
    for key in ("camera_ego_rgb", "right_wrist_camera_rgb"):
        if episode[key].dtype != np.uint8:
            raise ValueError(f"FTP-1 {key} must be uint8")
    if episode["right_arm_joints"].dtype != np.float32:
        raise ValueError("FTP-1 right_arm_joints must be float32")
    if not np.all(episode["right_hand_joints_idx"] == contract.gripper_hand_slot):
        raise ValueError("FTP-1 gripper hand slot is not constant 28")
    if not np.all(episode["right_tactile_area_grippertorque"] == contract.tactile_area):
        raise ValueError("FTP-1 tactile function area is not constant 15")


def audit_converted_dataset(
    zarr_path: Path,
    *,
    expected_episode_lengths: list[int],
) -> dict[str, Any]:
    import zarr

    contract = FTP1_ZARR_CONTRACT_V2
    root = zarr.open_group(str(zarr_path), mode="r")
    data = root["data"]
    keys = set(data.keys())
    if keys != set(contract.data_keys):
        raise ValueError(
            f"Converted Zarr keys mismatch: missing={set(contract.data_keys) - keys}, "
            f"extra={keys - set(contract.data_keys)}"
        )
    episode_ends = np.asarray(root["meta/episode_ends"][:], dtype=np.int64)
    expected_ends = np.cumsum(expected_episode_lengths, dtype=np.int64)
    if not np.array_equal(episode_ends, expected_ends):
        raise ValueError("Converted Zarr episode_ends do not match source episodes")
    total_frames = int(expected_ends[-1])
    for key in contract.data_keys:
        if data[key].shape[0] != total_frames:
            raise ValueError(f"Converted Zarr first dimension mismatch for {key}")
    if "actions" in data or "camera_ego_pose" in data:
        raise ValueError("Converted Zarr contains a forbidden FTP-1 input key")
    arm_joints = data["right_arm_joints"]
    if arm_joints.shape != (total_frames, 7) or arm_joints.dtype != np.dtype(np.float32):
        raise ValueError("Converted Zarr right_arm_joints contract audit failed")
    if not np.isfinite(arm_joints[:]).all():
        raise ValueError("Converted Zarr right_arm_joints contains NaN or Inf")
    if not np.all(data["right_hand_joints_idx"][:] == contract.gripper_hand_slot):
        raise ValueError("Converted Zarr gripper slot audit failed")
    if not np.all(data["right_tactile_area_grippertorque"][:] == contract.tactile_area):
        raise ValueError("Converted Zarr tactile area audit failed")
    return {
        "episode_count": len(expected_episode_lengths),
        "total_frames": total_frames,
        "episode_lengths": expected_episode_lengths,
        "episode_ends": episode_ends,
        "data_keys": list(contract.data_keys),
    }


def convert_dataset(
    config: ConvertConfig,
    *,
    event_callback: EventCallback | None = None,
) -> dict[str, Any]:
    contract = FTP1_ZARR_CONTRACT_V2
    source_dir = repo_path(config.source.dataset_dir)
    output_dir = repo_path(config.output.dataset_dir)
    records, dataset_meta = _episode_records(
        source_dir,
        require_complete=config.source.require_complete,
        max_episodes=config.source.max_episodes,
    )
    emit_event(
        event_callback,
        "conversion_started",
        episode_count=len(records),
        source_dir=str(source_dir),
        output_dir=str(output_dir),
    )
    staging = prepare_staging_output(output_dir, config.output.overwrite)
    zarr_path = staging / contract.output_zarr_name
    writer = ReplayBufferWriter(zarr_path)
    episode_lengths: list[int] = []
    episode_summaries: list[dict[str, Any]] = []
    stable_success_steps = int(dataset_meta["stable_success_steps"])
    try:
        for record in records:
            episode = _convert_episode(
                source_dir / record.path,
                length=record.converted_length,
                source_steps=record.source_steps,
                stable_success_steps=stable_success_steps,
            )
            writer.add_episode(episode)
            episode_lengths.append(record.converted_length)
            episode_summaries.append(
                {
                    "episode_id": record.episode_id,
                    "source_episode": record.path,
                    "attempt_index": record.attempt_index,
                    "seed": record.seed,
                    "source_steps": record.source_steps,
                    "stable_success_step": record.stable_success_step,
                    "converted_length": record.converted_length,
                }
            )
            emit_event(
                event_callback,
                "episode_converted",
                episode_id=record.episode_id,
                episode_count=len(records),
                converted_length=record.converted_length,
            )

        audit = audit_converted_dataset(
            zarr_path,
            expected_episode_lengths=episode_lengths,
        )
        summary = {
            "schema_name": contract.schema_name,
            "schema_version": contract.schema_version,
            "contract": contract.to_metadata(),
            "source_dataset_dir": str(source_dir),
            "source_dataset_meta_sha256": canonical_hash(dataset_meta),
            "output_zarr": contract.output_zarr_name,
            **audit,
            "episodes": episode_summaries,
        }
        atomic_write_json(staging / "conversion_summary.json", summary)
        publish_staging_output(staging, output_dir, config.output.overwrite)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise

    emit_event(
        event_callback,
        "conversion_completed",
        episode_count=summary["episode_count"],
        total_frames=summary["total_frames"],
        output_dir=str(output_dir),
    )
    return summary


__all__ = ["audit_converted_dataset", "convert_dataset"]
