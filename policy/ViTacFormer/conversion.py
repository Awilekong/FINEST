"""Convert policy-independent InsertJoco episodes to versioned ViTacFormer HDF5."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.common import (
    EventCallback,
    array_sha256,
    atomic_write_json,
    atomic_write_yaml,
    canonical_hash,
    emit_event,
    prepare_staging_output,
    publish_staging_output,
    repo_path,
)
from benchmark.contract import (
    BENCHMARK_DATASET_CONTRACT_V1,
    BENCHMARK_DATASET_CONTRACT_V2,
    BENCHMARK_DATASET_CONTRACT_V3,
    SINGLE_ARM_DELTA_POSE_6D,
    SINGLE_ARM_DELTA_POSE_GRIPPER_7D,
)

from .contract import (
    VITACFORMER_CONTRACT_V4,
    ViTacFormerContract,
    vitacformer_contract_for_task_mode,
)

_INSERT_PHASE_ID = 6
_RL_CONTROL_SOURCE_ID = 1


def _phase_and_control_source(
    replay_data: Any,
    length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Read phase metadata, or synthesize its unambiguous insert-only values."""
    has_phase = "phase_id" in replay_data
    has_control_source = "control_source" in replay_data
    if not has_phase and not has_control_source:
        return (
            np.full((length, 1), _INSERT_PHASE_ID, dtype=np.int8),
            np.full((length, 1), _RL_CONTROL_SOURCE_ID, dtype=np.int8),
        )
    if not has_phase or not has_control_source:
        missing = [
            name
            for name, present in (
                ("phase_id", has_phase),
                ("control_source", has_control_source),
            )
            if not present
        ]
        raise ValueError(
            f"insert_only episode is missing phase metadata: {missing}"
        )

    phase_id = np.asarray(replay_data["phase_id"][:length], dtype=np.int8)
    control_source = np.asarray(
        replay_data["control_source"][:length], dtype=np.int8
    )
    if (
        not np.all(phase_id == _INSERT_PHASE_ID)
        or not np.all(control_source == _RL_CONTROL_SOURCE_ID)
    ):
        raise ValueError(
            "insert_only phase metadata must contain only INSERT(6) and RL(1)"
        )
    return phase_id, control_source


def _decode_video(
    path: Path,
    length: int,
    contract: ViTacFormerContract = VITACFORMER_CONTRACT_V4,
) -> np.ndarray:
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
    expected = (length, *contract.stored_image_shape_hwc)
    if value.shape != expected:
        raise ValueError(f"{path} has image shape {value.shape}, expected {expected}")
    return value


def _validate_source_metadata(
    source: Path,
) -> dict[str, Any]:
    path = source / "dataset_meta.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing raw dataset metadata: {path}")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    benchmark_contract = {
        1: BENCHMARK_DATASET_CONTRACT_V1,
        2: BENCHMARK_DATASET_CONTRACT_V2,
        3: BENCHMARK_DATASET_CONTRACT_V3,
    }.get(int(metadata.get("schema_version", -1)))
    if benchmark_contract is None:
        raise ValueError(f"{source} uses an unsupported raw dataset schema")
    if metadata.get("benchmark_contract") != benchmark_contract.to_metadata():
        raise ValueError(f"{source} does not implement the selected InsertJoco contract")
    supported_source_specs = (
        SINGLE_ARM_DELTA_POSE_6D.to_metadata(),
        SINGLE_ARM_DELTA_POSE_GRIPPER_7D.to_metadata(),
    )
    if metadata.get("action_spec") not in supported_source_specs:
        raise ValueError(
            f"{source} must provide a six-dimensional insertion action, either "
            "directly or as the pose prefix of the legacy seven-dimensional spec"
        )
    source_mode = metadata.get("demonstration_mode") or metadata.get("task_mode")
    if source_mode not in {None, "insert_only"}:
        raise ValueError(
            f"{source} contains {source_mode!r} demonstrations; ViTacFormer only "
            "accepts insert_only data"
        )
    environment = metadata.get("environment_config")
    identity = metadata.get("environment_identity")
    if not isinstance(environment, dict) or not isinstance(identity, dict):
        raise TypeError(f"{source} has invalid environment metadata")
    if canonical_hash(environment) != identity.get("environment_sha256"):
        raise ValueError(f"{source} environment config hash mismatch")
    return metadata


def _source_records(
    source: Path,
    source_index: int,
    noise_level: str | None,
    contract: ViTacFormerContract = VITACFORMER_CONTRACT_V4,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    metadata = _validate_source_metadata(source)
    benchmark_contract = {
        1: BENCHMARK_DATASET_CONTRACT_V1,
        2: BENCHMARK_DATASET_CONTRACT_V2,
        3: BENCHMARK_DATASET_CONTRACT_V3,
    }[int(metadata["schema_version"])]
    manifest_path = source / "manifest.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing raw dataset manifest: {manifest_path}")
    entries = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    successes = sorted(
        (entry for entry in entries if entry.get("status") == "success"),
        key=lambda entry: str(entry["path"]),
    )
    if not successes:
        raise ValueError(f"No successful expert episodes in {source}")

    records: list[dict[str, Any]] = []
    for local_id, entry in enumerate(successes):
        expected_path = f"success/episode_{local_id:06d}"
        if entry["path"] != expected_path:
            raise ValueError(
                f"Success episodes in {source} are not contiguous: expected {expected_path}"
            )
        episode = source / entry["path"]
        episode_meta = json.loads((episode / "meta.json").read_text(encoding="utf-8"))
        required = {
            "schema_version": benchmark_contract.schema_version,
            "capture_phase": benchmark_contract.capture_phase,
            "stable_success": True,
            "task_id": metadata["environment_identity"]["task_id"],
            "task_variant": metadata["environment_identity"]["task_variant"],
            "asset_id": metadata["environment_identity"]["asset_id"],
        }
        mismatches = [
            key for key, expected in required.items() if episode_meta.get(key) != expected
        ]
        if mismatches:
            raise ValueError(f"Raw episode metadata mismatch in {episode}: {mismatches}")
        if tuple(episode_meta["camera_names"]) != contract.camera_names:
            raise ValueError(f"{episode} must contain front and wrist cameras")
        if not bool(episode_meta["action_ema_enabled"]):
            raise ValueError(f"{episode} was not collected with action EMA")
        length = int(episode_meta["stable_success_step"]) + 1
        records.append(
            {
                "source_index": source_index,
                "source_episode_id": local_id,
                "source_episode": entry["path"],
                "attempt_index": int(entry["attempt_index"]),
                "environment_seed": int(entry["seed"]),
                "noise_level": noise_level,
                "task_id": episode_meta["task_id"],
                "task_variant": episode_meta["task_variant"],
                "asset_id": episode_meta["asset_id"],
                "control_dt": float(episode_meta["control_dt"]),
                "render_fps": int(episode_meta["render_fps"]),
                "first_success_step": int(episode_meta["first_success_step"]),
                "stable_success_step": int(episode_meta["stable_success_step"]),
                "converted_length": length,
            }
        )
    return metadata, records


def _assign_split(
    records: list[dict[str, Any]],
    ratio: float,
    seed: int,
    contract: ViTacFormerContract = VITACFORMER_CONTRACT_V4,
) -> dict[str, Any]:
    if ratio != 1.0:
        raise ValueError("ViTacFormer insert_only requires train_ratio=1.0")
    for record in records:
        record["split"] = "train"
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
    joint_pos: np.ndarray,
    wrench_raw: np.ndarray,
    wrench_processed: np.ndarray,
    action: np.ndarray,
    timestamp: np.ndarray,
    phase_id: np.ndarray,
    control_source: np.ndarray,
    images: dict[str, np.ndarray],
    record: dict[str, Any],
    compression_level: int,
    contract: ViTacFormerContract = VITACFORMER_CONTRACT_V4,
) -> None:
    import cv2
    import h5py

    length = len(joint_pos)
    numeric_chunk = min(64, length)
    with h5py.File(path, "w") as root:
        observations = root.create_group("observations")
        observations.create_dataset(
            "joint_pos",
            data=joint_pos,
            chunks=(numeric_chunk, joint_pos.shape[1]),
            compression="gzip",
            compression_opts=compression_level,
        )
        observations.create_dataset(
            "wrist_wrench_raw",
            data=wrench_raw,
            chunks=(numeric_chunk, wrench_raw.shape[1]),
            compression="gzip",
            compression_opts=compression_level,
        )
        observations.create_dataset(
            "wrist_wrench_processed",
            data=wrench_processed,
            chunks=(numeric_chunk, wrench_processed.shape[1]),
            compression="gzip",
            compression_opts=compression_level,
        )
        image_group = observations.create_group("images")
        for camera, frames in images.items():
            encoded = image_group.create_dataset(
                camera,
                shape=(len(frames),),
                dtype=h5py.vlen_dtype(np.dtype("uint8")),
            )
            encoded.attrs["encoding"] = "jpeg"
            encoded.attrs["color_order"] = "rgb"
            encoded.attrs["decoded_shape_hwc"] = frames.shape[1:]
            encoded.attrs["quality"] = contract.image_jpeg_quality
            encode_options = [
                cv2.IMWRITE_JPEG_QUALITY,
                contract.image_jpeg_quality,
            ]
            for index, frame in enumerate(frames):
                success, value = cv2.imencode(
                    ".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), encode_options
                )
                if not success:
                    raise RuntimeError(f"JPEG encoding failed for {camera} frame {index}")
                encoded[index] = value
        root.create_dataset(
            "action",
            data=action,
            chunks=(numeric_chunk, action.shape[1]),
            compression="gzip",
            compression_opts=compression_level,
        )
        root.create_dataset("timestamp", data=timestamp)
        root.create_dataset("phase_id", data=phase_id)
        root.create_dataset("control_source", data=control_source)
        root.attrs["schema_name"] = contract.schema_name
        root.attrs["schema_version"] = contract.schema_version
        root.attrs["capture_phase"] = contract.capture_phase
        root.attrs["action_target"] = contract.action_source
        root.attrs["source_episode"] = record["source_episode"]
        root.attrs["task_id"] = record["task_id"]
        root.attrs["task_variant"] = record["task_variant"]
        root.attrs["asset_id"] = "" if record["asset_id"] is None else record["asset_id"]
        root.attrs["environment_seed"] = record["environment_seed"]
        root.attrs["noise_level"] = record["noise_level"] or "unspecified"


def _normalization(arrays: list[np.ndarray]) -> dict[str, Any]:
    value = np.concatenate(arrays, axis=0).reshape(-1, arrays[0].shape[-1])
    if value.dtype != np.float32:
        value = value.astype(np.float32)
    std = np.std(value, axis=0)
    std = np.where(np.abs(std) < 1.0e-3, 1, std)
    return {
        "count": len(value),
        "mean": np.mean(value, axis=0).tolist(),
        "std": std.tolist(),
        "min": np.min(value, axis=0).tolist(),
        "max": np.max(value, axis=0).tolist(),
    }


def _released_episode_order(
    records: list[dict[str, Any]], seed: int
) -> list[dict[str, Any]]:
    """Match the release's seeded permutation independently for each data root."""
    order = np.random.RandomState(seed).permutation(len(records))
    return [records[int(index)] for index in order]


def _source_training_normalization(
    episodes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    contract: ViTacFormerContract,
) -> dict[str, Any]:
    """Reproduce the released stat_sample_step=10 model-ready statistics."""
    values: dict[str, list[np.ndarray]] = {
        "joint_pos": [],
        "action": [],
        "tactile_features": [],
        "tactile_future_features": [],
    }
    global_index = 0
    for joint, wrench, action in episodes:
        length = len(joint)
        for step in range(length):
            if global_index % 10 == 0:
                proprio_offsets = (
                    np.arange(contract.proprio_history - 1, -1, -1)
                    * contract.proprio_stride
                )
                proprio_indices = np.maximum(step - proprio_offsets, 0)
                requested_action_indices = step + np.arange(contract.action_chunk_size)
                action_is_pad = requested_action_indices >= length
                action_indices = np.minimum(requested_action_indices, length - 1)
                tactile_offsets = (
                    np.arange(contract.tactile_history - 1, -1, -1)
                    * contract.tactile_stride
                )
                tactile_indices = np.maximum(step - tactile_offsets, 0)
                requested_future_indices = (
                    step
                    + np.arange(contract.tactile_future)
                    * contract.tactile_future_stride
                )
                tactile_future_is_pad = requested_future_indices >= length
                future_indices = np.minimum(requested_future_indices, length - 1)
                tactile = wrench[tactile_indices]
                tactile_future = wrench[future_indices]
                values["joint_pos"].append(joint[proprio_indices])
                values["action"].append(action[action_indices][~action_is_pad])
                values["tactile_features"].append(
                    np.concatenate((tactile, tactile - tactile[:1]), axis=-1)
                )
                tactile_future_features = np.concatenate(
                    (tactile_future, tactile_future - tactile_future[:1]),
                    axis=-1,
                )
                values["tactile_future_features"].append(
                    tactile_future_features[~tactile_future_is_pad]
                )
            global_index += 1
    if not all(values.values()):
        raise ValueError("Cannot compute ViTacFormer normalization from no samples")
    return {key: _normalization(items) for key, items in values.items()}


def _insert_only_action(replay_data: Any, length: int) -> np.ndarray:
    """Read the executed 6D insertion action and verify any legacy 7D mirror."""
    if "applied_action" not in replay_data:
        raise ValueError("insert_only replay is missing data/applied_action")
    action = np.asarray(replay_data["applied_action"][:length], dtype=np.float32)
    if "demonstration_action" in replay_data:
        demonstration = np.asarray(
            replay_data["demonstration_action"][:length], dtype=np.float32
        )
        if demonstration.shape != (length, 7):
            raise ValueError(
                "Legacy data/demonstration_action must have shape "
                f"{(length, 7)}, got {demonstration.shape}"
            )
        if not np.array_equal(action, demonstration[:, :6]):
            raise ValueError(
                "data/applied_action does not equal the pose prefix of "
                "data/demonstration_action"
            )
    return action


def convert_dataset(
    source_dirs: list[Path],
    output_dir: Path,
    *,
    train_ratio: float,
    split_seed: int,
    compression_level: int = 4,
    overwrite: bool = False,
    event_callback: EventCallback | None = None,
    noise_levels: list[str] | None = None,
) -> dict[str, Any]:
    import zarr

    contract = vitacformer_contract_for_task_mode("insert_only")
    sources = [repo_path(path) for path in source_dirs]
    if len(sources) != len(set(sources)):
        raise ValueError("Source dataset paths must be unique")
    if noise_levels is not None and len(noise_levels) != len(sources):
        raise ValueError("noise_levels must align one-to-one with source_dirs")
    output = repo_path(output_dir)
    source_metadata: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for source_index, source in enumerate(sources):
        noise_level = None if noise_levels is None else noise_levels[source_index]
        metadata, source_items = _source_records(
            source, source_index, noise_level, contract
        )
        source_items = _released_episode_order(source_items, split_seed)
        source_metadata.append(metadata)
        records.extend(source_items)
    split = _assign_split(records, train_ratio, split_seed, contract)

    staging = prepare_staging_output(output, overwrite)
    episode_dir = staging / "episodes"
    episode_dir.mkdir()
    converted: list[dict[str, Any]] = []
    train_episodes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    emit_event(
        event_callback,
        "conversion_started",
        source_count=len(sources),
        episodes=len(records),
        output=output,
    )
    try:
        total_steps = 0
        for episode_id, record in enumerate(records):
            source = sources[int(record["source_index"])]
            source_episode = source / record["source_episode"]
            replay = zarr.open_group(str(source_episode / "replay.zarr"), mode="r")
            length = int(record["converted_length"])
            joint = np.asarray(replay["data/joint_pos"][:length], dtype=np.float32)
            wrench_raw = np.asarray(
                replay["data/wrist_wrench_raw"][:length], dtype=np.float32
            )
            wrench_processed = np.asarray(
                replay["data/wrist_wrench_processed"][:length], dtype=np.float32
            )
            action = _insert_only_action(replay["data"], length)
            timestamp = np.asarray(replay["data/timestamp"][:length], dtype=np.float64)
            phase_id, control_source = _phase_and_control_source(
                replay["data"],
                length,
            )
            frame_index = np.asarray(replay["data/frame_index"][:length]).reshape(-1)
            success = np.asarray(replay["data/success"][:length]).reshape(-1)
            expected_shapes = {
                "joint_pos": (length, contract.proprio_dim),
                "wrist_wrench_raw": (
                    length,
                    contract.tactile_raw_dim,
                ),
                "wrist_wrench_processed": (
                    length,
                    contract.tactile_raw_dim,
                ),
                "action": (length, contract.action_dim),
                "timestamp": (length, 1),
                "phase_id": (length, 1),
                "control_source": (length, 1),
            }
            actual = {
                "joint_pos": joint.shape,
                "wrist_wrench_raw": wrench_raw.shape,
                "wrist_wrench_processed": wrench_processed.shape,
                "action": action.shape,
                "timestamp": timestamp.shape,
                "phase_id": phase_id.shape,
                "control_source": control_source.shape,
            }
            mismatches = {
                key: (actual[key], expected)
                for key, expected in expected_shapes.items()
                if actual[key] != expected
            }
            if mismatches:
                raise ValueError(f"Invalid arrays in {source_episode}: {mismatches}")
            if not all(
                np.isfinite(value).all()
                for value in (joint, wrench_raw, wrench_processed, action, timestamp)
            ):
                raise ValueError(f"Non-finite data in {source_episode}")
            if not np.array_equal(frame_index, np.arange(length)):
                raise ValueError(f"Non-contiguous frames in {source_episode}")
            stable_steps = int(source_metadata[int(record["source_index"])]["stable_success_steps"])
            if length < stable_steps or not success[-stable_steps:].all():
                raise ValueError(f"Episode does not end in stable success: {source_episode}")
            images = {
                camera: _decode_video(
                    source_episode / "videos" / f"{camera}.mp4",
                    length,
                    contract,
                )
                for camera in contract.camera_names
            }
            target = episode_dir / f"episode_{episode_id:06d}.hdf5"
            _write_hdf5(
                target,
                joint_pos=joint,
                wrench_raw=wrench_raw,
                wrench_processed=wrench_processed,
                action=action,
                timestamp=timestamp,
                phase_id=phase_id,
                control_source=control_source,
                images=images,
                record=record,
                compression_level=compression_level,
                contract=contract,
            )
            converted_record = {
                **record,
                "episode_id": episode_id,
                "joint_pos_sha256": array_sha256(joint),
                "wrist_wrench_processed_sha256": array_sha256(wrench_processed),
                "action_sha256": array_sha256(action),
                "phase_id_sha256": array_sha256(phase_id),
                "control_source_sha256": array_sha256(control_source),
                **{
                    f"{camera}_sha256": array_sha256(frames)
                    for camera, frames in images.items()
                },
            }
            converted.append(converted_record)
            if record["split"] == "train":
                train_episodes.append((joint, wrench_processed, action))
            total_steps += length
            emit_event(
                event_callback,
                "conversion_episode_completed",
                episode_id=episode_id,
                episodes=len(records),
                steps=length,
            )

        split["episodes"] = converted
        split["split_sha256"] = canonical_hash(
            {key: value for key, value in split.items() if key != "split_sha256"}
        )
        atomic_write_json(staging / "split.json", split)
        normalization = _source_training_normalization(
            train_episodes,
            contract,
        )
        atomic_write_json(staging / "normalization.json", normalization)
        source_summary = [
            {
                "source_index": index,
                "dataset_dir": str(source),
                "dataset_meta_sha256": canonical_hash(metadata),
                "environment_identity": metadata["environment_identity"],
                "environment_config": metadata["environment_config"],
                "expert_checkpoint_sha256": metadata["expert_checkpoint_sha256"],
                "noise_level": (
                    None if noise_levels is None else noise_levels[index]
                ),
                "phase_contract": metadata.get("phase_contract"),
                "source_action_spec": metadata["action_spec"],
                "action_projection": (
                    "identity_6d"
                    if metadata["action_spec"] == SINGLE_ARM_DELTA_POSE_6D.to_metadata()
                    else "drop_legacy_gripper_dimension"
                ),
                "phase_metadata_origin": "synthesized_or_verified_insert_only",
            }
            for index, (source, metadata) in enumerate(zip(sources, source_metadata))
        ]
        summary = {
            "schema_name": contract.schema_name,
            "schema_version": contract.schema_version,
            "task_mode": "insert_only",
            "vitacformer_contract": contract.to_metadata(),
            "sources": source_summary,
            "episode_count": len(converted),
            "total_steps": total_steps,
            "split_sha256": split["split_sha256"],
            "frame_metadata": {
                "phase_id": True,
                "control_source": True,
                "environment_seed": True,
                "noise_level": noise_levels is not None,
            },
        }
        atomic_write_json(staging / "dataset_meta.json", summary)
        atomic_write_yaml(
            staging / "conversion_config.yaml",
            {
                "source_dirs": [str(source) for source in sources],
                "train_ratio": train_ratio,
                "split_seed": split_seed,
                "compression_level": compression_level,
                "task_mode": "insert_only",
                "contract_schema_version": contract.schema_version,
                "noise_levels": noise_levels,
            },
        )
        publish_staging_output(staging, output, overwrite)
        emit_event(event_callback, "conversion_completed", output=output, **summary)
        return summary
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
