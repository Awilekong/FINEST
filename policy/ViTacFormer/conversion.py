"""Convert policy-independent InsertJoco episodes to ViTacFormer v1 HDF5."""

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
    VITACFORMER_CONTRACT_V1,
    ViTacFormerContract,
    vitacformer_contract_for_task_mode,
    vitacformer_proprio_key,
)
from policy.proprioception import tcp_pose_9d


def _decode_video(
    path: Path,
    length: int,
    contract: ViTacFormerContract = VITACFORMER_CONTRACT_V1,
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
    contract: ViTacFormerContract = VITACFORMER_CONTRACT_V1,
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
    action_spec = (
        SINGLE_ARM_DELTA_POSE_6D
        if contract.action_dim == 6
        else SINGLE_ARM_DELTA_POSE_GRIPPER_7D
    )
    if metadata.get("benchmark_contract") != benchmark_contract.to_metadata():
        raise ValueError(f"{source} does not implement the selected InsertJoco contract")
    if metadata.get("action_spec") != action_spec.to_metadata():
        raise ValueError(f"{source} action contract does not match task_mode")
    environment = metadata.get("environment_config")
    identity = metadata.get("environment_identity")
    if not isinstance(environment, dict) or not isinstance(identity, dict):
        raise ValueError(f"{source} has invalid environment metadata")
    if canonical_hash(environment) != identity.get("environment_sha256"):
        raise ValueError(f"{source} environment config hash mismatch")
    return metadata


def _source_records(
    source: Path,
    source_index: int,
    contract: ViTacFormerContract = VITACFORMER_CONTRACT_V1,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    metadata = _validate_source_metadata(source, contract)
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
                "task_id": episode_meta["task_id"],
                "task_variant": episode_meta["task_variant"],
                "asset_id": episode_meta["asset_id"],
                "control_dt": float(episode_meta["control_dt"]),
                "render_fps": int(episode_meta["render_fps"]),
                "stable_success_step": int(episode_meta["stable_success_step"]),
                "converted_length": length,
            }
        )
    return metadata, records


def _assign_split(
    records: list[dict[str, Any]],
    ratio: float,
    seed: int,
    contract: ViTacFormerContract = VITACFORMER_CONTRACT_V1,
) -> dict[str, Any]:
    count = len(records)
    if ratio == 1.0:
        train_positions = set(range(count))
    else:
        train_count = int(count * ratio)
        if not 0 < train_count < count:
            raise ValueError("train_ratio creates an empty train or validation split")
        permutation = np.random.default_rng(seed).permutation(count)
        train_positions = {int(value) for value in permutation[:train_count]}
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
    proprio: np.ndarray,
    wrench_raw: np.ndarray,
    wrench_processed: np.ndarray,
    action: np.ndarray,
    timestamp: np.ndarray,
    images: dict[str, np.ndarray],
    record: dict[str, Any],
    compression_level: int,
    contract: ViTacFormerContract = VITACFORMER_CONTRACT_V1,
) -> None:
    import cv2
    import h5py

    length = len(proprio)
    numeric_chunk = min(64, length)
    with h5py.File(path, "w") as root:
        observations = root.create_group("observations")
        observations.create_dataset(
            vitacformer_proprio_key(contract),
            data=proprio,
            chunks=(numeric_chunk, proprio.shape[1]),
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
        root.attrs["schema_name"] = contract.schema_name
        root.attrs["schema_version"] = contract.schema_version
        root.attrs["capture_phase"] = contract.capture_phase
        root.attrs["action_target"] = contract.action_source
        root.attrs["source_episode"] = record["source_episode"]
        root.attrs["task_id"] = record["task_id"]
        root.attrs["task_variant"] = record["task_variant"]
        root.attrs["asset_id"] = "" if record["asset_id"] is None else record["asset_id"]


def _normalization(arrays: list[np.ndarray]) -> dict[str, Any]:
    value = np.concatenate(arrays, axis=0).astype(np.float64)
    return {
        "count": int(len(value)),
        "mean": value.mean(axis=0).tolist(),
        "std": np.maximum(value.std(axis=0), 1.0e-6).tolist(),
    }


def _tactile_feature_normalization(arrays: list[np.ndarray]) -> dict[str, Any]:
    total = np.zeros(VITACFORMER_CONTRACT_V1.tactile_feature_dim, dtype=np.float64)
    total_square = np.zeros_like(total)
    count = 0
    offsets = np.arange(
        VITACFORMER_CONTRACT_V1.tactile_history - 1,
        -1,
        -1,
        dtype=np.int64,
    ) * VITACFORMER_CONTRACT_V1.tactile_stride
    for value in arrays:
        anchors = np.arange(len(value), dtype=np.int64)[:, None]
        indices = np.maximum(anchors - offsets[None, :], 0)
        history = value[indices].astype(np.float64)
        relative = history - history[:, :1, :]
        features = np.concatenate((history, relative), axis=-1).reshape(
            -1, VITACFORMER_CONTRACT_V1.tactile_feature_dim
        )
        total += features.sum(axis=0)
        total_square += np.square(features).sum(axis=0)
        count += len(features)
    mean = total / count
    variance = np.maximum(total_square / count - np.square(mean), 0.0)
    return {
        "count": int(count),
        "mean": mean.tolist(),
        "std": np.maximum(np.sqrt(variance), 1.0e-6).tolist(),
    }


def convert_dataset(
    source_dirs: list[Path],
    output_dir: Path,
    *,
    train_ratio: float,
    split_seed: int,
    compression_level: int = 4,
    overwrite: bool = False,
    event_callback: EventCallback | None = None,
    task_mode: str = "insert_only",
) -> dict[str, Any]:
    import zarr

    contract = vitacformer_contract_for_task_mode(task_mode)
    sources = [repo_path(path) for path in source_dirs]
    if len(sources) != len(set(sources)):
        raise ValueError("Source dataset paths must be unique")
    output = repo_path(output_dir)
    source_metadata: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for source_index, source in enumerate(sources):
        metadata, source_items = _source_records(source, source_index, contract)
        source_metadata.append(metadata)
        records.extend(source_items)
    split = _assign_split(records, train_ratio, split_seed, contract)

    staging = prepare_staging_output(output, overwrite)
    episode_dir = staging / "episodes"
    episode_dir.mkdir()
    converted: list[dict[str, Any]] = []
    proprio_key = vitacformer_proprio_key(contract)
    train_values: dict[str, list[np.ndarray]] = {
        proprio_key: [],
        "wrist_wrench_processed": [],
        "action": [],
    }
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
            proprio = tcp_pose_9d(
                replay["data/eef_pos"][:length],
                replay["data/eef_quat_wxyz"][:length],
            )
            proprio = np.concatenate(
                (
                    proprio,
                    np.asarray(
                        replay["data/gripper_width"][:length],
                        dtype=np.float32,
                    ),
                ),
                axis=1,
            )
            wrench_raw = np.asarray(
                replay["data/wrist_wrench_raw"][:length], dtype=np.float32
            )
            wrench_processed = np.asarray(
                replay["data/wrist_wrench_processed"][:length], dtype=np.float32
            )
            action = np.asarray(
                replay[f"data/{contract.action_source}"][:length],
                dtype=np.float32,
            )
            timestamp = np.asarray(replay["data/timestamp"][:length], dtype=np.float64)
            frame_index = np.asarray(replay["data/frame_index"][:length]).reshape(-1)
            success = np.asarray(replay["data/success"][:length]).reshape(-1)
            expected_shapes = {
                proprio_key: (length, contract.proprio_dim),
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
            }
            actual = {
                proprio_key: proprio.shape,
                "wrist_wrench_raw": wrench_raw.shape,
                "wrist_wrench_processed": wrench_processed.shape,
                "action": action.shape,
                "timestamp": timestamp.shape,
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
                for value in (proprio, wrench_raw, wrench_processed, action, timestamp)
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
                proprio=proprio,
                wrench_raw=wrench_raw,
                wrench_processed=wrench_processed,
                action=action,
                timestamp=timestamp,
                images=images,
                record=record,
                compression_level=compression_level,
                contract=contract,
            )
            converted_record = {
                **record,
                "episode_id": episode_id,
                f"{proprio_key}_sha256": array_sha256(proprio),
                "wrist_wrench_processed_sha256": array_sha256(wrench_processed),
                "action_sha256": array_sha256(action),
                **{
                    f"{camera}_sha256": array_sha256(frames)
                    for camera, frames in images.items()
                },
            }
            converted.append(converted_record)
            if record["split"] == "train":
                train_values[proprio_key].append(proprio)
                train_values["wrist_wrench_processed"].append(wrench_processed)
                train_values["action"].append(action)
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
        normalization = {
            key: _normalization(values) for key, values in train_values.items()
        }
        normalization["tactile_features"] = _tactile_feature_normalization(
            train_values["wrist_wrench_processed"]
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
            }
            for index, (source, metadata) in enumerate(zip(sources, source_metadata))
        ]
        summary = {
            "schema_name": contract.schema_name,
            "schema_version": contract.schema_version,
            "task_mode": task_mode,
            "vitacformer_contract": contract.to_metadata(),
            "sources": source_summary,
            "episode_count": len(converted),
            "total_steps": total_steps,
            "split_sha256": split["split_sha256"],
        }
        atomic_write_json(staging / "dataset_meta.json", summary)
        atomic_write_yaml(
            staging / "conversion_config.yaml",
            {
                "source_dirs": [str(source) for source in sources],
                "train_ratio": train_ratio,
                "split_seed": split_seed,
                "compression_level": compression_level,
                "task_mode": task_mode,
            },
        )
        publish_staging_output(staging, output, overwrite)
        emit_event(event_callback, "conversion_completed", output=output, **summary)
        return summary
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
