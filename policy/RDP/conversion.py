"""Convert InsertJoco benchmark episodes into an RDP replay buffer."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.common import (
    array_sha256,
    atomic_write_json,
    atomic_write_yaml,
    canonical_hash,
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
from benchmark.storage import ZarrEpisodeStore
from policy.RDP.contract import (
    ACTION_REPRESENTATION,
    CAMERA_DATA_KEYS,
    EXPECTED_RDP_RELATIVE_ACTION,
    IDENTITY_FIELDS,
    REQUIRED_OUTPUT_FIELDS,
    REQUIRED_SOURCE_FIELDS,
    ImageTransform,
    RdpContract,
    rdp_contract_for_task_mode,
    validate_contract_metadata,
)

ProgressCallback = Callable[[int, int, dict[str, Any]], None]


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON mapping: {path}")
    return value


def _manifest_episode_dirs(source_dir: Path) -> list[Path]:
    manifest_path = source_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        return []
    records = []
    for line_number, line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid manifest line {line_number}: {manifest_path}"
            ) from error
        if record.get("status") == "success":
            relative_path = record.get("path")
            if not relative_path:
                raise ValueError(
                    f"Successful manifest line {line_number} has no episode path"
                )
            records.append((str(relative_path), source_dir / str(relative_path)))
    return [path for _, path in sorted(records)]


def discover_episode_dirs(source_dir: Path) -> list[Path]:
    """Discover accepted episode directories without reading staging data."""

    source_dir = repo_path(source_dir)
    if (source_dir / "meta.json").is_file() and (
        source_dir / "replay.zarr"
    ).is_dir():
        return [source_dir]

    manifest_dirs = _manifest_episode_dirs(source_dir)
    if manifest_dirs:
        episode_dirs = manifest_dirs
    elif (source_dir / "success").is_dir():
        episode_dirs = sorted(
            path
            for path in (source_dir / "success").glob("episode_*")
            if path.is_dir()
        )
    else:
        episode_dirs = sorted(
            path for path in source_dir.glob("episode_*") if path.is_dir()
        )

    if not episode_dirs:
        raise ValueError(f"No successful episode directories found in {source_dir}")
    missing = [
        path
        for path in episode_dirs
        if not (path / "meta.json").is_file()
        or not (path / "replay.zarr").is_dir()
    ]
    if missing:
        raise ValueError(f"Incomplete episode directories: {missing}")
    return episode_dirs


def _validate_identity(
    reference: dict[str, Any] | None,
    meta: dict[str, Any],
    episode_dir: Path,
) -> dict[str, Any]:
    identity = {key: meta.get(key) for key in IDENTITY_FIELDS}
    if reference is None:
        return identity
    mismatches = [
        key
        for key in IDENTITY_FIELDS
        if canonical_hash(reference.get(key)) != canonical_hash(identity.get(key))
    ]
    if mismatches:
        raise ValueError(
            f"Episode identity differs for {episode_dir}: {mismatches}. "
            "Convert each task/variant/asset and rollout contract separately."
        )
    return reference


def _validate_source_episode(
    episode_dir: Path,
    meta: dict[str, Any],
    replay: Any,
    *,
    contract: RdpContract,
) -> dict[str, np.ndarray]:
    if meta.get("schema_name") != "insertjoco.raw_episode":
        raise ValueError(f"Unsupported raw schema in {episode_dir}")
    if int(meta.get("schema_version", -1)) != contract.raw_schema_version:
        raise ValueError(f"Unsupported raw schema version in {episode_dir}")
    if meta.get("capture_phase") != "pre_action":
        raise ValueError(f"RDP conversion requires pre_action capture: {episode_dir}")
    if meta.get("action_spec_id") != contract.raw_action_spec_id:
        raise ValueError(f"Unsupported action contract in {episode_dir}")
    if meta.get("demonstration_mode", "insert_only") != contract.task_mode:
        raise ValueError(f"Unsupported demonstration mode in {episode_dir}")
    if not bool(meta.get("stable_success")):
        raise ValueError(f"Episode is not a stable success: {episode_dir}")

    steps = int(meta["steps"])
    if steps <= 1:
        raise ValueError(f"Episode is too short: {episode_dir}")
    episode_ends = np.asarray(replay["meta/episode_ends"][:], dtype=np.int64)
    if not np.array_equal(episode_ends, np.asarray([steps], dtype=np.int64)):
        raise ValueError(
            f"Raw episode_ends does not match meta.steps in {episode_dir}"
        )

    data_group = replay["data"]
    required_fields = REQUIRED_SOURCE_FIELDS + (
        ("demonstration_action",)
        if contract.task_mode == "grasp_then_insert"
        else ()
    )
    missing = [key for key in required_fields if key not in data_group]
    if missing:
        raise ValueError(f"Missing source fields in {episode_dir}: {missing}")
    changed_lengths = [
        key for key in data_group.array_keys() if data_group[key].shape[0] != steps
    ]
    if changed_lengths:
        raise ValueError(
            f"Source arrays do not match meta.steps in {episode_dir}: "
            f"{changed_lengths}"
        )

    arrays = {
        key: np.asarray(data_group[key][:]) for key in required_fields
    }
    for key in (
        "eef_pos",
        "eef_quat_wxyz",
        "gripper_width",
        "wrist_wrench_processed",
        "timestamp",
    ):
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"Non-finite {key} in {episode_dir}")

    if arrays["eef_pos"].shape != (steps, 3):
        raise ValueError(f"Invalid eef_pos shape in {episode_dir}")
    if arrays["eef_quat_wxyz"].shape != (steps, 4):
        raise ValueError(f"Invalid eef_quat_wxyz shape in {episode_dir}")
    if arrays["gripper_width"].shape != (steps, 1):
        raise ValueError(f"Invalid gripper_width shape in {episode_dir}")
    if arrays["wrist_wrench_processed"].shape != (steps, 6):
        raise ValueError(f"Invalid processed wrench shape in {episode_dir}")
    if contract.task_mode == "grasp_then_insert":
        demonstration_action = arrays["demonstration_action"]
        if demonstration_action.shape != (steps, 7):
            raise ValueError(f"Invalid demonstration_action shape in {episode_dir}")
        if not np.isfinite(demonstration_action).all():
            raise ValueError(f"Non-finite demonstration_action in {episode_dir}")
        if np.any(
            (demonstration_action[:, 6] < 0.0)
            | (demonstration_action[:, 6] > 0.08)
        ):
            raise ValueError(f"Invalid demonstrated gripper width in {episode_dir}")

    frame_index = arrays["frame_index"].reshape(-1)
    if not np.array_equal(frame_index, np.arange(steps)):
        raise ValueError(f"Non-contiguous frame_index in {episode_dir}")
    timestamps = arrays["timestamp"].reshape(-1)
    control_dt = float(meta["control_dt"])
    if timestamps.shape != (steps,) or not np.allclose(
        np.diff(timestamps), control_dt, rtol=0.0, atol=1.0e-9
    ):
        raise ValueError(f"Timestamp/control_dt mismatch in {episode_dir}")

    invalid = arrays["invalid_physics"].reshape(-1).astype(bool)
    if invalid.any():
        raise ValueError(f"Episode contains invalid physics: {episode_dir}")
    success = arrays["success"].reshape(-1).astype(bool)
    stable_end = int(meta["stable_success_step"])
    stable_steps = int(meta["stable_success_steps"])
    if not 0 <= stable_end < steps or stable_steps <= 0:
        raise ValueError(f"Invalid stable success metadata in {episode_dir}")
    stable_start = stable_end - stable_steps + 1
    if stable_start < 0 or not success[stable_start : stable_end + 1].all():
        raise ValueError(f"Stable success window is invalid in {episode_dir}")

    quaternion_norm = np.linalg.norm(arrays["eef_quat_wxyz"], axis=1)
    if not np.allclose(quaternion_norm, 1.0, rtol=0.0, atol=1.0e-3):
        raise ValueError(f"Non-unit eef quaternion in {episode_dir}")
    return arrays


def _observation_and_target_indices(
    *,
    steps: int,
    stable_success_step: int,
    temporal_stride: int,
) -> tuple[np.ndarray, np.ndarray]:
    if temporal_stride <= 0:
        raise ValueError("temporal_stride must be positive")
    observation_indices = np.arange(
        0, stable_success_step + 1, temporal_stride, dtype=np.int64
    )
    if observation_indices[-1] != stable_success_step:
        observation_indices = np.concatenate(
            [
                observation_indices,
                np.asarray([stable_success_step], dtype=np.int64),
            ]
        )
    target_indices = np.empty_like(observation_indices)
    target_indices[:-1] = observation_indices[1:]
    target_indices[-1] = min(
        int(observation_indices[-1]) + temporal_stride,
        steps - 1,
    )
    return observation_indices, target_indices


def quaternion_wxyz_to_pose_9d(
    position: np.ndarray,
    quaternion_wxyz: np.ndarray,
) -> np.ndarray:
    """Convert position and wxyz quaternion into RDP's position+rotation6d."""

    from scipy.spatial.transform import Rotation

    position = np.asarray(position, dtype=np.float64)
    quaternion_wxyz = np.asarray(quaternion_wxyz, dtype=np.float64)
    quaternion_xyzw = quaternion_wxyz[:, [1, 2, 3, 0]]
    quaternion_xyzw /= np.linalg.norm(
        quaternion_xyzw, axis=1, keepdims=True
    )
    rotation = Rotation.from_quat(quaternion_xyzw).as_matrix()
    rotation_6d = rotation[:, :, :2].swapaxes(1, 2).reshape(-1, 6)
    return np.ascontiguousarray(
        np.concatenate([position, rotation_6d], axis=1),
        dtype=np.float32,
    )


def _letterbox_rgb(
    image: np.ndarray,
    transform: ImageTransform,
) -> np.ndarray:
    image = np.asarray(image)
    if transform.mode == "original":
        return np.ascontiguousarray(image)
    source_height, source_width = image.shape[:2]
    if (source_height, source_width) == (transform.height, transform.width):
        return np.ascontiguousarray(image)

    import cv2

    scale = min(
        transform.width / source_width,
        transform.height / source_height,
    )
    resized_width = max(1, round(source_width * scale))
    resized_height = max(1, round(source_height * scale))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=interpolation,
    )
    canvas = np.full(
        (transform.height, transform.width, 3),
        transform.pad_value,
        dtype=np.uint8,
    )
    top = (transform.height - resized_height) // 2
    left = (transform.width - resized_width) // 2
    canvas[top : top + resized_height, left : left + resized_width] = resized
    return np.ascontiguousarray(canvas)


def _decode_selected_video(
    path: Path,
    *,
    expected_frames: int,
    selected_indices: np.ndarray,
    transform: ImageTransform,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    import av

    selected_positions = {
        int(frame_index): position
        for position, frame_index in enumerate(selected_indices)
    }
    selected_frames: list[np.ndarray | None] = [None] * len(selected_indices)
    decoded_count = 0
    source_shape: tuple[int, int, int] | None = None
    with av.open(str(path), mode="r") as container:
        for frame in container.decode(video=0):
            value = frame.to_ndarray(format="rgb24")
            if source_shape is None:
                source_shape = tuple(int(item) for item in value.shape)
            elif value.shape != source_shape:
                raise ValueError(f"Video frame shape changed in {path}")
            output_position = selected_positions.get(decoded_count)
            if output_position is not None:
                selected_frames[output_position] = _letterbox_rgb(
                    value, transform
                )
            decoded_count += 1
    if decoded_count != expected_frames:
        raise ValueError(
            f"{path} decoded {decoded_count} frames, expected {expected_frames}"
        )
    if source_shape is None or any(frame is None for frame in selected_frames):
        raise ValueError(f"Could not decode all selected frames from {path}")
    return (
        np.stack(selected_frames).astype(np.uint8, copy=False),
        source_shape,
    )


def _convert_episode(
    episode_dir: Path,
    *,
    meta: dict[str, Any],
    image_transform: ImageTransform,
    temporal_stride: int,
    nominal_gripper_width: float,
    contract: RdpContract,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    import zarr

    replay = zarr.open_group(str(episode_dir / "replay.zarr"), mode="r")
    arrays = _validate_source_episode(
        episode_dir,
        meta,
        replay,
        contract=contract,
    )
    steps = int(meta["steps"])
    observation_indices, target_indices = _observation_and_target_indices(
        steps=steps,
        stable_success_step=int(meta["stable_success_step"]),
        temporal_stride=temporal_stride,
    )

    pose_9d = quaternion_wxyz_to_pose_9d(
        arrays["eef_pos"],
        arrays["eef_quat_wxyz"],
    )
    if contract.task_mode == "grasp_then_insert":
        gripper = np.asarray(
            arrays["gripper_width"][observation_indices],
            dtype=np.float32,
        )
        target_gripper = np.asarray(
            arrays["demonstration_action"][observation_indices, 6:7],
            dtype=np.float32,
        )
    else:
        gripper = np.full(
            (len(observation_indices), 1),
            nominal_gripper_width,
            dtype=np.float32,
        )
        target_gripper = np.full_like(gripper, nominal_gripper_width)
    action = np.concatenate(
        [pose_9d[target_indices], target_gripper], axis=1
    ).astype(np.float32, copy=False)

    output: dict[str, np.ndarray] = {
        "left_robot_tcp_pose": pose_9d[observation_indices],
        "left_robot_gripper_width": gripper,
        "left_robot_tcp_wrench": np.asarray(
            arrays["wrist_wrench_processed"][observation_indices],
            dtype=np.float32,
        ),
        "action": np.ascontiguousarray(action),
        "timestamp": np.asarray(
            arrays["timestamp"][observation_indices], dtype=np.float64
        ),
        "source_frame_index": observation_indices[:, None],
        "target_source_frame_index": target_indices[:, None],
    }

    source_image_shapes: dict[str, list[int]] = {}
    for source_camera, output_key in CAMERA_DATA_KEYS.items():
        video_path = episode_dir / "videos" / f"{source_camera}.mp4"
        if not video_path.is_file():
            raise FileNotFoundError(f"Missing camera video: {video_path}")
        frames, source_shape = _decode_selected_video(
            video_path,
            expected_frames=steps,
            selected_indices=observation_indices,
            transform=image_transform,
        )
        output[output_key] = frames
        source_image_shapes[source_camera] = list(source_shape)

    record = {
        "source_episode": str(episode_dir),
        "attempt_index": int(meta["attempt_index"]),
        "environment_seed": int(meta["seed"]),
        "source_steps": steps,
        "stable_success_step": int(meta["stable_success_step"]),
        "converted_steps": len(observation_indices),
        "source_frame_start": int(observation_indices[0]),
        "source_frame_end": int(observation_indices[-1]),
        "terminal_target_source_frame": int(target_indices[-1]),
        "terminal_target_repeated": bool(
            target_indices[-1] == observation_indices[-1]
        ),
        "source_image_shapes": source_image_shapes,
        "output_hashes": {
            key: array_sha256(value) for key, value in output.items()
        },
    }
    return output, record


def validate_converted_dataset(dataset_dir: Path) -> dict[str, Any]:
    """Validate the RDP-facing Zarr layout without importing upstream RDP."""

    import zarr

    dataset_dir = repo_path(dataset_dir)
    metadata = _read_json(dataset_dir / "dataset_meta.json")
    contract_metadata = metadata.get("rdp_contract")
    if not isinstance(contract_metadata, dict):
        raise TypeError("Converted RDP dataset is missing rdp_contract")
    contract = validate_contract_metadata(contract_metadata)
    if metadata.get("task_mode") != contract.task_mode:
        raise ValueError("Converted RDP task_mode does not match its contract")
    replay_path = dataset_dir / "replay_buffer.zarr"
    root = zarr.open_group(str(replay_path), mode="r")
    if dict(root.attrs.get("rdp_contract") or {}) != contract.to_metadata():
        raise ValueError("RDP replay attrs do not match dataset contract")
    if root.attrs.get("task_mode") != contract.task_mode:
        raise ValueError("RDP replay attrs task_mode does not match metadata")
    environment_identity = metadata.get("environment_identity")
    converted_identity = metadata.get("identity")
    if not isinstance(environment_identity, dict) or not isinstance(
        converted_identity, dict
    ):
        raise TypeError("Converted RDP dataset is missing environment identity")
    if environment_identity.get("asset_id") is not None and not str(
        environment_identity.get("asset_sha256") or ""
    ):
        raise ValueError("Converted RDP dataset is missing asset_sha256")
    for key in ("task_id", "task_variant", "asset_id", "asset_sha256"):
        if canonical_hash(converted_identity.get(key)) != canonical_hash(
            environment_identity.get(key)
        ):
            raise ValueError(f"Converted RDP environment {key} mismatch")
    if "data" not in root or "meta/episode_ends" not in root:
        raise ValueError(f"Invalid RDP replay buffer layout: {replay_path}")
    data = root["data"]
    missing = [key for key in REQUIRED_OUTPUT_FIELDS if key not in data]
    if missing:
        raise ValueError(f"Converted replay buffer is missing fields: {missing}")

    episode_ends = np.asarray(root["meta/episode_ends"][:], dtype=np.int64)
    if (
        episode_ends.ndim != 1
        or len(episode_ends) == 0
        or np.any(np.diff(episode_ends) <= 0)
    ):
        raise ValueError("Converted episode_ends must be strictly increasing")
    total_steps = int(episode_ends[-1])
    changed_lengths = [
        key for key in data.array_keys() if data[key].shape[0] != total_steps
    ]
    if changed_lengths:
        raise ValueError(
            f"Converted arrays have inconsistent lengths: {changed_lengths}"
        )
    expected_shapes = {
        "left_robot_tcp_pose": (9,),
        "left_robot_gripper_width": (1,),
        "left_robot_tcp_wrench": (6,),
        "action": (10,),
        "source_frame_index": (1,),
        "target_source_frame_index": (1,),
    }
    for key, shape in expected_shapes.items():
        if data[key].shape[1:] != shape:
            raise ValueError(
                f"Converted {key} has shape {data[key].shape[1:]}, expected {shape}"
            )
    for key in ("external_img", "left_wrist_img"):
        if data[key].dtype != np.dtype(np.uint8):
            raise ValueError(f"Converted {key} must be uint8")
        if len(data[key].shape) != 4 or data[key].shape[-1] != 3:
            raise ValueError(f"Converted {key} must be THWC RGB")
    for key in (
        "left_robot_tcp_pose",
        "left_robot_gripper_width",
        "left_robot_tcp_wrench",
        "action",
        "timestamp",
    ):
        if not np.isfinite(data[key][:]).all():
            raise ValueError(f"Converted {key} contains non-finite values")

    pose = np.asarray(data["left_robot_tcp_pose"][:], dtype=np.float64)
    first_axis = pose[:, 3:6]
    second_axis = pose[:, 6:9]
    if (
        not np.allclose(np.linalg.norm(first_axis, axis=1), 1.0, atol=1.0e-5)
        or not np.allclose(
            np.linalg.norm(second_axis, axis=1), 1.0, atol=1.0e-5
        )
        or not np.allclose(
            np.sum(first_axis * second_axis, axis=1), 0.0, atol=1.0e-5
        )
    ):
        raise ValueError("Converted TCP rotation6d is not orthonormal")
    return {
        "dataset_dir": str(dataset_dir),
        "task_mode": contract.task_mode,
        "schema_version": contract.schema_version,
        "episode_count": len(episode_ends),
        "total_steps": total_steps,
        "episode_ends": episode_ends.tolist(),
        "image_shapes_hwc": {
            key: list(data[key].shape[1:])
            for key in ("external_img", "left_wrist_img")
        },
    }


def convert_dataset(
    source_dir: Path,
    output_dir: Path,
    *,
    image_transform: ImageTransform | None = None,
    temporal_stride: int = 1,
    nominal_gripper_width: float = 0.04,
    overwrite: bool = False,
    progress_callback: ProgressCallback | None = None,
    task_mode: str = "insert_only",
) -> dict[str, Any]:
    """Convert successful raw episodes into one cumulative RDP Zarr dataset."""

    import zarr

    contract = rdp_contract_for_task_mode(task_mode)
    if image_transform is None:
        image_transform = ImageTransform()
    image_transform.validate()
    if temporal_stride <= 0:
        raise ValueError("temporal_stride must be positive")
    if not np.isfinite(nominal_gripper_width) or nominal_gripper_width < 0:
        raise ValueError("nominal_gripper_width must be finite and non-negative")

    source_dir = repo_path(source_dir)
    output_dir = repo_path(output_dir)
    source_dataset_meta_path = source_dir / "dataset_meta.json"
    if not source_dataset_meta_path.is_file():
        raise FileNotFoundError(
            "RDP conversion requires collection-level dataset_meta.json"
        )
    source_dataset_meta = _read_json(source_dataset_meta_path)
    raw_contract = {
        1: BENCHMARK_DATASET_CONTRACT_V1,
        2: BENCHMARK_DATASET_CONTRACT_V2,
        3: BENCHMARK_DATASET_CONTRACT_V3,
    }[contract.raw_schema_version]
    raw_action_spec = (
        SINGLE_ARM_DELTA_POSE_6D
        if contract.benchmark_action_dim == 6
        else SINGLE_ARM_DELTA_POSE_GRIPPER_7D
    )
    if source_dataset_meta.get("benchmark_contract") != raw_contract.to_metadata():
        raise ValueError("Raw dataset contract does not match RDP task_mode")
    if source_dataset_meta.get("action_spec") != raw_action_spec.to_metadata():
        raise ValueError("Raw dataset action contract does not match RDP task_mode")
    if source_dataset_meta.get("demonstration_mode") != contract.task_mode:
        raise ValueError("Raw dataset demonstration mode does not match RDP task_mode")
    environment_identity = source_dataset_meta.get("environment_identity")
    environment_config = source_dataset_meta.get("environment_config")
    if not isinstance(environment_identity, dict) or not isinstance(
        environment_config, dict
    ):
        raise ValueError(
            "Source dataset metadata must contain environment_identity "
            "and environment_config"
        )
    if environment_identity.get("asset_id") is not None and not str(
        environment_identity.get("asset_sha256") or ""
    ):
        raise ValueError("Source dataset environment identity is missing asset_sha256")
    if canonical_hash(environment_config) != str(
        environment_identity.get("environment_sha256")
    ):
        raise ValueError(
            "Source environment_config does not match "
            "environment_identity.environment_sha256"
        )
    episode_dirs = discover_episode_dirs(source_dir)
    staging = prepare_staging_output(output_dir, overwrite)
    identity: dict[str, Any] | None = None
    records: list[dict[str, Any]] = []
    try:
        replay_root = zarr.group(
            store=zarr.DirectoryStore(str(staging / "replay_buffer.zarr"))
        )
        store = ZarrEpisodeStore.create_empty(root=replay_root)
        for output_episode_index, episode_dir in enumerate(episode_dirs):
            meta = _read_json(episode_dir / "meta.json")
            identity = _validate_identity(identity, meta, episode_dir)
            episode_data, record = _convert_episode(
                episode_dir,
                meta=meta,
                image_transform=image_transform,
                temporal_stride=temporal_stride,
                nominal_gripper_width=nominal_gripper_width,
                contract=contract,
            )
            store.append_episode(episode_data, compressors="disk")
            records.append(
                {
                    "output_episode_index": output_episode_index,
                    "output_end": store.total_steps,
                    **record,
                }
            )
            if progress_callback is not None:
                progress_callback(
                    len(records),
                    len(episode_dirs),
                    records[-1],
                )

        output_image_shapes = {
            key: list(store.data[key].shape[1:])
            for key in ("external_img", "left_wrist_img")
        }
        assert identity is not None
        for key in ("task_id", "task_variant", "asset_id"):
            if canonical_hash(identity.get(key)) != canonical_hash(
                environment_identity.get(key)
            ):
                raise ValueError(
                    f"Source environment identity {key} does not match episodes"
                )
        converted_identity = {
            **identity,
            "asset_sha256": environment_identity.get("asset_sha256"),
        }
        root_metadata = {
            "schema_name": contract.schema_name,
            "schema_version": contract.schema_version,
            "task_mode": contract.task_mode,
            "rdp_contract": contract.to_metadata(),
            "action_representation": ACTION_REPRESENTATION,
            "expected_rdp_relative_action": EXPECTED_RDP_RELATIVE_ACTION,
            "capture_phase": "pre_action",
            "image_color_space": "RGB",
            "image_layout": "THWC",
            "image_transform": image_transform.to_metadata(),
            "image_shapes_hwc": output_image_shapes,
            "temporal_stride": temporal_stride,
            "converted_control_dt": float(identity["control_dt"])
            * temporal_stride,
            "nominal_gripper_width": nominal_gripper_width,
            "identity": converted_identity,
        }
        store.root.attrs.update(root_metadata)

        summary = {
            **root_metadata,
            "source_dataset": str(source_dir),
            "source_dataset_meta_sha256": (
                canonical_hash(source_dataset_meta)
                if source_dataset_meta is not None
                else None
            ),
            "environment_identity": environment_identity,
            "environment_config": environment_config,
            "episode_count": len(records),
            "total_steps": store.total_steps,
            "episode_ends": store.episode_ends[:].tolist(),
        }
        atomic_write_json(staging / "dataset_meta.json", summary)
        atomic_write_json(
            staging / "conversion_manifest.json",
            {"episodes": records},
        )
        atomic_write_yaml(
            staging / "conversion_config.yaml",
            {
                "source_dir": str(source_dir),
                "output_dir": str(output_dir),
                "image": image_transform.to_metadata(),
                "temporal_stride": temporal_stride,
                "nominal_gripper_width": nominal_gripper_width,
                "task_mode": contract.task_mode,
            },
        )
        validate_converted_dataset(staging)
        publish_staging_output(staging, output_dir, overwrite)
        return summary
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
