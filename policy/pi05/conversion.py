"""Convert InsertJoco raw expert episodes to openpi-compatible LeRobot v2.1."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import dataclass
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
    file_sha256,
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

from .config import ConvertConfig, SuiteConvertConfig
from .contract import (
    PI05_LEROBOT_CONTRACT_V1,
    PI05_STATE_SOURCE_FIELDS,
    Pi05LeRobotContract,
    pi05_contract_for_repo_id,
    pi05_contract_for_task_mode,
    pi05_state_from_fields,
    regular_insert_2mm_suite_metadata,
    validate_image,
    validate_state_action,
)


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


def _raw_contract_for(contract: Pi05LeRobotContract):
    """Raw ``insertjoco.raw_episode`` contract a π0.5 contract consumes."""

    try:
        return {
            1: BENCHMARK_DATASET_CONTRACT_V1,
            2: BENCHMARK_DATASET_CONTRACT_V2,
            3: BENCHMARK_DATASET_CONTRACT_V3,
        }[contract.schema_version]
    except KeyError as error:
        raise ValueError(
            f"π0.5 contract v{contract.schema_version} has no raw schema"
        ) from error


def _validate_dataset_identity(
    dataset_meta: dict[str, Any],
    *,
    expected_asset_id: str,
    contract: Pi05LeRobotContract = PI05_LEROBOT_CONTRACT_V1,
) -> None:
    benchmark_contract = _raw_contract_for(contract)
    action_spec = (
        SINGLE_ARM_DELTA_POSE_6D
        if contract.schema_version == 1
        else SINGLE_ARM_DELTA_POSE_GRIPPER_7D
    )
    if dataset_meta.get("schema_name") != benchmark_contract.schema_name:
        raise ValueError("Raw dataset schema_name is not insertjoco.raw_episode")
    if dataset_meta.get("benchmark_contract") != (
        benchmark_contract.to_metadata()
    ):
        raise ValueError("Raw dataset does not implement the selected InsertJoco contract")
    if dataset_meta.get("action_spec") != action_spec.to_metadata():
        raise ValueError("π0.5 conversion raw action contract does not match task_mode")
    expected_mode = contract.task_mode
    actual_mode = str(dataset_meta.get("demonstration_mode", "insert_only"))
    if actual_mode != expected_mode:
        raise ValueError("Raw dataset demonstration_mode does not match task_mode")
    identity = dataset_meta.get("environment_identity", {})
    expected_identity = {
        "task_id": contract.task_id,
        "task_variant": contract.task_variant,
        "asset_id": expected_asset_id,
    }
    mismatches = [
        key for key, value in expected_identity.items() if identity.get(key) != value
    ]
    if mismatches:
        raise ValueError(f"Raw dataset environment identity mismatch: {mismatches}")
    if canonical_hash(dataset_meta["environment_config"]) != identity.get(
        "environment_sha256"
    ):
        raise ValueError("Raw dataset environment config hash mismatch")


def _episode_records(
    source_dir: Path,
    dataset_meta: dict[str, Any],
    *,
    require_complete: bool,
    max_episodes: int | None,
    contract: Pi05LeRobotContract = PI05_LEROBOT_CONTRACT_V1,
) -> list[dict[str, Any]]:
    summary = _load_json(source_dir / "collection_summary.json")
    if require_complete and not bool(summary.get("complete")):
        raise ValueError("Raw collection is not complete")
    manifest_path = source_dir / "manifest.jsonl"
    entries = _load_manifest(manifest_path)
    successes = sorted(
        (entry for entry in entries if entry.get("status") == "success"),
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

    benchmark_contract = _raw_contract_for(contract)
    action_spec = (
        SINGLE_ARM_DELTA_POSE_6D
        if contract.schema_version == 1
        else SINGLE_ARM_DELTA_POSE_GRIPPER_7D
    )
    identity = dataset_meta["environment_identity"]
    stable_success_steps = int(dataset_meta["stable_success_steps"])
    records: list[dict[str, Any]] = []
    rollout_signature: str | None = None
    for episode_id, entry in enumerate(successes):
        expected_path = f"success/episode_{episode_id:06d}"
        if entry["path"] != expected_path:
            raise ValueError(
                f"Success episodes are not contiguous: expected {expected_path}"
            )
        meta = _load_json(source_dir / expected_path / "meta.json")
        expected_meta = {
            "schema_name": benchmark_contract.schema_name,
            "schema_version": benchmark_contract.schema_version,
            "attempt_index": int(entry["attempt_index"]),
            "seed": int(entry["seed"]),
            "stable_success": True,
            "stable_success_steps": stable_success_steps,
            "capture_phase": contract.capture_phase,
            "task_id": identity["task_id"],
            "task_variant": identity["task_variant"],
            "asset_id": identity["asset_id"],
            "camera_names": list(contract.source_cameras),
            "render_fps": contract.fps,
            "action_spec_id": action_spec.spec_id,
            "action_ema_enabled": True,
        }
        mismatches = [
            key for key, value in expected_meta.items() if meta.get(key) != value
        ]
        if mismatches:
            raise ValueError(
                f"Raw episode metadata mismatch in {expected_path}: {mismatches}"
            )
        if not np.isclose(float(meta["control_dt"]), contract.control_dt):
            raise ValueError(f"Raw episode control_dt mismatch in {expected_path}")
        if int(entry["stable_success_step"]) != int(meta["stable_success_step"]):
            raise ValueError(f"Manifest stable-success mismatch in {expected_path}")
        if int(entry["steps"]) != int(meta["steps"]):
            raise ValueError(f"Manifest step count mismatch in {expected_path}")

        converted_length = int(meta["stable_success_step"]) + 1
        if not 0 < converted_length <= int(meta["steps"]):
            raise ValueError(f"Invalid converted length in {expected_path}")
        signature_payload = {
            "control_dt": float(meta["control_dt"]),
            "render_fps": int(meta["render_fps"]),
            "camera_names": meta["camera_names"],
            "action_ema_enabled": bool(meta["action_ema_enabled"]),
            "action_ema_factor": float(meta["action_ema_factor"]),
            "policy_observation_slices": meta["policy_observation_slices"],
            "actor_observation_dim": int(meta["actor_observation_dim"]),
        }
        signature = canonical_hash(signature_payload)
        if rollout_signature is None:
            rollout_signature = signature
        elif signature != rollout_signature:
            raise ValueError("Raw episodes have different rollout contracts")

        records.append(
            {
                "episode_id": episode_id,
                "source_episode": expected_path,
                "attempt_index": int(entry["attempt_index"]),
                "environment_seed": int(entry["seed"]),
                "source_steps": int(meta["steps"]),
                "stable_success_step": int(meta["stable_success_step"]),
                "converted_length": converted_length,
                "rollout_contract_sha256": signature,
            }
        )
    return records


def _load_episode_arrays(
    episode_dir: Path,
    *,
    length: int,
    stable_success_steps: int,
    contract: Pi05LeRobotContract = PI05_LEROBOT_CONTRACT_V1,
) -> tuple[np.ndarray, np.ndarray]:
    import zarr

    replay = zarr.open_group(str(episode_dir / "replay.zarr"), mode="r")
    # Hand the raw fields to the same assembler the policy server uses, so
    # training and serving cannot lay the state out differently.
    state = pi05_state_from_fields(
        {
            name: np.asarray(replay[f"data/{name}"][:length])
            for name in PI05_STATE_SOURCE_FIELDS
        },
        contract=contract,
    )
    action_dataset = (
        "applied_action"
        if contract.training_action_target == "applied_action"
        else "demonstration_action"
    )
    action = np.asarray(replay[f"data/{action_dataset}"][:length], dtype=np.float32)
    validate_state_action(state, action, length=length, contract=contract)

    frame_index = np.asarray(replay["data/frame_index"][:length]).reshape(-1)
    if not np.array_equal(frame_index, np.arange(length)):
        raise ValueError(f"Non-contiguous frame indices in {episode_dir}")
    timestamps = np.asarray(replay["data/timestamp"][:length]).reshape(-1)
    expected_timestamps = np.arange(length, dtype=np.float64) * (
        contract.control_dt
    )
    if not np.allclose(timestamps, expected_timestamps, atol=1.0e-8):
        raise ValueError(f"Unexpected timestamps in {episode_dir}")
    success = np.asarray(replay["data/success"][:length]).reshape(-1)
    if length < stable_success_steps or not success[-stable_success_steps:].all():
        raise ValueError(f"Episode does not end in stable success: {episode_dir}")
    return state, action


def _write_episode(
    dataset: Any,
    source_episode: Path,
    state: np.ndarray,
    action: np.ndarray,
    *,
    task: str,
    contract: Pi05LeRobotContract = PI05_LEROBOT_CONTRACT_V1,
) -> dict[str, str]:
    import av

    video_paths = {
        camera: source_episode / "videos" / f"{camera}.mp4"
        for camera in contract.source_cameras
    }
    decoded_hashes = {camera: hashlib.sha256() for camera in contract.source_cameras}
    with (
        av.open(str(video_paths["front"]), mode="r") as front_container,
        av.open(str(video_paths["wrist"]), mode="r") as wrist_container,
    ):
        decoders = {
            "front": iter(front_container.decode(video=0)),
            "wrist": iter(wrist_container.decode(video=0)),
        }
        for frame_index in range(len(state)):
            images: dict[str, np.ndarray] = {}
            for camera in contract.source_cameras:
                try:
                    frame = next(decoders[camera])
                except StopIteration as error:
                    raise ValueError(
                        f"{video_paths[camera]} ended before frame {frame_index}"
                    ) from error
                image = validate_image(
                    camera,
                    frame.to_ndarray(format="rgb24").astype(np.uint8, copy=False),
                    contract=contract,
                )
                decoded_hashes[camera].update(np.ascontiguousarray(image).tobytes())
                images[camera] = image
            dataset.add_frame(
                {
                    "image": images["front"],
                    "wrist_image": images["wrist"],
                    "state": state[frame_index],
                    "actions": action[frame_index],
                    "task": task,
                }
            )
    dataset.save_episode()
    return {
        "front_decoded_sha256": decoded_hashes["front"].hexdigest(),
        "wrist_decoded_sha256": decoded_hashes["wrist"].hexdigest(),
        "front_video_sha256": file_sha256(video_paths["front"]),
        "wrist_video_sha256": file_sha256(video_paths["wrist"]),
    }


def _write_episode_map(path: Path, records: list[dict[str, Any]]) -> None:
    payload = "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        for record in records
    )
    path.write_text(payload, encoding="utf-8")


@dataclass(frozen=True)
class _PreparedSource:
    name: str
    task: str
    task_index: int
    source_dir: Path
    dataset_meta: dict[str, Any]
    records: list[dict[str, Any]]
    stable_success_steps: int


def _prepare_source(
    *,
    name: str,
    task: str,
    task_index: int,
    dataset_dir: str,
    expected_asset_id: str,
    require_complete: bool,
    max_episodes: int | None,
    contract: Pi05LeRobotContract = PI05_LEROBOT_CONTRACT_V1,
) -> _PreparedSource:
    source_dir = repo_path(dataset_dir)
    dataset_meta = _load_json(source_dir / "dataset_meta.json")
    _validate_dataset_identity(
        dataset_meta,
        expected_asset_id=expected_asset_id,
        contract=contract,
    )
    records = _episode_records(
        source_dir,
        dataset_meta,
        require_complete=require_complete,
        max_episodes=max_episodes,
        contract=contract,
    )
    return _PreparedSource(
        name=name,
        task=task,
        task_index=task_index,
        source_dir=source_dir,
        dataset_meta=dataset_meta,
        records=records,
        stable_success_steps=int(dataset_meta["stable_success_steps"]),
    )


def _convert_prepared_sources(
    *,
    sources: list[_PreparedSource],
    dataset_config: Any,
    output_config: Any,
    config_payload: dict[str, Any],
    contract_metadata: dict[str, Any],
    contract: Pi05LeRobotContract = PI05_LEROBOT_CONTRACT_V1,
    event_callback: EventCallback | None,
) -> dict[str, Any]:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    output_dir = repo_path(output_config.dataset_dir)
    total_episodes = sum(len(source.records) for source in sources)
    staging = prepare_staging_output(output_dir, output_config.overwrite)
    staging.rmdir()
    dataset = None
    converted: list[dict[str, Any]] = []
    total_frames = 0
    started = time.monotonic()
    emit_event(
        event_callback,
        "conversion_started",
        sources=[str(source.source_dir) for source in sources],
        output=output_dir,
        episodes=total_episodes,
    )
    try:
        dataset = LeRobotDataset.create(
            repo_id=dataset_config.repo_id,
            root=staging,
            robot_type=dataset_config.robot_type,
            fps=dataset_config.fps,
            features={
                "image": {
                    "dtype": "image",
                    "shape": contract.image_shape_hwc,
                    "names": ["height", "width", "channel"],
                },
                "wrist_image": {
                    "dtype": "image",
                    "shape": contract.image_shape_hwc,
                    "names": ["height", "width", "channel"],
                },
                "state": {
                    "dtype": "float32",
                    "shape": (contract.state_dim,),
                    "names": ["state"],
                },
                "actions": {
                    "dtype": "float32",
                    "shape": (contract.action_dim,),
                    "names": ["actions"],
                },
            },
            image_writer_processes=output_config.image_writer_processes,
            image_writer_threads=output_config.image_writer_threads,
        )
        for source in sources:
            for record in source.records:
                source_episode = source.source_dir / record["source_episode"]
                length = int(record["converted_length"])
                state, action = _load_episode_arrays(
                    source_episode,
                    length=length,
                    stable_success_steps=source.stable_success_steps,
                    contract=contract,
                )
                image_hashes = _write_episode(
                    dataset,
                    source_episode,
                    state,
                    action,
                    task=source.task,
                    contract=contract,
                )
                global_episode_id = len(converted)
                converted_record = {
                    **record,
                    "episode_id": global_episode_id,
                    "source_name": source.name,
                    "source_dataset": str(source.source_dir),
                    "source_episode_id": int(record["episode_id"]),
                    "task": source.task,
                    "task_index": source.task_index,
                    "state_sha256": array_sha256(state),
                    "actions_sha256": array_sha256(action),
                    **image_hashes,
                }
                converted.append(converted_record)
                total_frames += length
                emit_event(
                    event_callback,
                    "conversion_episode_completed",
                    episode_id=global_episode_id,
                    source_name=source.name,
                    steps=length,
                    completed=len(converted),
                    episodes=total_episodes,
                )

        dataset.stop_image_writer()
        dataset = None
        _write_episode_map(staging / "insertjoco_episode_map.jsonl", converted)
        source_metadata = [
            {
                "name": source.name,
                "task": source.task,
                "task_index": source.task_index,
                "asset_id": source.dataset_meta["environment_identity"]["asset_id"],
                "source_dataset": str(source.source_dir),
                "source_dataset_meta_sha256": canonical_hash(source.dataset_meta),
                "source_manifest_sha256": file_sha256(
                    source.source_dir / "manifest.jsonl"
                ),
                "expert_checkpoint_sha256": source.dataset_meta[
                    "expert_checkpoint_sha256"
                ],
                "expert_params_sha256": source.dataset_meta["expert_params_sha256"],
                "vecnormalize_sha256": source.dataset_meta["vecnormalize_sha256"],
                "source_git_revision": source.dataset_meta.get("git_revision"),
                "source_git_dirty": source.dataset_meta.get("git_dirty"),
                "environment_identity": source.dataset_meta.get(
                    "environment_identity"
                ),
                "environment_config": source.dataset_meta.get(
                    "environment_config"
                ),
                "episode_count": len(source.records),
                "total_frames": sum(
                    int(record["converted_length"]) for record in source.records
                ),
            }
            for source in sources
        ]
        conversion_meta = {
            "schema_name": contract_metadata["schema_name"],
            "schema_version": contract_metadata["schema_version"],
            "contract": contract_metadata,
            "repo_id": dataset_config.repo_id,
            "task_count": len(sources),
            "sources": source_metadata,
            "episode_count": len(converted),
            "total_frames": total_frames,
            "conversion_wall_time_s": time.monotonic() - started,
        }
        if len(source_metadata) == 1:
            conversion_meta.update(source_metadata[0])
        atomic_write_json(
            staging / "insertjoco_conversion_meta.json",
            conversion_meta,
        )
        atomic_write_yaml(
            staging / "conversion_config.yaml",
            config_payload,
        )
        publish_staging_output(staging, output_dir, output_config.overwrite)
        summary = {**conversion_meta, "output": str(output_dir)}
        emit_event(event_callback, "conversion_completed", **summary)
        return summary
    except Exception:
        if dataset is not None:
            dataset.stop_image_writer()
        shutil.rmtree(staging, ignore_errors=True)
        raise


def convert_dataset(
    config: ConvertConfig,
    *,
    event_callback: EventCallback | None = None,
) -> dict[str, Any]:
    contract = pi05_contract_for_repo_id(config.dataset.repo_id)
    source = _prepare_source(
        name="circle",
        task=config.dataset.task,
        task_index=0,
        dataset_dir=config.source.dataset_dir,
        expected_asset_id=contract.asset_id,
        require_complete=config.source.require_complete,
        max_episodes=config.source.max_episodes,
        contract=contract,
    )
    return _convert_prepared_sources(
        sources=[source],
        dataset_config=config.dataset,
        output_config=config.output,
        config_payload=config.model_dump(mode="json"),
        contract_metadata=contract.to_metadata(),
        contract=contract,
        event_callback=event_callback,
    )


def convert_suite_dataset(
    config: SuiteConvertConfig,
    *,
    event_callback: EventCallback | None = None,
) -> dict[str, Any]:
    contract = pi05_contract_for_task_mode(config.task_mode)
    sources = [
        _prepare_source(
            name=source.name,
            task=source.task,
            task_index=task_index,
            dataset_dir=source.dataset_dir,
            expected_asset_id=source.asset_id,
            require_complete=source.require_complete,
            max_episodes=source.max_episodes,
            contract=contract,
        )
        for task_index, source in enumerate(config.sources)
    ]
    return _convert_prepared_sources(
        sources=sources,
        dataset_config=config.dataset,
        output_config=config.output,
        config_payload=config.model_dump(mode="json"),
        contract_metadata=regular_insert_2mm_suite_metadata(config.task_mode),
        contract=contract,
        event_callback=event_callback,
    )


__all__ = ["convert_dataset", "convert_suite_dataset"]
