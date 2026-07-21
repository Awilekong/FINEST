"""Shared source semantics for single-arm-insert ACT conversion."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
import zarr


REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"Configuration must be a mapping: {path}")
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def canonical_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def array_hash(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def validate_common_config(config: dict[str, Any]) -> None:
    source = config["source"]
    if "fields" not in config:
        raise ValueError("ACT conversion fields are required")
    if list(source["cameras"]) != ["front", "wrist"]:
        raise ValueError("Camera order must be [front, wrist]")
    if source["capture_phase"] != "pre_action":
        raise ValueError("Capture phase must be pre_action")
    if not bool(source["crop_to_stable_success"]):
        raise ValueError("Converted demonstrations must crop to stable success")
    if int(source["stable_success_steps"]) <= 0:
        raise ValueError("source.stable_success_steps must be positive")

    split = config["split"]
    if not bool(split["by_episode"]):
        raise ValueError("Only episode-level splitting is supported")
    ratio = float(split["train_ratio"])
    if not 0.0 < ratio <= 1.0:
        raise ValueError(f"train_ratio must be in (0, 1], got {ratio}")

    images = config["images"]
    if int(images["output_height"]) <= 0 or int(images["output_width"]) <= 0:
        raise ValueError("Image output dimensions must be positive")
    if bool(images.get("resize", True)) and images["interpolation"] != "area":
        raise ValueError("Only area image interpolation is supported")
    if images["color_order"] != "rgb":
        raise ValueError("Only RGB converted images are supported")


def discover_episodes(config: dict[str, Any]) -> tuple[Path, list[dict[str, Any]]]:
    validate_common_config(config)
    source = config["source"]
    dataset_dir = resolve_repo_path(source["dataset_dir"])
    dataset_meta = load_yaml(dataset_dir / "dataset_meta.yaml")
    required_schema = int(source["require_schema_version"])
    if int(dataset_meta["schema_version"]) != required_schema:
        raise ValueError(
            f"Dataset schema {dataset_meta['schema_version']} does not match required {required_schema}"
        )

    records: list[dict[str, Any]] = []
    for episode_dir in sorted((dataset_dir / "success").glob("episode_*")):
        meta_path = episode_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta["schema_version"]) != required_schema:
            raise ValueError(f"Schema mismatch in {meta_path}")
        if not bool(meta["stable_success"]):
            raise ValueError(f"Success directory contains non-stable episode: {episode_dir}")
        if meta["capture_phase"] != source["capture_phase"]:
            raise ValueError(f"Capture phase mismatch in {meta_path}")
        if list(meta["cameras"]) != list(source["cameras"]):
            raise ValueError(f"Camera order mismatch in {meta_path}")
        if int(meta["stable_success_steps"]) != int(source["stable_success_steps"]):
            raise ValueError(f"Stable-success contract mismatch in {meta_path}")

        episode_id = int(episode_dir.name.removeprefix("episode_"))
        stable_step = int(meta["stable_success_step"])
        records.append(
            {
                "episode_id": episode_id,
                "source_episode": str(episode_dir.relative_to(dataset_dir)),
                "attempt_index": int(meta["attempt_index"]),
                "environment_seed": int(meta["seed"]),
                "stable_success_step": stable_step,
                "converted_length": stable_step + 1,
            }
        )

    if not records:
        raise ValueError(f"No success episodes found under {dataset_dir}")
    return dataset_dir, records


def assign_split(
    records: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    split = config["split"]
    ratio = float(split["train_ratio"])
    episode_count = len(records)
    if ratio == 1.0:
        train_positions = set(range(episode_count))
        train_count = episode_count
    else:
        train_count = int(episode_count * ratio)
        if not 0 < train_count < episode_count:
            raise ValueError(
                f"train_ratio={ratio} produces an empty train or validation partition "
                f"for {episode_count} episodes"
            )
        rng = np.random.default_rng(int(split["seed"]))
        permutation = rng.permutation(episode_count)
        train_positions = {int(index) for index in permutation[:train_count]}

    for position, record in enumerate(records):
        record["split"] = "train" if position in train_positions else "validation"

    payload = {
        "schema_version": 1,
        "seed": int(split["seed"]),
        "train_ratio": ratio,
        "by_episode": True,
        "partition_mode": "all_train" if train_count == episode_count else "train_validation",
        "train_episode_count": train_count,
        "validation_episode_count": episode_count - train_count,
        "episodes": records,
    }
    payload["split_hash"] = canonical_hash(payload)
    return payload


def decode_video(
    path: Path,
    length: int,
    height: int,
    width: int,
    *,
    resize: bool = True,
) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count < length:
            raise ValueError(f"{path} has {frame_count} frames, expected at least {length}")
        frames = np.empty((length, height, width, 3), dtype=np.uint8)
        for index in range(length):
            ok, frame_bgr = capture.read()
            if not ok:
                raise ValueError(f"Failed to decode frame {index} from {path}")
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            if resize:
                frames[index] = cv2.resize(
                    frame_rgb,
                    (width, height),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                expected_shape = (height, width, 3)
                if frame_rgb.shape != expected_shape:
                    raise ValueError(
                        f"Native frame shape in {path} must be {expected_shape}, "
                        f"got {frame_rgb.shape}"
                    )
                frames[index] = frame_rgb
        return frames
    finally:
        capture.release()


def read_source_episode(
    dataset_dir: Path,
    record: dict[str, Any],
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    source = config["source"]
    episode_dir = dataset_dir / record["source_episode"]
    length = int(record["converted_length"])
    replay = zarr.open_group(str(episode_dir / "replay.zarr"), mode="r")
    state = np.asarray(replay[f"data/{source['state_key']}"][:length], dtype=np.float32)
    action = np.asarray(replay[f"data/{source['action_key']}"][:length], dtype=np.float32)
    if state.shape != (length, 25):
        raise ValueError(f"State shape must be {(length, 25)}, got {state.shape}")
    if action.shape != (length, 4):
        raise ValueError(f"Action shape must be {(length, 4)}, got {action.shape}")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError(f"State/action contains NaN or Inf in {episode_dir}")

    frame_index = np.asarray(replay["data/frame_index"][:length]).reshape(-1)
    if not np.array_equal(frame_index, np.arange(length, dtype=frame_index.dtype)):
        raise ValueError(f"Source frame_index is not contiguous in {episode_dir}")
    success = np.asarray(replay["data/success"][:length]).reshape(-1)
    stable_steps = int(source["stable_success_steps"])
    if length < stable_steps or not bool(success[-stable_steps:].all()):
        raise ValueError(f"Cropped episode does not end with stable success: {episode_dir}")

    height = int(config["images"]["output_height"])
    width = int(config["images"]["output_width"])
    images = {
        camera: decode_video(
            episode_dir / "videos" / f"{camera}.mp4",
            length,
            height,
            width,
        )
        for camera in source["cameras"]
    }
    return state, action, images


def converted_record(
    record: dict[str, Any],
    state: np.ndarray,
    action: np.ndarray,
    images: dict[str, np.ndarray],
    **extra: Any,
) -> dict[str, Any]:
    result = dict(record)
    result.update(
        {
            "state_sha256": array_hash(state),
            "action_sha256": array_hash(action),
            "front_first_sha256": array_hash(images["front"][0]),
            "front_last_sha256": array_hash(images["front"][-1]),
            "wrist_first_sha256": array_hash(images["wrist"][0]),
            "wrist_last_sha256": array_hash(images["wrist"][-1]),
            **extra,
        }
    )
    return result


def prepare_output(output_root: Path, overwrite: bool) -> Path:
    if output_root.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {output_root}; pass --overwrite to rebuild")
    temp_root = output_root.with_name(f"{output_root.name}.tmp-{os.getpid()}")
    if temp_root.exists():
        shutil.rmtree(temp_root)
    temp_root.mkdir(parents=True)
    return temp_root


def write_conversion_preamble(
    temp_root: Path,
    config: dict[str, Any],
    split_payload: dict[str, Any],
) -> None:
    write_json(temp_root / "split.json", split_payload)
    with (temp_root / "conversion_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def publish_output(temp_root: Path, output_root: Path) -> None:
    output_root.parent.mkdir(parents=True, exist_ok=True)
    if output_root.exists():
        shutil.rmtree(output_root)
    os.replace(temp_root, output_root)


def cleanup_output(temp_root: Path) -> None:
    shutil.rmtree(temp_root, ignore_errors=True)
