#!/usr/bin/env python3
"""Convert InsertJoco RL expert demonstrations to an ACT HDF5 dataset."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import zarr
from tqdm import tqdm


ACT_ROOT = Path(__file__).resolve().parents[1]
if str(ACT_ROOT) not in sys.path:
    sys.path.insert(0, str(ACT_ROOT))

from conversion.single_arm_insert_act import (  # noqa: E402
    array_hash,
    assign_split,
    cleanup_output,
    decode_video,
    discover_episodes,
    load_yaml,
    prepare_output,
    publish_output,
    resolve_repo_path,
    write_conversion_preamble,
    write_json,
)


SELECTION_RATIO = 1.0
EXPECTED_FIELD_CONTRACT = {
    "qpos": {
        "source": "data/joint_pos",
        "target": "observations/qpos",
        "shape": [7],
        "dtype": "float32",
    },
    "wrist_wrench_processed": {
        "source": "data/wrist_wrench_processed",
        "target": "observations/wrist_wrench_processed",
        "shape": [6],
        "dtype": "float32",
    },
    "action": {
        "source": "data/action_applied_ema_6d",
        "target": "action",
        "shape": [6],
        "dtype": "float32",
    },
}


def _resolve_config(config: dict[str, Any]) -> dict[str, Any]:
    """Add the fixed ACT conversion contract to the user-facing config."""
    return {
        "source": {
            "dataset_dir": config["source"]["dataset_dir"],
            "require_schema_version": 1,
            "cameras": ["front", "wrist"],
            "capture_phase": "pre_action",
            "crop_to_stable_success": True,
            "stable_success_steps": 30,
        },
        "fields": {
            "observations": {
                "qpos": {
                    "source": "data/joint_pos",
                    "target": "observations/qpos",
                    "shape": [7],
                    "dtype": "float32",
                },
                "wrist_wrench_processed": {
                    "source": "data/wrist_wrench_processed",
                    "target": "observations/wrist_wrench_processed",
                    "shape": [6],
                    "dtype": "float32",
                },
                "images": {
                    camera: {
                        "source": f"videos/{camera}.mp4",
                        "target": f"observations/images/{camera}",
                        "shape": [640, 640, 3],
                        "dtype": "uint8",
                    }
                    for camera in ("front", "wrist")
                },
            },
            "action": {
                "source": "data/action_applied_ema_6d",
                "target": "action",
                "shape": [6],
                "dtype": "float32",
            },
        },
        "split": {
            "seed": 42,
            "train_ratio": config["split"]["train_ratio"],
            "by_episode": True,
        },
        "images": {
            "output_height": 640,
            "output_width": 640,
            "resize": False,
            "interpolation": "area",
            "layout": "hwc",
            "color_order": "rgb",
        },
        "output": {
            "root_dir": config["output"]["root_dir"],
        },
        "act": {
            "directory_name": "act",
            "compression": "gzip",
            "compression_level": 4,
        },
    }


def _validate_field(
    name: str,
    field: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    for key, expected_value in expected.items():
        if field.get(key) != expected_value:
            raise ValueError(
                f"fields.{name}.{key} must be {expected_value!r}, got {field.get(key)!r}"
            )


def _validate_act_config(config: dict[str, Any]) -> None:
    fields = config["fields"]
    observations = fields["observations"]
    _validate_field("observations.qpos", observations["qpos"], EXPECTED_FIELD_CONTRACT["qpos"])
    _validate_field(
        "observations.wrist_wrench_processed",
        observations["wrist_wrench_processed"],
        EXPECTED_FIELD_CONTRACT["wrist_wrench_processed"],
    )
    _validate_field("action", fields["action"], EXPECTED_FIELD_CONTRACT["action"])

    images_config = config["images"]
    if bool(images_config["resize"]):
        raise ValueError("ACT images must preserve the native 640x640 resolution")
    if images_config["layout"] != "hwc":
        raise ValueError("ACT HDF5 images must use HWC layout")
    expected_shape = [
        int(images_config["output_height"]),
        int(images_config["output_width"]),
        3,
    ]
    if expected_shape != [640, 640, 3]:
        raise ValueError(f"Native ACT image shape must be [640, 640, 3], got {expected_shape}")

    image_fields = observations["images"]
    for camera in config["source"]["cameras"]:
        expected = {
            "source": f"videos/{camera}.mp4",
            "target": f"observations/images/{camera}",
            "shape": expected_shape,
            "dtype": "uint8",
        }
        _validate_field(f"observations.images.{camera}", image_fields[camera], expected)


def _read_numeric_field(
    replay: zarr.Group,
    field: dict[str, Any],
    length: int,
    episode_dir: Path,
) -> np.ndarray:
    dtype = np.dtype(field["dtype"])
    array = np.asarray(replay[field["source"]][:length], dtype=dtype)
    expected_shape = (length, *(int(value) for value in field["shape"]))
    if array.shape != expected_shape:
        raise ValueError(
            f"{field['source']} in {episode_dir} must have shape {expected_shape}, got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"{field['source']} contains NaN or Inf in {episode_dir}")
    return array


def _read_episode(
    dataset_dir: Path,
    record: dict[str, Any],
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    episode_dir = dataset_dir / record["source_episode"]
    length = int(record["converted_length"])
    replay = zarr.open_group(str(episode_dir / "replay.zarr"), mode="r")
    fields = config["fields"]
    observations = fields["observations"]

    qpos = _read_numeric_field(replay, observations["qpos"], length, episode_dir)
    wrist_wrench = _read_numeric_field(
        replay,
        observations["wrist_wrench_processed"],
        length,
        episode_dir,
    )
    action = _read_numeric_field(replay, fields["action"], length, episode_dir)

    frame_index = np.asarray(replay["data/frame_index"][:length]).reshape(-1)
    if not np.array_equal(frame_index, np.arange(length, dtype=frame_index.dtype)):
        raise ValueError(f"Source frame_index is not contiguous in {episode_dir}")
    success = np.asarray(replay["data/success"][:length]).reshape(-1)
    stable_steps = int(config["source"]["stable_success_steps"])
    if length < stable_steps or not bool(success[-stable_steps:].all()):
        raise ValueError(f"Cropped episode does not end with stable success: {episode_dir}")

    height = int(config["images"]["output_height"])
    width = int(config["images"]["output_width"])
    image_fields = observations["images"]
    images = {
        camera: decode_video(
            episode_dir / image_fields[camera]["source"],
            length,
            height,
            width,
            resize=False,
        )
        for camera in config["source"]["cameras"]
    }
    return qpos, wrist_wrench, action, images


def _write_episode(
    path: Path,
    record: dict[str, Any],
    qpos: np.ndarray,
    wrist_wrench: np.ndarray,
    action: np.ndarray,
    images: dict[str, np.ndarray],
    config: dict[str, Any],
) -> None:
    compression = config["act"]["compression"]
    compression_opts = int(config["act"]["compression_level"])
    fields = config["fields"]
    observations_config = fields["observations"]
    numeric_chunks = (min(64, len(qpos)),)

    with h5py.File(path, "w") as root:
        observations = root.create_group("observations")
        image_group = observations.create_group("images")
        observations.create_dataset(
            "qpos",
            data=qpos,
            dtype=np.float32,
            chunks=(*numeric_chunks, qpos.shape[1]),
            compression=compression,
            compression_opts=compression_opts,
        )
        observations.create_dataset(
            "wrist_wrench_processed",
            data=wrist_wrench,
            dtype=np.float32,
            chunks=(*numeric_chunks, wrist_wrench.shape[1]),
            compression=compression,
            compression_opts=compression_opts,
        )
        root.create_dataset(
            "action",
            data=action,
            dtype=np.float32,
            chunks=(*numeric_chunks, action.shape[1]),
            compression=compression,
            compression_opts=compression_opts,
        )
        for camera in config["source"]["cameras"]:
            frames = images[camera]
            image_group.create_dataset(
                camera,
                data=frames,
                dtype=np.uint8,
                chunks=(1, *frames.shape[1:]),
                compression=compression,
                compression_opts=compression_opts,
            )

        root.attrs.update(
            {
                "source_episode": record["source_episode"],
                "source_episode_id": record["episode_id"],
                "attempt_index": record["attempt_index"],
                "environment_seed": record["environment_seed"],
                "stable_success_step": record["stable_success_step"],
                "split": record["split"],
                "qpos_source": observations_config["qpos"]["source"],
                "wrist_wrench_source": observations_config["wrist_wrench_processed"]["source"],
                "action_source": fields["action"]["source"],
                "camera_order": json.dumps(config["source"]["cameras"]),
                "capture_phase": config["source"]["capture_phase"],
            }
        )


def _converted_record(
    record: dict[str, Any],
    qpos: np.ndarray,
    wrist_wrench: np.ndarray,
    action: np.ndarray,
    images: dict[str, np.ndarray],
) -> dict[str, Any]:
    result = dict(record)
    result.update(
        {
            "qpos_sha256": array_hash(qpos),
            "wrist_wrench_processed_sha256": array_hash(wrist_wrench),
            "action_sha256": array_hash(action),
            "front_first_sha256": array_hash(images["front"][0]),
            "front_last_sha256": array_hash(images["front"][-1]),
            "wrist_first_sha256": array_hash(images["wrist"][0]),
            "wrist_last_sha256": array_hash(images["wrist"][-1]),
        }
    )
    return result


def convert(
    config_path: Path,
    *,
    overwrite: bool = False,
    train_ratio: float | None = None,
) -> dict[str, Any]:
    config = _resolve_config(load_yaml(config_path))
    if train_ratio is not None:
        config["split"]["train_ratio"] = train_ratio
    _validate_act_config(config)

    dataset_dir, records = discover_episodes(config)
    source_episode_count = len(records)
    selected = sorted(records, key=lambda record: int(record["episode_id"]))
    split_payload = assign_split(selected, config)
    output_root = resolve_repo_path(config["output"]["root_dir"])
    temp_root = prepare_output(output_root, overwrite)

    try:
        write_conversion_preamble(temp_root, config, split_payload)
        act_dir = temp_root / config["act"]["directory_name"]
        act_dir.mkdir(parents=True)
        converted_records: list[dict[str, Any]] = []
        total_steps = 0
        episode_count = len(selected)
        started_at = time.perf_counter()
        print("🚀 ACT Dataset Conversion Started\n", flush=True)
        with tqdm(
            total=episode_count,
            desc="Converting",
            unit="episode",
            colour="green",
            disable=None,
            file=sys.stdout,
            postfix={"episode": "-", "steps": 0},
            bar_format=(
                "{desc} {percentage:3.0f}%|{bar:12}| {n_fmt}/{total_fmt} "
                "[{elapsed}<{remaining}{postfix}]"
            ),
        ) as progress:
            for record in selected:
                episode_id = int(record["episode_id"])
                qpos, wrist_wrench, action, images = _read_episode(
                    dataset_dir,
                    record,
                    config,
                )
                episode_path = act_dir / f"episode_{episode_id:06d}.hdf5"
                _write_episode(
                    episode_path,
                    record,
                    qpos,
                    wrist_wrench,
                    action,
                    images,
                    config,
                )
                converted_records.append(
                    _converted_record(record, qpos, wrist_wrench, action, images)
                )
                total_steps += len(qpos)
                progress.set_postfix(
                    episode=f"{episode_id:06d}",
                    steps=len(qpos),
                    refresh=False,
                )
                progress.update(1)

        height = int(config["images"]["output_height"])
        width = int(config["images"]["output_width"])
        summary = {
            "schema_version": 1,
            "backend": "act_hdf5",
            "source_dataset": str(dataset_dir),
            "source_success_episode_count": source_episode_count,
            "selection_ratio": SELECTION_RATIO,
            "partition_mode": split_payload["partition_mode"],
            "converted_episode_count": episode_count,
            "converted_total_steps": total_steps,
            "qpos_shape": [total_steps, 7],
            "wrist_wrench_processed_shape": [total_steps, 6],
            "action_shape": [total_steps, 6],
            "image_shape": [height, width, 3],
            "camera_order": list(config["source"]["cameras"]),
            "split_hash": split_payload["split_hash"],
            "episodes": converted_records,
        }
        write_json(temp_root / "conversion_summary.json", summary)
        publish_output(temp_root, output_root)
        elapsed_seconds = round(time.perf_counter() - started_at)
        elapsed_minutes, elapsed_seconds = divmod(elapsed_seconds, 60)
        elapsed_hours, elapsed_minutes = divmod(elapsed_minutes, 60)
        if elapsed_hours:
            elapsed = f"{elapsed_hours}h {elapsed_minutes}m {elapsed_seconds}s"
        elif elapsed_minutes:
            elapsed = f"{elapsed_minutes}m {elapsed_seconds}s"
        else:
            elapsed = f"{elapsed_seconds}s"
        try:
            output_display = output_root.relative_to(ACT_ROOT.parent)
        except ValueError:
            output_display = output_root
        print(
            "\n⭐ ACT Dataset Conversion Completed\n\n"
            f"Converted episodes  : {episode_count}\n"
            f"Train episodes      : {split_payload['train_episode_count']}\n"
            f"Validation episodes : {split_payload['validation_episode_count']}\n"
            f"Converted steps     : {total_steps}\n"
            f"Elapsed time        : {elapsed}\n"
            f"Dataset             : {output_display}",
            flush=True,
        )
        return summary
    except Exception:
        cleanup_output(temp_root)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ACT_ROOT / "configs/convert_single_arm_insert_act.yaml",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        help="Override split.train_ratio from YAML.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    convert(
        args.config.resolve(),
        overwrite=args.overwrite,
        train_ratio=args.train_ratio,
    )


if __name__ == "__main__":
    main()
