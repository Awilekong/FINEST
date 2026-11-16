"""Validate an RDP replay buffer and generate audit artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.common import atomic_write_json, repo_path
from policy.RDP.contract import (
    CAMERA_DATA_KEYS,
    ImageTransform,
    RdpContract,
    validate_contract_metadata,
)
from policy.RDP.conversion import (
    _decode_selected_video,
    _letterbox_rgb,
    quaternion_wxyz_to_pose_9d,
    validate_converted_dataset,
)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON mapping: {path}")
    return value


def _rotation_6d_to_matrix(rotation_6d: np.ndarray) -> np.ndarray:
    rotation_6d = np.asarray(rotation_6d, dtype=np.float64)
    x_axis = rotation_6d[:, :3]
    y_raw = rotation_6d[:, 3:6]
    x_axis /= np.maximum(
        np.linalg.norm(x_axis, axis=1, keepdims=True), 1.0e-12
    )
    z_axis = np.cross(x_axis, y_raw)
    z_axis /= np.maximum(
        np.linalg.norm(z_axis, axis=1, keepdims=True), 1.0e-12
    )
    y_axis = np.cross(z_axis, x_axis)
    return np.stack([x_axis, y_axis, z_axis], axis=2)


def _pose_9d_to_matrix(pose_9d: np.ndarray) -> np.ndarray:
    pose_9d = np.asarray(pose_9d, dtype=np.float64)
    matrix = np.repeat(np.eye(4)[None], len(pose_9d), axis=0)
    matrix[:, :3, :3] = _rotation_6d_to_matrix(pose_9d[:, 3:9])
    matrix[:, :3, 3] = pose_9d[:, :3]
    return matrix


def _matrix_to_pose_9d(matrix: np.ndarray) -> np.ndarray:
    pose = np.zeros((len(matrix), 9), dtype=np.float64)
    pose[:, :3] = matrix[:, :3, 3]
    pose[:, 3:9] = (
        matrix[:, :3, :2].swapaxes(1, 2).reshape(len(matrix), 6)
    )
    return pose


def _relative_round_trip(
    action: np.ndarray,
    base_pose: np.ndarray,
) -> float:
    action = np.asarray(action, dtype=np.float64)
    base_matrix = _pose_9d_to_matrix(base_pose[None])[0]
    action_matrix = _pose_9d_to_matrix(action[:, :9])
    relative_matrix = np.linalg.inv(base_matrix)[None] @ action_matrix
    recovered_matrix = base_matrix[None] @ relative_matrix
    recovered = action.copy()
    recovered[:, :9] = _matrix_to_pose_9d(recovered_matrix)
    return float(np.max(np.abs(recovered - action)))


def _resolve_source_episode(
    record: dict[str, Any],
    source_dir: Path | None,
) -> Path | None:
    recorded = Path(record["source_episode"])
    if recorded.is_dir():
        return recorded
    if source_dir is None:
        return None
    source_dir = repo_path(source_dir)
    candidates = (
        source_dir / recorded.name,
        source_dir / "success" / recorded.name,
    )
    return next((path for path in candidates if path.is_dir()), None)


def _image_transform_from_metadata(
    metadata: dict[str, Any],
    image_shape: tuple[int, ...],
) -> ImageTransform:
    value = metadata["image_transform"]
    mode = str(value["mode"])
    return ImageTransform(
        mode=mode,
        height=(
            int(value["height"])
            if value.get("height") is not None
            else int(image_shape[0])
        ),
        width=(
            int(value["width"])
            if value.get("width") is not None
            else int(image_shape[1])
        ),
        pad_value=int(value.get("pad_value") or 0),
    )


def _check_action_rotation(action: np.ndarray) -> None:
    first_axis = action[:, 3:6]
    second_axis = action[:, 6:9]
    if (
        not np.allclose(np.linalg.norm(first_axis, axis=1), 1.0, atol=1.0e-5)
        or not np.allclose(
            np.linalg.norm(second_axis, axis=1), 1.0, atol=1.0e-5
        )
        or not np.allclose(
            np.sum(first_axis * second_axis, axis=1), 0.0, atol=1.0e-5
        )
    ):
        raise ValueError("Action rotation6d is not orthonormal")


def _check_source_episode(
    *,
    source_episode: Path,
    data: Any,
    output_slice: slice,
    source_indices: np.ndarray,
    target_indices: np.ndarray,
    image_transform: ImageTransform,
    check_source_images: bool,
    contract: RdpContract,
) -> dict[str, Any]:
    import zarr

    replay = zarr.open_group(str(source_episode / "replay.zarr"), mode="r")
    raw = replay["data"]
    raw_pose = quaternion_wxyz_to_pose_9d(
        raw["eef_pos"][:],
        raw["eef_quat_wxyz"][:],
    )
    output_pose = np.asarray(data["left_robot_tcp_pose"][output_slice])
    output_action = np.asarray(data["action"][output_slice])
    output_wrench = np.asarray(data["left_robot_tcp_wrench"][output_slice])

    pose_error = float(
        np.max(np.abs(output_pose - raw_pose[source_indices]))
    )
    action_error = float(
        np.max(np.abs(output_action[:, :9] - raw_pose[target_indices]))
    )
    wrench_error = float(
        np.max(
            np.abs(
                output_wrench
                - np.asarray(
                    raw["wrist_wrench_processed"][source_indices],
                    dtype=np.float32,
                )
            )
        )
    )
    if pose_error > 1.0e-6:
        raise ValueError(f"Converted TCP differs from source: {source_episode}")
    if action_error > 1.0e-6:
        raise ValueError(
            f"Converted action is not the source next state: {source_episode}"
        )
    if wrench_error > 1.0e-6:
        raise ValueError(
            f"Converted wrench differs from processed source: {source_episode}"
        )
    gripper_observation_error = 0.0
    gripper_action_error = 0.0
    if contract.task_mode == "grasp_then_insert":
        expected_observation_gripper = np.asarray(
            raw["gripper_width"][source_indices],
            dtype=np.float32,
        )
        expected_action_gripper = np.asarray(
            raw["demonstration_action"][source_indices, 6],
            dtype=np.float32,
        )
        gripper_observation_error = float(
            np.max(
                np.abs(
                    np.asarray(
                        data["left_robot_gripper_width"][output_slice],
                        dtype=np.float32,
                    )
                    - expected_observation_gripper
                )
            )
        )
        gripper_action_error = float(
            np.max(np.abs(output_action[:, 9] - expected_action_gripper))
        )
        if gripper_observation_error > 1.0e-6:
            raise ValueError(
                f"Converted gripper observation differs from source: {source_episode}"
            )
        if gripper_action_error > 1.0e-6:
            raise ValueError(
                f"Converted gripper action differs from source: {source_episode}"
            )

    image_error: dict[str, int] = {}
    if check_source_images:
        sample_positions = np.unique(
            np.asarray(
                [0, len(source_indices) // 2, len(source_indices) - 1],
                dtype=np.int64,
            )
        )
        raw_sample_indices = source_indices[sample_positions]
        expected_frames = int(raw["eef_pos"].shape[0])
        for source_camera, output_key in CAMERA_DATA_KEYS.items():
            decoded, _ = _decode_selected_video(
                source_episode / "videos" / f"{source_camera}.mp4",
                expected_frames=expected_frames,
                selected_indices=raw_sample_indices,
                transform=image_transform,
            )
            converted = np.asarray(data[output_key][output_slice])[sample_positions]
            difference = np.abs(
                decoded.astype(np.int16) - converted.astype(np.int16)
            )
            image_error[output_key] = int(difference.max(initial=0))
            if image_error[output_key] != 0:
                raise ValueError(
                    f"Converted image differs from source transform: "
                    f"{source_episode}/{source_camera}"
                )
    return {
        "source_episode": str(source_episode),
        "pose_max_error": pose_error,
        "action_next_state_max_error": action_error,
        "wrench_max_error": wrench_error,
        "gripper_observation_max_error": gripper_observation_error,
        "gripper_action_max_error": gripper_action_error,
        "sampled_image_max_error": image_error,
    }


def _create_contact_sheet(
    *,
    data: Any,
    episode_ends: np.ndarray,
    output_path: Path,
    max_episodes: int,
) -> None:
    import cv2

    rows = []
    start = 0
    for episode_index, end_value in enumerate(episode_ends[:max_episodes]):
        end = int(end_value)
        positions = np.unique(
            np.asarray([start, (start + end - 1) // 2, end - 1])
        )
        for key in ("external_img", "left_wrist_img"):
            previews = []
            for position in positions:
                rgb = np.asarray(data[key][int(position)])
                preview = _letterbox_rgb(
                    rgb,
                    ImageTransform(
                        mode="letterbox",
                        height=240,
                        width=240,
                        pad_value=0,
                    ),
                )
                bgr = cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)
                cv2.putText(
                    bgr,
                    f"ep={episode_index} {key} t={int(position)-start}",
                    (5, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
                previews.append(bgr)
            rows.append(cv2.hconcat(previews))
        start = end
    if not rows:
        raise ValueError("Cannot create a contact sheet for an empty dataset")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), cv2.vconcat(rows)):
        raise RuntimeError(f"Could not write contact sheet: {output_path}")


def validate_dataset(
    dataset_dir: Path,
    *,
    source_dir: Path | None = None,
    report_dir: Path | None = None,
    check_source_images: bool = True,
    max_contact_episodes: int = 8,
) -> dict[str, Any]:
    """Run structural, temporal, source, and relative-action validation."""

    import zarr

    dataset_dir = repo_path(dataset_dir)
    structural = validate_converted_dataset(dataset_dir)
    metadata = _read_json(dataset_dir / "dataset_meta.json")
    contract_metadata = metadata.get("rdp_contract")
    if not isinstance(contract_metadata, dict):
        raise TypeError("RDP dataset is missing rdp_contract")
    contract = validate_contract_metadata(contract_metadata)
    manifest = _read_json(dataset_dir / "conversion_manifest.json")
    records = manifest.get("episodes")
    if not isinstance(records, list):
        raise TypeError("conversion_manifest.json has no episode list")

    root = zarr.open_group(
        str(dataset_dir / "replay_buffer.zarr"), mode="r"
    )
    data = root["data"]
    episode_ends = np.asarray(root["meta/episode_ends"][:], dtype=np.int64)
    if len(records) != len(episode_ends):
        raise ValueError("Manifest episode count differs from episode_ends")
    if metadata["episode_ends"] != episode_ends.tolist():
        raise ValueError("dataset_meta episode_ends differs from Zarr")

    nominal_gripper_width = float(metadata["nominal_gripper_width"])
    action = np.asarray(data["action"][:], dtype=np.float32)
    _check_action_rotation(action)
    if contract.task_mode == "insert_only":
        if not np.allclose(
            action[:, 9], nominal_gripper_width, rtol=0.0, atol=1.0e-7
        ):
            raise ValueError("Action gripper channel is not the configured constant")
        if not np.allclose(
            data["left_robot_gripper_width"][:],
            nominal_gripper_width,
            rtol=0.0,
            atol=1.0e-7,
        ):
            raise ValueError(
                "Observation gripper channel is not the configured constant"
            )
    else:
        observation_gripper = np.asarray(
            data["left_robot_gripper_width"][:],
            dtype=np.float32,
        )
        if np.any(
            ~np.isfinite(observation_gripper)
            | (observation_gripper < 0.0)
            | (observation_gripper > 0.08)
        ) or np.any(
            ~np.isfinite(action[:, 9])
            | (action[:, 9] < 0.0)
            | (action[:, 9] > 0.08)
        ):
            raise ValueError("RDP gripper channels must be finite and in [0.0, 0.08]")

    image_transform = _image_transform_from_metadata(
        metadata,
        tuple(data["external_img"].shape[1:]),
    )
    identity_control_dt = float(metadata["identity"]["control_dt"])
    source_checks = []
    warnings = []
    round_trip_max_error = 0.0
    episode_checks = []
    start = 0
    for episode_index, (end_value, record) in enumerate(
        zip(episode_ends, records)
    ):
        end = int(end_value)
        output_slice = slice(start, end)
        source_indices = np.asarray(
            data["source_frame_index"][output_slice, 0], dtype=np.int64
        )
        target_indices = np.asarray(
            data["target_source_frame_index"][output_slice, 0], dtype=np.int64
        )
        timestamps = np.asarray(
            data["timestamp"][output_slice]
        ).reshape(-1)
        if source_indices[0] != 0 or np.any(np.diff(source_indices) <= 0):
            raise ValueError(
                f"Episode {episode_index} source indices are not increasing"
            )
        if np.any(target_indices[:-1] <= source_indices[:-1]):
            raise ValueError(
                f"Episode {episode_index} target is not after observation"
            )
        if not np.array_equal(target_indices[:-1], source_indices[1:]):
            raise ValueError(
                f"Episode {episode_index} action does not target next sample"
            )
        terminal_repeated = bool(record.get("terminal_target_repeated", False))
        actual_terminal_repeated = bool(
            target_indices[-1] == source_indices[-1]
        )
        if target_indices[-1] < source_indices[-1]:
            raise ValueError(
                f"Episode {episode_index} terminal target precedes observation"
            )
        if actual_terminal_repeated != terminal_repeated:
            raise ValueError(
                f"Episode {episode_index} terminal target repetition mismatch"
            )
        if int(record["terminal_target_source_frame"]) != int(
            target_indices[-1]
        ):
            raise ValueError(
                f"Episode {episode_index} terminal target manifest mismatch"
            )
        if terminal_repeated and target_indices[-1] != int(
            record["source_steps"]
        ) - 1:
            raise ValueError(
                f"Episode {episode_index} repeated target is not terminal"
            )
        expected_time_delta = np.diff(source_indices) * identity_control_dt
        if not np.allclose(
            np.diff(timestamps),
            expected_time_delta,
            rtol=0.0,
            atol=1.0e-9,
        ):
            raise ValueError(
                f"Episode {episode_index} timestamp/index mismatch"
            )
        if int(record["converted_steps"]) != end - start:
            raise ValueError(
                f"Episode {episode_index} manifest length mismatch"
            )
        if int(record["output_end"]) != end:
            raise ValueError(
                f"Episode {episode_index} manifest output_end mismatch"
            )

        base_offset = min(3, end - start - 1)
        base_pose = np.asarray(
            data["left_robot_tcp_pose"][start + base_offset]
        )
        round_trip_error = _relative_round_trip(
            action[output_slice],
            base_pose,
        )
        round_trip_max_error = max(
            round_trip_max_error, round_trip_error
        )
        if round_trip_error > 1.0e-5:
            raise ValueError(
                f"Episode {episode_index} relative round trip failed"
            )

        source_episode = _resolve_source_episode(record, source_dir)
        if source_episode is None:
            warnings.append(
                f"Episode {episode_index} source data was unavailable; "
                "exact source cross-check was skipped."
            )
        else:
            source_checks.append(
                _check_source_episode(
                    source_episode=source_episode,
                    data=data,
                    output_slice=output_slice,
                    source_indices=source_indices,
                    target_indices=target_indices,
                    image_transform=image_transform,
                    check_source_images=check_source_images,
                    contract=contract,
                )
            )
        episode_checks.append(
            {
                "episode_index": episode_index,
                "length": end - start,
                "source_frame_start": int(source_indices[0]),
                "source_frame_end": int(source_indices[-1]),
                "target_frame_start": int(target_indices[0]),
                "target_frame_end": int(target_indices[-1]),
                "relative_round_trip_max_error": round_trip_error,
                "source_cross_checked": source_episode is not None,
            }
        )
        start = end

    image_stats = {}
    sample_positions = np.unique(
        np.linspace(
            0,
            structural["total_steps"] - 1,
            min(16, structural["total_steps"]),
            dtype=np.int64,
        )
    )
    for key in ("external_img", "left_wrist_img"):
        sample = np.asarray(data[key][sample_positions], dtype=np.float32)
        image_stats[key] = {
            "sample_count": len(sample),
            "min": float(sample.min()),
            "max": float(sample.max()),
            "mean": float(sample.mean()),
            "std": float(sample.std()),
            "zero_fraction": float(np.mean(sample == 0)),
        }
        if image_stats[key]["std"] < 1.0:
            raise ValueError(f"{key} appears blank or nearly constant")

    if report_dir is None:
        report_dir = dataset_dir / "validation"
    else:
        report_dir = repo_path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    contact_sheet = report_dir / "contact_sheet.jpg"
    _create_contact_sheet(
        data=data,
        episode_ends=episode_ends,
        output_path=contact_sheet,
        max_episodes=max_contact_episodes,
    )
    report = {
        "status": "passed",
        "dataset_dir": str(dataset_dir),
        "structural": structural,
        "action_representation": metadata["action_representation"],
        "task_mode": contract.task_mode,
        "rdp_contract": contract.to_metadata(),
        "expected_rdp_relative_action": metadata[
            "expected_rdp_relative_action"
        ],
        "relative_round_trip_max_error": round_trip_max_error,
        "source_episode_count_checked": len(source_checks),
        "source_checks": source_checks,
        "episode_checks": episode_checks,
        "image_stats": image_stats,
        "warnings": warnings,
        "artifacts": {
            "contact_sheet": str(contact_sheet),
            "report": str(report_dir / "validation_report.json"),
        },
    }
    atomic_write_json(report_dir / "validation_report.json", report)
    return report


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--skip-source-images", action="store_true")
    parser.add_argument("--max-contact-episodes", type=int, default=8)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = validate_dataset(
        args.dataset_dir,
        source_dir=args.source_dir,
        report_dir=args.report_dir,
        check_source_images=not args.skip_source_images,
        max_contact_episodes=args.max_contact_episodes,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        structural = report["structural"]
        print(
            "[RDP] validation passed "
            f"episodes={structural['episode_count']} "
            f"steps={structural['total_steps']} "
            f"source_checked={report['source_episode_count_checked']} "
            f"round_trip_error={report['relative_round_trip_max_error']:.3e} "
            f"warnings={len(report['warnings'])}"
        )
        print(f"[RDP] report={report['artifacts']['report']}")
        print(f"[RDP] contact_sheet={report['artifacts']['contact_sheet']}")


def main() -> None:
    try:
        _main()
    except Exception as error:  # noqa: BLE001
        print(f"[RDP] validation failed: {error}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
