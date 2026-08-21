#!/usr/bin/env python3
"""Summarize state, action, noise, and image coverage in an IL dataset."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import av
import matplotlib.pyplot as plt
import numpy as np
import zarr
from scipy.spatial.transform import Rotation as R
from scipy.stats import ks_2samp

from envs.assets import GENERATED_SOCKET_INIT_POS, load_insert_asset

AXES = ("x", "y", "z", "yaw")
ACTION_INDICES = (0, 1, 2, 5)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _describe(values: np.ndarray) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"count": 0}
    quantiles = np.quantile(array, (0.05, 0.25, 0.5, 0.75, 0.95))
    return {
        "count": len(array),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "p05": float(quantiles[0]),
        "p25": float(quantiles[1]),
        "median": float(quantiles[2]),
        "p75": float(quantiles[3]),
        "p95": float(quantiles[4]),
        "max": float(array.max()),
    }


def _axis_describe(values: np.ndarray, names: tuple[str, ...]) -> dict[str, Any]:
    array = np.asarray(values)
    return {name: _describe(array[:, index]) for index, name in enumerate(names)}


def _wrap_angle(value: np.ndarray) -> np.ndarray:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def _signed_relative_yaw(held: np.ndarray, fixed: np.ndarray, order: int) -> np.ndarray:
    held_rotation = R.from_quat(held[:, 3:7], scalar_first=True)
    fixed_rotation = R.from_quat(fixed[:, 3:7], scalar_first=True)
    relative = (fixed_rotation.inv() * held_rotation).as_matrix()
    yaw = np.arctan2(relative[:, 1, 0], relative[:, 0, 0])
    if order <= 0:
        return np.zeros_like(yaw)
    period = 2.0 * np.pi / float(order)
    return (yaw + period / 2.0) % period - period / 2.0


def _coverage_2d(
    values: np.ndarray,
    low: tuple[float, float],
    high: tuple[float, float],
    bins: int = 5,
) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    inside = np.logical_and(array >= low, array <= high).all(axis=1)
    histogram, _, _ = np.histogram2d(
        array[:, 0],
        array[:, 1],
        bins=bins,
        range=((low[0], high[0]), (low[1], high[1])),
    )
    occupied = int(np.count_nonzero(histogram))
    return {
        "bins": [bins, bins],
        "occupied_bins": occupied,
        "occupancy_fraction": occupied / float(bins * bins),
        "inside_configured_range_fraction": float(inside.mean()),
        "histogram": histogram.astype(int),
    }


def _coverage_1d(
    values: np.ndarray, low: float, high: float, bins: int
) -> dict[str, Any]:
    histogram, _ = np.histogram(values, bins=bins, range=(low, high))
    occupied = int(np.count_nonzero(histogram))
    return {
        "bins": bins,
        "occupied_bins": occupied,
        "occupancy_fraction": occupied / float(bins),
        "histogram": histogram.astype(int),
    }


def _pca_summary(values: np.ndarray, *, standardize: bool) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(array).all(axis=1)
    array = array[finite]
    if len(array) < 2:
        return {"samples": len(array), "nonconstant_dimensions": 0}
    array -= array.mean(axis=0, keepdims=True)
    scale = array.std(axis=0)
    active = scale > 1.0e-8
    array = array[:, active]
    if not array.shape[1]:
        return {"samples": len(array), "nonconstant_dimensions": 0}
    if standardize:
        array /= scale[active]
    singular_values = np.linalg.svd(array, full_matrices=False, compute_uv=False)
    eigenvalues = (singular_values**2 / max(1, len(array) - 1)).clip(min=0.0)
    total = float(eigenvalues.sum())
    ratios = eigenvalues / total if total > 0.0 else np.zeros_like(eigenvalues)
    nonzero = ratios[ratios > 0.0]
    effective_rank = float(np.exp(-np.sum(nonzero * np.log(nonzero))))
    cumulative = np.cumsum(ratios)
    return {
        "samples": len(array),
        "nonconstant_dimensions": int(array.shape[1]),
        "explained_variance_ratio": ratios[:10],
        "components_for_90pct": int(np.searchsorted(cumulative, 0.9) + 1),
        "effective_rank": effective_rank,
    }


def _nearest_neighbor_distances(values: np.ndarray) -> np.ndarray:
    difference = values[:, None, :] - values[None, :, :]
    distances = np.linalg.norm(difference, axis=-1)
    np.fill_diagonal(distances, np.inf)
    return distances.min(axis=1)


def _joint_reset_coverage(
    initial: dict[str, np.ndarray],
    reset: dict[str, Any],
    position_noise_std: np.ndarray,
    yaw_noise_std: float,
) -> dict[str, Any]:
    socket = initial["socket_position"][:, :2] - GENERATED_SOCKET_INIT_POS[:2]
    table = initial["table_delta_height"][:, None]
    yaw = initial["true_yaw"][:, None]
    position_noise = initial["socket_position_noise"]
    yaw_noise = initial["yaw_noise"][:, None]

    uniform_fields = (
        (socket, reset["socket_position"]["low"][:2], reset["socket_position"]["high"][:2]),
        (table, [reset["table_height"]["low"]], [reset["table_height"]["high"]]),
        (yaw, [reset["hand_yaw"]["low"]], [reset["hand_yaw"]["high"]]),
    )
    normalized = []
    uniform_dimensions = 0
    for values, low, high in uniform_fields:
        low_array = np.asarray(low, dtype=np.float64)
        high_array = np.asarray(high, dtype=np.float64)
        center = 0.5 * (low_array + high_array)
        expected_std = (high_array - low_array) / np.sqrt(12.0)
        active = expected_std > 1.0e-12
        if np.any(active):
            normalized.append((values[:, active] - center[active]) / expected_std[active])
            uniform_dimensions += int(np.count_nonzero(active))
    gaussian_dimensions = 0
    position_active = position_noise_std > 1.0e-12
    if np.any(position_active):
        normalized.append(
            position_noise[:, position_active] / position_noise_std[position_active]
        )
        gaussian_dimensions += int(np.count_nonzero(position_active))
    if yaw_noise_std > 1.0e-12:
        normalized.append(yaw_noise / yaw_noise_std)
        gaussian_dimensions += 1
    features = np.concatenate(normalized, axis=1)
    nearest = _nearest_neighbor_distances(features)
    correlation = np.corrcoef(features, rowvar=False)
    off_diagonal = np.abs(correlation - np.eye(correlation.shape[0]))

    rng = np.random.default_rng(20260807)
    reference_medians = []
    reference_means = []
    for _ in range(200):
        reference = np.concatenate(
            (
                rng.uniform(
                    -np.sqrt(3.0),
                    np.sqrt(3.0),
                    size=(len(features), uniform_dimensions),
                ),
                rng.normal(size=(len(features), gaussian_dimensions)),
            ),
            axis=1,
        )
        reference_nearest = _nearest_neighbor_distances(reference)
        reference_medians.append(float(np.median(reference_nearest)))
        reference_means.append(float(reference_nearest.mean()))
    reference_medians_array = np.asarray(reference_medians)
    observed_median = float(np.median(nearest))
    return {
        "dimensions": int(features.shape[1]),
        "normalized_feature_pca": _pca_summary(features, standardize=False),
        "nearest_neighbor_distance": _describe(nearest),
        "reference_random_median_distance": _describe(reference_medians_array),
        "reference_random_mean_distance": _describe(np.asarray(reference_means)),
        "observed_to_reference_median_ratio": observed_median
        / float(np.median(reference_medians_array)),
        "maximum_absolute_pairwise_correlation": float(off_diagonal.max()),
    }


def _first_video_frame(path: Path) -> np.ndarray:
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            return frame.to_ndarray(format="rgb24")
    raise ValueError(f"Video has no frames: {path}")


def _image_summary(episode_paths: list[Path], output: Path) -> dict[str, Any]:
    sampled = episode_paths[: min(100, len(episode_paths))]
    descriptors: dict[str, list[np.ndarray]] = {"front": [], "wrist": []}
    montage_count = min(8, len(sampled))
    figure, axes = plt.subplots(montage_count, 2, figsize=(8, 3 * montage_count))
    axes = np.asarray(axes).reshape(montage_count, 2)
    for episode_index, episode in enumerate(sampled):
        for camera_index, camera in enumerate(("front", "wrist")):
            frame = _first_video_frame(episode / "videos" / f"{camera}.mp4")
            gray = frame.astype(np.float32).mean(axis=-1)
            height, width = gray.shape
            descriptor = gray.reshape(32, height // 32, 32, width // 32).mean(
                axis=(1, 3)
            )
            descriptors[camera].append(descriptor.reshape(-1))
            if episode_index < montage_count:
                axes[episode_index, camera_index].imshow(frame)
                axes[episode_index, camera_index].axis("off")
                if episode_index == 0:
                    axes[episode_index, camera_index].set_title(camera)
    figure.tight_layout()
    figure.savefig(output / "initial_frame_montage.png", dpi=140)
    plt.close(figure)
    result: dict[str, Any] = {}
    for camera, values in descriptors.items():
        array = np.stack(values)
        pairwise = np.linalg.norm(array[:, None] - array[None, :], axis=-1)
        upper = pairwise[np.triu_indices(len(array), 1)]
        result[camera] = {
            "initial_frame_pca": _pca_summary(array, standardize=False),
            "pairwise_descriptor_l2": _describe(upper),
        }
    return result


def _load_manifest(root: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _load_episode(path: Path, order: int) -> dict[str, Any]:
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    store = zarr.open_group(str(path / "replay.zarr"), mode="r")["data"]
    data = {name: np.asarray(store[name]) for name in store}
    infos = [
        json.loads(line)
        for line in (path / "step_info.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    true_yaw = _signed_relative_yaw(data["held_pose_wxyz"], data["fixed_pose_wxyz"], order)
    phase = np.arctan2(data["rl_actor_obs_raw"][:, 7], data["rl_actor_obs_raw"][:, 8])
    symmetry_order = max(order, 1)
    phase_noise = _wrap_angle(phase - symmetry_order * true_yaw) / symmetry_order
    return {
        "path": path,
        "meta": meta,
        "data": data,
        "infos": infos,
        "true_yaw": true_yaw,
        "phase_noise": phase_noise,
    }


def _failure_reason(entry: dict[str, Any], episode: dict[str, Any] | None) -> str:
    reason = entry.get("termination_reason")
    if reason not in (None, "", "None"):
        return str(reason)
    infos = episode.get("infos", []) if episode is not None else []
    if not infos:
        return "unknown"
    terminal = infos[-1]
    if bool(terminal.get("invalid_physics", False)):
        return str(terminal.get("invalid_physics_reason") or "invalid_physics")
    if bool(terminal.get("TimeLimit.truncated", False)):
        return "environment_truncated"
    if bool(terminal.get("terminated", False)):
        return "environment_terminated"
    return "unknown"


def _initial_values(
    episodes: list[dict[str, Any]],
    indices: list[int] | None = None,
) -> dict[str, np.ndarray]:
    if not episodes:
        return {}
    sample_indices = indices or [0] * len(episodes)
    if len(sample_indices) != len(episodes):
        raise ValueError("Episode and initial-index counts differ")
    return {
        "socket_position": np.stack(
            [
                episode["data"]["fixed_position_true"][index]
                for episode, index in zip(episodes, sample_indices, strict=True)
            ]
        ),
        "socket_position_noise": np.stack(
            [
                episode["data"]["fixed_position_observed"][index]
                - episode["data"]["fixed_position_true"][index]
                for episode, index in zip(episodes, sample_indices, strict=True)
            ]
        ),
        "root_relative_position": np.stack(
            [
                episode["data"]["held_pose_wxyz"][index, :3]
                - episode["data"]["fixed_pose_wxyz"][index, :3]
                for episode, index in zip(episodes, sample_indices, strict=True)
            ]
        ),
        "eef_relative_position": np.stack(
            [
                episode["data"]["eef_pos"][index]
                - episode["data"]["fixed_position_true"][index]
                for episode, index in zip(episodes, sample_indices, strict=True)
            ]
        ),
        "table_delta_height": np.asarray(
            [
                episode["data"]["table_delta_height"][index, 0]
                for episode, index in zip(episodes, sample_indices, strict=True)
            ]
        ),
        "true_yaw": np.asarray(
            [
                episode["true_yaw"][index]
                for episode, index in zip(episodes, sample_indices, strict=True)
            ]
        ),
        "yaw_noise": np.asarray(
            [
                episode["phase_noise"][index]
                for episode, index in zip(episodes, sample_indices, strict=True)
            ]
        ),
    }


def _selection_bias(
    successful: dict[str, np.ndarray], failed: dict[str, np.ndarray]
) -> dict[str, Any]:
    if not failed:
        return {"available": False, "reason": "no failed attempts with replay data"}
    scalar_fields = {
        "socket_x": (successful["socket_position"][:, 0], failed["socket_position"][:, 0]),
        "socket_y": (successful["socket_position"][:, 1], failed["socket_position"][:, 1]),
        "root_x": (
            successful["root_relative_position"][:, 0],
            failed["root_relative_position"][:, 0],
        ),
        "root_y": (
            successful["root_relative_position"][:, 1],
            failed["root_relative_position"][:, 1],
        ),
        "abs_true_yaw_deg": (
            np.abs(np.rad2deg(successful["true_yaw"])),
            np.abs(np.rad2deg(failed["true_yaw"])),
        ),
        "position_noise_norm_mm": (
            np.linalg.norm(successful["socket_position_noise"], axis=1) * 1000.0,
            np.linalg.norm(failed["socket_position_noise"], axis=1) * 1000.0,
        ),
        "abs_yaw_noise_deg": (
            np.abs(np.rad2deg(successful["yaw_noise"])),
            np.abs(np.rad2deg(failed["yaw_noise"])),
        ),
    }
    result = {}
    for name, (success, failure) in scalar_fields.items():
        test = ks_2samp(success, failure)
        result[name] = {
            "success_mean": float(success.mean()),
            "failure_mean": float(failure.mean()),
            "ks_statistic": float(test.statistic),
            "p_value": float(test.pvalue),
        }
    success_abs_yaw = np.abs(np.rad2deg(successful["true_yaw"]))
    failure_abs_yaw = np.abs(np.rad2deg(failed["true_yaw"]))
    success_root_xy = np.linalg.norm(successful["root_relative_position"][:, :2], axis=1)
    failure_root_xy = np.linalg.norm(failed["root_relative_position"][:, :2], axis=1)
    success_noise = np.linalg.norm(successful["socket_position_noise"], axis=1)
    failure_noise = np.linalg.norm(failed["socket_position_noise"], axis=1)
    return {
        "available": True,
        "failure_samples": len(next(iter(failed.values()))),
        "fields": result,
        "tail_rates": {
            "abs_true_yaw_at_least_30deg": {
                "success_fraction": float(np.mean(success_abs_yaw >= 30.0)),
                "failure_fraction": float(np.mean(failure_abs_yaw >= 30.0)),
            },
            "initial_root_xy_at_least_15mm": {
                "success_fraction": float(np.mean(success_root_xy >= 0.015)),
                "failure_fraction": float(np.mean(failure_root_xy >= 0.015)),
            },
            "position_noise_norm_at_least_1mm": {
                "success_fraction": float(np.mean(success_noise >= 0.001)),
                "failure_fraction": float(np.mean(failure_noise >= 0.001)),
            },
        },
        "caution": "KS estimates are weak when the failure sample is small.",
    }


def _make_plots(
    output: Path,
    success_initial: dict[str, np.ndarray],
    failure_initial: dict[str, np.ndarray],
    trajectory: dict[str, np.ndarray],
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11, 9))
    root = success_initial["root_relative_position"] * 1000.0
    axes[0, 0].scatter(root[:, 0], root[:, 1], s=18, alpha=0.65, label="success")
    if failure_initial:
        failed = failure_initial["root_relative_position"] * 1000.0
        axes[0, 0].scatter(failed[:, 0], failed[:, 1], s=28, marker="x", label="failure")
    axes[0, 0].set(xlabel="initial root x (mm)", ylabel="initial root y (mm)")
    axes[0, 0].legend()

    socket = (
        success_initial["socket_position"][:, :2] - GENERATED_SOCKET_INIT_POS[:2]
    ) * 1000.0
    axes[0, 1].scatter(socket[:, 0], socket[:, 1], s=18, alpha=0.65)
    axes[0, 1].set(xlabel="socket offset x (mm)", ylabel="socket offset y (mm)")

    noise = success_initial["socket_position_noise"] * 1000.0
    axes[1, 0].scatter(noise[:, 0], noise[:, 1], s=18, alpha=0.65)
    axes[1, 0].set(xlabel="socket observation noise x (mm)", ylabel="noise y (mm)")

    axes[1, 1].scatter(
        np.rad2deg(success_initial["true_yaw"]),
        np.rad2deg(success_initial["yaw_noise"]),
        s=18,
        alpha=0.65,
    )
    axes[1, 1].set(xlabel="initial true relative yaw (deg)", ylabel="yaw noise (deg)")
    figure.tight_layout()
    figure.savefig(output / "initial_distribution.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes[0, 0].hexbin(
        trajectory["root_xy"] * 1000.0,
        trajectory["root_z"] * 1000.0,
        gridsize=45,
        bins="log",
        mincnt=1,
    )
    axes[0, 0].set(xlabel="root XY error (mm)", ylabel="remaining depth (mm)")
    axes[0, 1].hist(trajectory["progress"], bins=30)
    axes[0, 1].set(xlabel="insertion progress", ylabel="steps")
    axes[1, 0].hist(trajectory["episode_lengths"], bins=20)
    axes[1, 0].set(xlabel="episode length (steps)", ylabel="episodes")
    for index, axis in enumerate(AXES):
        axes[1, 1].hist(
            trajectory["command"][:, index],
            bins=40,
            histtype="step",
            label=axis,
        )
    axes[1, 1].set(xlabel="expert action command", ylabel="steps")
    axes[1, 1].legend()
    figure.tight_layout()
    figure.savefig(output / "trajectory_distribution.png", dpi=160)
    plt.close(figure)


def _control_source(episode: dict[str, Any]) -> np.ndarray:
    data = episode["data"]
    if "control_source" not in data:
        return np.ones(len(data["demonstration_action"]), dtype=np.int8)
    return np.asarray(data["control_source"]).reshape(-1)


def _phase_ids(episode: dict[str, Any]) -> np.ndarray:
    data = episode["data"]
    if "phase_id" not in data:
        return np.full(len(data["demonstration_action"]), 6, dtype=np.int8)
    return np.asarray(data["phase_id"]).reshape(-1)


def _first_insertion_index(episode: dict[str, Any]) -> int | None:
    indices = np.flatnonzero(_control_source(episode) == 1)
    return int(indices[0]) if len(indices) else None


def _concatenate_source(
    episodes: list[dict[str, Any]],
    field: str,
    source: int | None,
) -> np.ndarray:
    values = []
    for episode in episodes:
        array = np.asarray(episode["data"][field])
        mask = (
            np.ones(len(array), dtype=bool)
            if source is None
            else _control_source(episode) == source
        )
        values.append(array[mask])
    return np.concatenate(values)


def _phase_distribution(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    phase_names = {
        0: "approach",
        1: "descend",
        2: "close",
        3: "lift",
        4: "transfer",
        5: "handoff",
        6: "insert",
    }
    total_steps = sum(len(_phase_ids(episode)) for episode in episodes)
    result: dict[str, Any] = {}
    for phase_id, phase_name in phase_names.items():
        counts = np.asarray(
            [np.count_nonzero(_phase_ids(episode) == phase_id) for episode in episodes]
        )
        phase_actions = []
        phase_paths = []
        gripper_widths = []
        for episode in episodes:
            mask = _phase_ids(episode) == phase_id
            if not np.any(mask):
                continue
            phase_actions.append(
                episode["data"]["applied_action"][mask][:, ACTION_INDICES]
            )
            gripper_widths.append(
                episode["data"]["demonstration_action"][mask][:, 6]
            )
            position = episode["data"]["eef_pos"][mask]
            if len(position) > 1:
                phase_paths.append(
                    np.linalg.norm(np.diff(position, axis=0), axis=1).sum()
                )
        phase_action = (
            np.concatenate(phase_actions)
            if phase_actions
            else np.empty((0, len(ACTION_INDICES)))
        )
        gripper = (
            np.concatenate(gripper_widths)
            if gripper_widths
            else np.empty((0,), dtype=np.float64)
        )
        result[phase_name] = {
            "episode_step_count": _describe(counts),
            "total_steps": int(counts.sum()),
            "transition_fraction": float(counts.sum() / max(1, total_steps)),
            "action_pca": _pca_summary(phase_action, standardize=False),
            "eef_path_length_m": _describe(np.asarray(phase_paths)),
            "gripper_width_m": _describe(gripper),
        }
    return result


def analyze(root: Path) -> dict[str, Any]:
    dataset_meta = json.loads((root / "dataset_meta.json").read_text(encoding="utf-8"))
    manifest = _load_manifest(root)
    asset_id = str(dataset_meta["environment_identity"]["asset_id"])
    asset = load_insert_asset(asset_id)
    order = int(asset.yaw_symmetry_order)
    success_entries = [entry for entry in manifest if entry["status"] == "success"]
    failure_entries = [entry for entry in manifest if entry["status"] == "failure"]
    successes = [_load_episode(root / entry["path"], order) for entry in success_entries]
    failures = [
        _load_episode(root / entry["path"], order)
        for entry in failure_entries
        if entry.get("path") and (root / entry["path"] / "replay.zarr").is_dir()
    ]
    failure_episode_by_path = {
        str(episode["path"].relative_to(root)): episode for episode in failures
    }
    failure_reasons = Counter(
        _failure_reason(entry, failure_episode_by_path.get(str(entry.get("path", ""))))
        for entry in failure_entries
    )
    success_insertion_indices = [_first_insertion_index(episode) for episode in successes]
    if any(index is None for index in success_insertion_indices):
        raise ValueError("Successful grasp_then_insert episode has no RL insertion segment")
    success_initial = _initial_values(
        successes,
        [int(index) for index in success_insertion_indices if index is not None],
    )
    insertion_failures = [
        episode for episode in failures if _first_insertion_index(episode) is not None
    ]
    failure_initial = _initial_values(
        insertion_failures,
        [
            int(index)
            for episode in insertion_failures
            if (index := _first_insertion_index(episode)) is not None
        ],
    )

    infos = [
        info
        for episode in successes
        for info, is_insertion in zip(
            episode["infos"], _control_source(episode) == 1, strict=True
        )
        if is_insertion
    ]
    command = _concatenate_source(successes, "expert_action_command", 1)[
        :, ACTION_INDICES
    ]
    applied = _concatenate_source(successes, "applied_action", 1)[:, ACTION_INDICES]
    demonstration_action = _concatenate_source(successes, "demonstration_action", 1)
    full_demonstration_action = _concatenate_source(
        successes, "demonstration_action", None
    )
    planner_applied = _concatenate_source(successes, "applied_action", 0)[
        :, ACTION_INDICES
    ]
    observations = _concatenate_source(successes, "rl_actor_obs_raw", 1)
    planner_observations = _concatenate_source(successes, "rl_actor_obs_raw", 0)
    full_observations = _concatenate_source(successes, "rl_actor_obs_raw", None)
    root_xy = np.asarray([info["root_to_socket_xy"] for info in infos])
    root_z = np.asarray([info["root_to_socket_z"] for info in infos])
    progress = np.asarray(
        [info["benchmark_metrics"]["insertion_progress_fraction"] for info in infos]
    )
    force = np.asarray([info["wrist_force_norm"] for info in infos])
    yaw_error = np.asarray([info["yaw_error_deg"] for info in infos])
    lengths = np.asarray(
        [np.count_nonzero(_control_source(episode) == 1) for episode in successes]
    )
    planning_lengths = np.asarray(
        [np.count_nonzero(_control_source(episode) == 0) for episode in successes]
    )
    full_lengths = lengths + planning_lengths
    first_success = np.asarray(
        [
            episode["meta"]["first_success_step"] - planning_steps
            for episode, planning_steps in zip(
                successes, planning_lengths, strict=True
            )
        ]
    )
    path_lengths = np.asarray(
        [
            np.linalg.norm(
                np.diff(
                    episode["data"]["eef_pos"][_control_source(episode) == 1],
                    axis=0,
                ),
                axis=1,
            ).sum()
            for episode in successes
        ]
    )
    full_path_lengths = np.asarray(
        [
            np.linalg.norm(
                np.diff(episode["data"]["eef_pos"], axis=0), axis=1
            ).sum()
            for episode in successes
        ]
    )

    reset = dataset_meta["environment_config"]["randomization"]["reset"]
    socket_low = tuple(float(value) for value in reset["socket_position"]["low"][:2])
    socket_high = tuple(float(value) for value in reset["socket_position"]["high"][:2])
    socket_offset = (
        success_initial["socket_position"][:, :2] - GENERATED_SOCKET_INIT_POS[:2]
    )
    hand_yaw_low = float(reset["hand_yaw"]["low"])
    hand_yaw_high = float(reset["hand_yaw"]["high"])
    noise_cfg = dataset_meta["environment_config"]["observation_noise"]
    configured_position_noise = np.asarray(
        noise_cfg["socket_position"]["episode_bias_std"], dtype=np.float64
    )
    configured_yaw_noise = float(noise_cfg["relative_yaw"]["episode_bias_std"][0])
    table_cfg = reset["table_height"]
    hand_position_low = tuple(
        float(value) for value in reset["hand_position"]["low"][:2]
    )
    hand_position_high = tuple(
        float(value) for value in reset["hand_position"]["high"][:2]
    )
    action_stats = {}
    for index, axis in enumerate(AXES):
        action_stats[axis] = {
            "command": _describe(command[:, index]),
            "applied": _describe(applied[:, index]),
            "command_abs_below_0p05_fraction": float(
                np.mean(np.abs(command[:, index]) < 0.05)
            ),
            "command_saturation_fraction": float(
                np.mean(np.abs(command[:, index]) >= 0.95)
            ),
            "applied_abs_below_0p05_fraction": float(
                np.mean(np.abs(applied[:, index]) < 0.05)
            ),
            "applied_saturation_fraction": float(
                np.mean(np.abs(applied[:, index]) >= 0.95)
            ),
        }

    success_step_count = sum(
        int(np.count_nonzero(episode["data"]["success"])) for episode in successes
    )
    post_first_success_steps = int(np.sum(lengths - first_success))

    result = {
        "dataset": {
            "root": str(root.resolve()),
            "asset_id": asset_id,
            "demonstration_mode": str(
                dataset_meta.get("demonstration_mode", "insert_only")
            ),
            "checkpoint": dataset_meta["expert_checkpoint"],
            "success_episodes": len(successes),
            "failure_attempts": len(failure_entries),
            "attempt_success_rate": len(successes) / max(1, len(success_entries) + len(failure_entries)),
            "total_steps": int(full_lengths.sum()),
            "planning_steps": int(planning_lengths.sum()),
            "insertion_steps": int(lengths.sum()),
            "planning_transition_fraction": float(
                planning_lengths.sum() / full_lengths.sum()
            ),
            "total_control_time_s": float(
                full_lengths.sum() * successes[0]["meta"]["control_dt"]
            ),
            "failure_reasons": failure_reasons,
            "size_bytes": sum(path.stat().st_size for path in root.rglob("*") if path.is_file()),
        },
        "initial_distribution": {
            "socket_position_m": _axis_describe(success_initial["socket_position"], ("x", "y", "z")),
            "socket_position_offset_xy_m": _axis_describe(socket_offset, ("x", "y")),
            "root_relative_position_m": _axis_describe(
                success_initial["root_relative_position"], ("x", "y", "z")
            ),
            "eef_relative_position_m": _axis_describe(
                success_initial["eef_relative_position"], ("x", "y", "z")
            ),
            "table_delta_height_m": _describe(success_initial["table_delta_height"]),
            "true_yaw_deg": _describe(np.rad2deg(success_initial["true_yaw"])),
            "socket_position_episode_noise_m": _axis_describe(
                success_initial["socket_position_noise"], ("x", "y", "z")
            ),
            "yaw_episode_noise_deg": _describe(np.rad2deg(success_initial["yaw_noise"])),
            "configured_socket_noise_std_m": configured_position_noise,
            "configured_yaw_noise_std_deg": float(np.rad2deg(configured_yaw_noise)),
            "socket_xy_coverage": _coverage_2d(
                socket_offset, socket_low, socket_high
            ),
            "eef_relative_xy_coverage": _coverage_2d(
                success_initial["eef_relative_position"][:, :2],
                hand_position_low,
                hand_position_high,
            ),
            "true_yaw_coverage": _coverage_1d(
                success_initial["true_yaw"], hand_yaw_low, hand_yaw_high, 12
            ),
            "table_range_coverage_fraction": float(
                np.ptp(success_initial["table_delta_height"])
                / (float(table_cfg["high"]) - float(table_cfg["low"]))
            ),
            "joint_reset_noise_coverage": _joint_reset_coverage(
                success_initial,
                reset,
                configured_position_noise,
                configured_yaw_noise,
            ),
        },
        "trajectory_distribution": {
            "episode_length_steps": _describe(full_lengths),
            "planning_length_steps": _describe(planning_lengths),
            "insertion_length_steps": _describe(lengths),
            "first_success_step": _describe(first_success),
            "eef_path_length_m": _describe(full_path_lengths),
            "insertion_eef_path_length_m": _describe(path_lengths),
            "root_xy_error_m": _describe(root_xy),
            "remaining_depth_m": _describe(root_z),
            "insertion_progress": _describe(progress),
            "yaw_error_deg": _describe(yaw_error),
            "wrist_force_n": _describe(force),
            "progress_step_fractions": {
                "above_entry": float(np.mean(progress == 0.0)),
                "entry_to_half": float(np.mean((progress > 0.0) & (progress < 0.5))),
                "half_to_95pct": float(np.mean((progress >= 0.5) & (progress < 0.95))),
                "at_least_95pct": float(np.mean(progress >= 0.95)),
            },
            "success_labeled_step_fraction": success_step_count / float(lengths.sum()),
            "post_first_success_step_fraction": post_first_success_steps
            / float(lengths.sum()),
        },
        "action_distribution": {
            "axes": action_stats,
            "command_pca": _pca_summary(command, standardize=False),
            "applied_pca": _pca_summary(applied, standardize=False),
            "demonstration_action_pca": _pca_summary(
                demonstration_action, standardize=False
            ),
            "full_demonstration_action_pca": _pca_summary(
                full_demonstration_action, standardize=False
            ),
            "planner_applied_pca": _pca_summary(
                planner_applied, standardize=False
            ),
            "unused_roll_std": float(demonstration_action[:, 3].std()),
            "unused_pitch_std": float(demonstration_action[:, 4].std()),
            "gripper_width": _describe(demonstration_action[:, 6]),
        },
        "actor_observation_distribution": _pca_summary(observations, standardize=True),
        "planner_observation_distribution": _pca_summary(
            planner_observations, standardize=True
        ),
        "full_observation_distribution": _pca_summary(
            full_observations, standardize=True
        ),
        "phase_distribution": _phase_distribution(successes),
        "success_selection_bias": _selection_bias(success_initial, failure_initial),
    }
    trajectory = {
        "root_xy": root_xy,
        "root_z": root_z,
        "progress": progress,
        "episode_lengths": lengths,
        "command": command,
    }
    _make_plots(root, success_initial, failure_initial, trajectory)
    result["image_distribution"] = _image_summary(
        [episode["path"] for episode in successes], root
    )
    return result


def _fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def _write_markdown(root: Path, result: dict[str, Any]) -> None:
    dataset = result["dataset"]
    initial = result["initial_distribution"]
    trajectory = result["trajectory_distribution"]
    action = result["action_distribution"]
    position_noise = initial["socket_position_episode_noise_m"]
    lines = [
        "# Connector RL expert IL 数据集分布报告",
        "",
        f"- 采集模式：`{dataset['demonstration_mode']}`",
        f"- 成功 episode：{dataset['success_episodes']}",
        f"- 失败 attempt：{dataset['failure_attempts']}",
        f"- Attempt 成功率：{_fmt(100.0 * dataset['attempt_success_rate'], 1)}%",
        f"- 总 transition：{dataset['total_steps']:,}",
        f"- Planner / RL insertion transition：{dataset['planning_steps']:,} / {dataset['insertion_steps']:,}",
        f"- Planner transition 占比：{_fmt(100.0 * dataset['planning_transition_fraction'], 1)}%",
        f"- 数据集大小：{_fmt(dataset['size_bytes'] / 1024**2, 1)} MiB",
        f"- Expert：`{dataset['checkpoint']}`",
        "",
        "## Reset 与观测噪声覆盖",
        "",
        f"- Socket XY 5x5 occupancy: {_fmt(100.0 * initial['socket_xy_coverage']['occupancy_fraction'], 1)}%",
        f"- EEF-relative XY 5x5 occupancy: {_fmt(100.0 * initial['eef_relative_xy_coverage']['occupancy_fraction'], 1)}%",
        f"- Relative-yaw 12-bin occupancy: {_fmt(100.0 * initial['true_yaw_coverage']['occupancy_fraction'], 1)}%",
        f"- Table-height sampled range / configured range: {_fmt(100.0 * initial['table_range_coverage_fraction'], 1)}%",
        "- Empirical socket episode-noise std (mm): "
        + ", ".join(
            f"{axis}={_fmt(position_noise[axis]['std'] * 1000.0)}"
            for axis in ("x", "y", "z")
        ),
        f"- Empirical yaw episode-noise std: {_fmt(initial['yaw_episode_noise_deg']['std'])} deg",
        (
            "- "
            f"{initial['joint_reset_noise_coverage']['dimensions']}D reset/noise "
            "nearest-neighbor distance vs random reference: "
            f"{_fmt(initial['joint_reset_noise_coverage']['observed_to_reference_median_ratio'])}x"
        ),
        "",
        "![Initial distributions](initial_distribution.png)",
        "",
        "![Initial camera frames](initial_frame_montage.png)",
        "",
        "## 成功轨迹覆盖",
        "",
        f"- 完整 episode：median {trajectory['episode_length_steps']['median']:.0f}，p05-p95 {trajectory['episode_length_steps']['p05']:.0f}-{trajectory['episode_length_steps']['p95']:.0f} step",
        f"- Planner：median {trajectory['planning_length_steps']['median']:.0f} step",
        f"- RL insertion：median {trajectory['insertion_length_steps']['median']:.0f} step",
        f"- RL insertion 内首次成功：median step {trajectory['first_success_step']['median']:.0f}",
        f"- 完整 EEF 路径：median {_fmt(trajectory['eef_path_length_m']['median'] * 1000.0, 1)} mm",
        f"- 插入段 EEF 路径：median {_fmt(trajectory['insertion_eef_path_length_m']['median'] * 1000.0, 1)} mm",
        f"- 插入段 Root XY 误差：p05-p95 {_fmt(trajectory['root_xy_error_m']['p05'] * 1000.0)}-{_fmt(trajectory['root_xy_error_m']['p95'] * 1000.0)} mm",
        f"- 插入段腕部力：p95 {_fmt(trajectory['wrist_force_n']['p95'])} N，max {_fmt(trajectory['wrist_force_n']['max'])} N",
        f"- 首次成功后的 insertion frame：{_fmt(100.0 * trajectory['post_first_success_step_fraction'], 1)}%",
        "",
        "![Trajectory distributions](trajectory_distribution.png)",
        "",
        "## 动作与观测维度",
        "",
        f"- RL insertion EMA-applied 有效动作 PCA rank：{_fmt(action['applied_pca']['effective_rank'])} / 4；90% 方差需要 {action['applied_pca']['components_for_90pct']} 个分量",
        f"- Planner EMA-applied 有效动作 PCA rank：{_fmt(action['planner_applied_pca'].get('effective_rank', 0.0))} / 4",
        f"- 完整 7D demonstration target 非常量维数：{action['full_demonstration_action_pca']['nonconstant_dimensions']}",
        f"- RL actor observation 标准化 PCA rank：{_fmt(result['actor_observation_distribution']['effective_rank'])} / {result['actor_observation_distribution']['nonconstant_dimensions']}",
        "",
        "## 说明",
        "",
        "本文件记录单个数据集的测量结果；六组之间的过窄判断与建议见汇总报告。",
        "",
    ]
    (root / "distribution_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    root = args.dataset.resolve()
    result = analyze(root)
    (root / "distribution_summary.json").write_text(
        json.dumps(_jsonable(result), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_markdown(root, result)
    print(root / "distribution_report.md")


if __name__ == "__main__":
    main()
