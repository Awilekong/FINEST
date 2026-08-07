from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

from benchmark.console import error_console
from envs.rl.mjlab.config import (
    EVAL_DEVICE,
    EVAL_NUM_ENVS,
    EVAL_SEED,
    TASK_EPISODE_STEPS,
    TRAIN_EVAL_EPISODES,
    load_run_config,
    task_config,
)
from envs.rl.mjlab import wall_pivot_config
from envs.rl.mjlab.env import (
    ForceBenchManagerBasedRlEnv,
    REWARD_COMPONENT_KEYS,
    make_single_arm_insert_env_cfg,
    make_wall_pivot_env_cfg,
)
from envs.rl.mjlab.state import (
    CONNECTOR_STRICT_PENETRATION_THRESHOLD_M,
)
from envs.rl.mjlab.inference import MjlabInferencePolicy
from envs.rl.mjlab.layout import (
    checkpoints_dir,
    latest_checkpoint,
    run_dir_from_checkpoint,
)


TERMINAL_DIAGNOSTIC_KEYS = {
    "root_xy_m": "terminal_root_to_socket_xy_m",
    "root_z_m": "terminal_root_to_socket_z_m",
    "tip_xy_m": "terminal_tip_to_socket_xy_m",
    "tip_z_m": "terminal_tip_to_socket_z_m",
    "yaw_error_rad": "terminal_phase_error_rad",
    "penetration_m": "terminal_peg_socket_penetration_m",
    "peg_tilt_deg": "terminal_peg_tilt_deg",
    "wrist_force_n": "terminal_wrist_force_n",
}

WALL_PIVOT_TERMINAL_DIAGNOSTIC_KEYS = {
    "theta_rad": "terminal_wall_pivot_theta_rad",
    "wall_gap_m": "terminal_wall_pivot_gap_m",
    "box_y_m": "terminal_wall_pivot_box_y_m",
    "wrist_force_n": "terminal_wrist_force_n",
}


def _load_training_params(run_dir: Path) -> dict[str, Any]:
    return load_run_config(run_dir)


def _resolve_checkpoint(run_dir: Path, value: str | None) -> Path:
    if value is None:
        return latest_checkpoint(run_dir)
    path = Path(value).expanduser()
    if not path.is_absolute():
        direct = run_dir / path
        path = direct if direct.is_file() else checkpoints_dir(run_dir) / path
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def _checkpoint_step(checkpoint: Path, params: dict[str, Any]) -> int:
    run_dir = run_dir_from_checkpoint(checkpoint)
    if checkpoint.name == "best_model.pt":
        best_metadata = run_dir / "best_gpu_eval.json"
        if not best_metadata.is_file():
            raise FileNotFoundError(
                f"Best checkpoint is missing selection metadata: {best_metadata}"
            )
        selected = json.loads(best_metadata.read_text(encoding="utf-8"))
        for key in ("global_step", "checkpoint_timesteps"):
            if key in selected:
                return int(selected[key])
        raise ValueError(
            f"Best checkpoint metadata has no global step: {best_metadata}"
        )
    try:
        iteration = int(checkpoint.stem.rsplit("_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(
            f"Cannot infer iteration from checkpoint {checkpoint}"
        ) from exc
    metadata_path = run_dir / "run_metadata.json"
    if not metadata_path.is_file():
        metadata_path = Path(params["run"]["log_root"]) / "run_metadata.json"
    if not metadata_path.is_file():
        metadata_path = checkpoint.resolve().parent / "run_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError("MJLab run is missing run_metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if "num_envs" in metadata:
        num_envs = int(metadata["num_envs"])
    else:
        num_envs = int(metadata["num_envs_per_gpu"]) * int(metadata["world_size"])
    return (iteration + 1) * num_envs * int(metadata["num_steps_per_env"])


def _insertion_episode_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    returns = torch.tensor([row["return"] for row in rows], dtype=torch.float64)
    lengths = torch.tensor([row["length"] for row in rows], dtype=torch.float64)
    success = torch.tensor([row["success"] for row in rows], dtype=torch.float64)
    invalid = torch.tensor(
        [row["invalid_physics"] for row in rows], dtype=torch.float64
    )
    completed = torch.tensor([row["completed"] for row in rows], dtype=torch.float64)
    strict_success = torch.tensor(
        [row["strict_success"] for row in rows], dtype=torch.float64
    )
    return {
        "episodes": len(rows),
        "successes": int(success.sum().item()),
        "success_rate": float(success.mean().item()),
        "strict_successes": int(strict_success.sum().item()),
        "strict_success_rate": float(strict_success.mean().item()),
        "legacy_strict_false_positives": int(
            torch.count_nonzero((success > 0.0) & (strict_success == 0.0)).item()
        ),
        "invalid_physics_episodes": int(invalid.sum().item()),
        "invalid_physics_rate": float(invalid.mean().item()),
        "completed_rate": float(completed.mean().item()),
        "mean_episode_return": float(returns.mean().item()),
        "std_episode_return": float(returns.std(unbiased=False).item()),
        "mean_episode_length": float(lengths.mean().item()),
        "mean_final_root_xy_m": float(
            torch.tensor([row["final_root_xy_m"] for row in rows]).mean().item()
        ),
        "mean_final_root_z_m": float(
            torch.tensor([row["final_root_z_m"] for row in rows]).mean().item()
        ),
        "mean_final_tip_xy_m": float(
            torch.tensor([row["final_tip_xy_m"] for row in rows]).mean().item()
        ),
        "mean_final_tip_z_m": float(
            torch.tensor([row["final_tip_z_m"] for row in rows]).mean().item()
        ),
        "mean_final_yaw_error_deg": float(
            torch.rad2deg(torch.tensor([row["final_yaw_error_rad"] for row in rows]))
            .mean()
            .item()
        ),
        "max_peg_socket_penetration_m": float(
            max(row["max_peg_socket_penetration_m"] for row in rows)
        ),
        "max_wrist_force_n": float(max(row["max_wrist_force_n"] for row in rows)),
    }


def _wall_pivot_episode_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    returns = torch.tensor([row["return"] for row in rows], dtype=torch.float64)
    lengths = torch.tensor([row["length"] for row in rows], dtype=torch.float64)
    success = torch.tensor([row["success"] for row in rows], dtype=torch.float64)
    invalid = torch.tensor(
        [row["invalid_physics"] for row in rows], dtype=torch.float64
    )
    completed = torch.tensor([row["completed"] for row in rows], dtype=torch.float64)
    final_theta = torch.tensor(
        [row["final_theta_rad"] for row in rows], dtype=torch.float64
    )
    return {
        "episodes": len(rows),
        "successes": int(success.sum().item()),
        "success_rate": float(success.mean().item()),
        "invalid_physics_episodes": int(invalid.sum().item()),
        "invalid_physics_rate": float(invalid.mean().item()),
        "completed_rate": float(completed.mean().item()),
        "mean_episode_return": float(returns.mean().item()),
        "std_episode_return": float(returns.std(unbiased=False).item()),
        "mean_episode_length": float(lengths.mean().item()),
        "mean_final_wall_pivot_theta_rad": float(final_theta.mean().item()),
        "mean_final_wall_pivot_theta_deg": float(
            torch.rad2deg(final_theta).mean().item()
        ),
        "mean_final_wall_pivot_gap_m": float(
            torch.tensor([row["final_wall_gap_m"] for row in rows]).mean().item()
        ),
        "max_wall_pivot_gap_m": float(
            max(row["max_wall_pivot_gap_m"] for row in rows)
        ),
        "mean_final_wall_pivot_box_y_m": float(
            torch.tensor([row["final_box_y_m"] for row in rows]).mean().item()
        ),
        "max_wall_pivot_box_y_m": float(max(row["max_box_y_m"] for row in rows)),
        "min_wall_pivot_theta_deg": float(
            math.degrees(min(row["min_theta_rad"] for row in rows))
        ),
        "max_wrist_force_n": float(max(row["max_wrist_force_n"] for row in rows)),
    }


def _failure_reason(
    *,
    legacy_success: bool,
    strict_success: bool,
    final_root_xy_m: float,
    final_root_z_m: float,
    final_yaw_error_rad: float,
    phase_tolerance_rad: float,
    max_penetration_m: float,
    invalid_physics: bool,
) -> str:
    if strict_success:
        return "strict_success"
    if invalid_physics:
        return "invalid_physics"
    if legacy_success and final_yaw_error_rad > phase_tolerance_rad:
        return "legacy_false_positive_yaw"
    if legacy_success and max_penetration_m > CONNECTOR_STRICT_PENETRATION_THRESHOLD_M:
        return "legacy_false_positive_penetration"
    if final_root_xy_m >= 0.0025:
        return "xy_not_aligned"
    if final_root_z_m >= 0.0015:
        return "not_fully_inserted"
    return "other_failure"


def _wall_pivot_failure_reason(
    *,
    success: bool,
    final_theta_rad: float,
    final_wall_gap_m: float,
    final_box_y_m: float,
    invalid_physics: bool,
) -> str:
    if success:
        return "success"
    if invalid_physics:
        return "invalid_physics"
    if final_theta_rad >= math.radians(5.0):
        return "not_pivoted_to_vertical"
    if final_wall_gap_m > 0.01:
        return "lost_wall_contact"
    if final_box_y_m > 0.015:
        return "box_lateral_drift"
    return "other_failure"


def _reward_component_summary(
    rows: list[dict[str, Any]],
    reward_component_keys: Sequence[str],
) -> dict[str, float]:
    total_steps = max(1, sum(int(row["length"]) for row in rows))
    return {
        f"{key}_mean": (
            sum(float(row[key]) * int(row["length"]) for row in rows) / total_steps
        )
        for key in reward_component_keys
    }


def evaluate_checkpoint(
    *,
    run_dir: Path,
    checkpoint: Path,
    output_dir: Path,
    episodes: int,
    num_envs: int,
    max_steps: int,
    seed: int,
    device: str,
) -> dict[str, Any]:
    """Evaluate an MJLab policy in-domain with vectorized GPU simulation."""
    params = _load_training_params(run_dir)
    checkpoint_step = _checkpoint_step(checkpoint, params)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch_device = torch.device(device)
    if torch_device.type != "cuda":
        raise ValueError("MJLab numerical evaluation requires a CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.set_device(torch_device)
    if torch_device.index is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(torch_device.index)
    configure_torch_backends()

    vector_width = min(int(episodes), int(num_envs))
    task_name = str(params["environment"].get("task_id", "regular_insert"))
    is_wall_pivot = task_name == "wall_pivot"
    contract = task_config(params)
    reward_component_keys = (
        wall_pivot_config.REWARD_COMPONENT_KEYS
        if is_wall_pivot
        else REWARD_COMPONENT_KEYS
    )
    env_cfg = (
        make_wall_pivot_env_cfg(
            contract,
            num_envs=vector_width,
            seed=int(seed),
        )
        if is_wall_pivot
        else make_single_arm_insert_env_cfg(
            contract,
            num_envs=vector_width,
            seed=int(seed),
        )
    )
    environment = ForceBenchManagerBasedRlEnv(cfg=env_cfg, device=str(torch_device))
    phase_tolerance_deg = None
    phase_tolerance_rad = math.inf
    if not is_wall_pivot:
        phase_tolerance_deg = environment.forcebench_state.asset.phase_tolerance_deg
        phase_tolerance_rad = (
            math.inf
            if phase_tolerance_deg is None
            else math.radians(phase_tolerance_deg)
        )
    env = RslRlVecEnvWrapper(environment, clip_actions=1.0)
    policy = MjlabInferencePolicy(
        env=env,
        config=params,
        device=str(torch_device),
        checkpoint_path=checkpoint,
    )
    rows: list[dict[str, Any]] = []
    start_time = time.perf_counter()
    try:
        episode_offset = 0
        batch_index = 0
        while episode_offset < episodes:
            batch_size = min(vector_width, episodes - episode_offset)
            target = torch.arange(vector_width, device=torch_device) < batch_size
            finished = ~target
            episode_return = torch.zeros(
                vector_width, device=torch_device, dtype=torch.float64
            )
            episode_length = torch.zeros(
                vector_width, device=torch_device, dtype=torch.long
            )
            episode_success = torch.zeros(
                vector_width, device=torch_device, dtype=torch.bool
            )
            episode_strict_success = torch.zeros_like(episode_success)
            invalid_physics = torch.zeros_like(episode_success)
            max_penetration = torch.zeros(
                vector_width, device=torch_device, dtype=torch.float32
            )
            max_wall_gap = torch.zeros_like(max_penetration)
            max_box_y = torch.zeros_like(max_penetration)
            min_theta = torch.full_like(max_penetration, math.inf)
            max_wrist_force = torch.zeros_like(max_penetration)
            metric_keys = (
                (
                    "theta_rad",
                    "wall_gap_m",
                    "box_y_m",
                    "wrist_force_n",
                )
                if is_wall_pivot
                else (
                    "root_xy_m",
                    "root_z_m",
                    "tip_xy_m",
                    "tip_z_m",
                    "yaw_error_rad",
                    "penetration_m",
                    "peg_tilt_deg",
                    "wrist_force_n",
                )
            )
            final_metrics = {
                key: torch.zeros_like(max_penetration) for key in metric_keys
            }
            episode_components = {
                key: torch.zeros(
                    vector_width,
                    device=torch_device,
                    dtype=torch.float64,
                )
                for key in reward_component_keys
            }
            observations, _ = env.reset()
            episode_start = torch.ones_like(episode_success)

            for _ in range(max_steps):
                active = ~finished
                if not bool(active.any()):
                    break
                actions = policy.predict_tensor(
                    observations,
                    episode_start=episode_start,
                )
                observations, rewards, dones, extras = env.step(actions)
                dones = dones.to(torch.bool)
                episode_return[active] += rewards[active].to(torch.float64)
                episode_length[active] += 1
                for key in reward_component_keys:
                    episode_components[key][active] += (
                        environment.forcebench_state.reward_components[key][active].to(
                            torch.float64
                        )
                    )

                step_success = environment.forcebench_state.success().clone()
                step_invalid = environment.forcebench_state.invalid_physics().clone()
                if is_wall_pivot:
                    step_strict_success = torch.zeros_like(step_success)
                    step_metrics = {
                        "theta_rad": (
                            environment.forcebench_state.box_vertical_angle()
                        ),
                        "wall_gap_m": environment.forcebench_state.box_wall_gap(),
                        "box_y_m": environment.forcebench_state.data.xpos[
                            :, environment.forcebench_state.box_body_id, 1
                        ].abs(),
                        "wrist_force_n": torch.linalg.vector_norm(
                            environment.forcebench_state.processed_wrist_wrench[:, :3],
                            dim=-1,
                        ),
                    }
                else:
                    step_strict_success = (
                        environment.forcebench_state.strict_success().clone()
                    )
                    root_xy, root_z = (
                        environment.forcebench_state.root_to_socket_metrics()
                    )
                    tip_xy, tip_z = (
                        environment.forcebench_state.tip_to_socket_metrics()
                    )
                    step_metrics = {
                        "root_xy_m": root_xy,
                        "root_z_m": root_z,
                        "tip_xy_m": tip_xy,
                        "tip_z_m": tip_z,
                        "yaw_error_rad": (
                            environment.forcebench_state.connector_yaw_error_rad()
                        ),
                        "penetration_m": (
                            environment.forcebench_state.peg_socket_penetration_m()
                        ),
                        "peg_tilt_deg": environment.forcebench_state.peg_tilt_deg(),
                        "wrist_force_n": torch.linalg.vector_norm(
                            environment.forcebench_state.processed_wrist_wrench[:, :3],
                            dim=-1,
                        ),
                    }
                terminal_ids = extras.get("terminal_env_ids")
                if terminal_ids is not None:
                    terminal_ids = terminal_ids.to(torch_device, dtype=torch.long)
                    step_success[terminal_ids] = extras["terminal_success"].to(
                        torch_device, dtype=torch.bool
                    )
                    if is_wall_pivot:
                        terminal_metric_keys = WALL_PIVOT_TERMINAL_DIAGNOSTIC_KEYS
                    else:
                        step_strict_success[terminal_ids] = extras[
                            "terminal_strict_success"
                        ].to(torch_device, dtype=torch.bool)
                        terminal_metric_keys = TERMINAL_DIAGNOSTIC_KEYS
                    step_invalid[terminal_ids] = extras["terminal_invalid_physics"].to(
                        torch_device, dtype=torch.bool
                    )
                    for key, terminal_key in terminal_metric_keys.items():
                        step_metrics[key][terminal_ids] = extras[terminal_key].to(
                            torch_device
                        )
                episode_success |= active & step_success
                episode_strict_success |= active & step_strict_success
                invalid_physics |= active & step_invalid
                max_penetration = torch.maximum(
                    max_penetration,
                    torch.where(
                        active,
                        (
                            torch.zeros_like(max_penetration)
                            if is_wall_pivot
                            else step_metrics["penetration_m"]
                        ),
                        max_penetration,
                    ),
                )
                if is_wall_pivot:
                    max_wall_gap = torch.maximum(
                        max_wall_gap,
                        torch.where(active, step_metrics["wall_gap_m"], max_wall_gap),
                    )
                    max_box_y = torch.maximum(
                        max_box_y,
                        torch.where(active, step_metrics["box_y_m"], max_box_y),
                    )
                    min_theta = torch.minimum(
                        min_theta,
                        torch.where(active, step_metrics["theta_rad"], min_theta),
                    )
                max_wrist_force = torch.maximum(
                    max_wrist_force,
                    torch.where(active, step_metrics["wrist_force_n"], max_wrist_force),
                )
                for key, value in step_metrics.items():
                    final_metrics[key][active] = value[active]
                finished |= active & dones
                episode_start = dones

            completed = finished & target
            host_return = episode_return[:batch_size].cpu().tolist()
            host_length = episode_length[:batch_size].cpu().tolist()
            host_success = episode_success[:batch_size].cpu().tolist()
            host_strict_success = episode_strict_success[:batch_size].cpu().tolist()
            host_invalid = invalid_physics[:batch_size].cpu().tolist()
            host_completed = completed[:batch_size].cpu().tolist()
            host_components = {
                key: values[:batch_size].cpu().tolist()
                for key, values in episode_components.items()
            }
            host_final_metrics = {
                key: values[:batch_size].cpu().tolist()
                for key, values in final_metrics.items()
            }
            host_max_penetration = max_penetration[:batch_size].cpu().tolist()
            host_max_wall_gap = max_wall_gap[:batch_size].cpu().tolist()
            host_max_box_y = max_box_y[:batch_size].cpu().tolist()
            host_min_theta = min_theta[:batch_size].cpu().tolist()
            host_max_wrist_force = max_wrist_force[:batch_size].cpu().tolist()
            for local_index in range(batch_size):
                length = int(host_length[local_index])
                row = {
                    "episode": episode_offset + local_index,
                    "return": float(host_return[local_index]),
                    "length": length,
                    "success": bool(host_success[local_index]),
                    "strict_success": bool(host_strict_success[local_index]),
                    "invalid_physics": bool(host_invalid[local_index]),
                    "completed": bool(host_completed[local_index]),
                    **{
                        key: float(values[local_index]) / max(1, length)
                        for key, values in host_components.items()
                    },
                    **{
                        f"final_{key}": float(values[local_index])
                        for key, values in host_final_metrics.items()
                    },
                    "max_wrist_force_n": float(host_max_wrist_force[local_index]),
                }
                if is_wall_pivot:
                    row.update(
                        {
                            "max_wall_pivot_gap_m": float(
                                host_max_wall_gap[local_index]
                            ),
                            "max_box_y_m": float(host_max_box_y[local_index]),
                            "min_theta_rad": float(host_min_theta[local_index]),
                            "strict_connector_applicable": False,
                        }
                    )
                    row["failure_reason"] = _wall_pivot_failure_reason(
                        success=row["success"],
                        final_theta_rad=row["final_theta_rad"],
                        final_wall_gap_m=row["final_wall_gap_m"],
                        final_box_y_m=row["final_box_y_m"],
                        invalid_physics=row["invalid_physics"],
                    )
                else:
                    row["max_peg_socket_penetration_m"] = float(
                        host_max_penetration[local_index]
                    )
                    row["failure_reason"] = _failure_reason(
                        legacy_success=row["success"],
                        strict_success=row["strict_success"],
                        final_root_xy_m=row["final_root_xy_m"],
                        final_root_z_m=row["final_root_z_m"],
                        final_yaw_error_rad=row["final_yaw_error_rad"],
                        phase_tolerance_rad=phase_tolerance_rad,
                        max_penetration_m=row["max_peg_socket_penetration_m"],
                        invalid_physics=row["invalid_physics"],
                    )
                rows.append(row)
            episode_offset += batch_size
            batch_index += 1
            error_console.print(
                "[gpu-eval] "
                f"checkpoint_step={checkpoint_step} "
                f"episodes={episode_offset}/{episodes} batches={batch_index}"
            )
        if is_wall_pivot:
            task_metadata = {
                "strict_connector_applicable": False,
                "wall_pivot_success_angle_deg": 5.0,
                "box_half_size_m": list(
                    params["environment"].get("box_half_size", [])
                ),
                "initial_box_angle_range_deg": params["environment"].get(
                    "initial_box_angle_range_deg"
                ),
                "initial_box_yaw_range_deg": params["environment"].get(
                    "initial_box_yaw_range_deg"
                ),
                "initial_box_wall_gap_range_m": params["environment"].get(
                    "initial_box_wall_gap_range"
                ),
            }
        else:
            connector_applicable = bool(
                environment.forcebench_state.connector_diagnostics_applicable
            )
            insertion_depth_m = float(environment.forcebench_state.insertion_depth_m)
            reward_cfg = environment.forcebench_state.cfg["reward"]["tacinsert"]
            milestone_thresholds_m = {
                name: insertion_depth_m * float(reward_cfg[f"{name}_fraction"])
                for name in ("engage_half", "engage", "success")
            }
            task_metadata = {
                "strict_connector_applicable": connector_applicable,
                "insertion_depth_m": insertion_depth_m,
                "engage_half_root_z_threshold_m": (
                    milestone_thresholds_m["engage_half"]
                ),
                "engage_root_z_threshold_m": milestone_thresholds_m["engage"],
                "success_root_z_threshold_m": milestone_thresholds_m["success"],
                "phase_tolerance_deg": phase_tolerance_deg,
                "strict_penetration_threshold_m": (
                    CONNECTOR_STRICT_PENETRATION_THRESHOLD_M
                ),
            }
    finally:
        env.close()

    elapsed = time.perf_counter() - start_time
    episode_summary = (
        _wall_pivot_episode_summary(rows)
        if is_wall_pivot
        else _insertion_episode_summary(rows)
    )
    summary = {
        "backend": "mjlab_gpu",
        "task_id": task_name,
        "checkpoint": str(checkpoint),
        "checkpoint_timesteps": checkpoint_step,
        "device": str(torch_device),
        "num_envs": vector_width,
        "seed": int(seed),
        "max_steps": int(max_steps),
        "asset_id": params["environment"].get("asset_id"),
        **task_metadata,
        "elapsed_seconds": elapsed,
        "simulated_steps_per_second": (
            sum(row["length"] for row in rows) / elapsed if elapsed > 0.0 else 0.0
        ),
        **episode_summary,
        **_reward_component_summary(rows, reward_component_keys),
    }
    summary["failure_reason_counts"] = {
        reason: sum(row["failure_reason"] == reason for row in rows)
        for reason in sorted({row["failure_reason"] for row in rows})
    }
    with (output_dir / "episode_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def evaluate_from_config(config: dict[str, Any]) -> dict[str, Any]:
    run = config["run"]
    options = config["evaluation"]
    if not run["dir"]:
        raise ValueError("run.dir must point to an MJLab training run")
    run_dir = Path(str(run["dir"])).expanduser().resolve()
    checkpoint = _resolve_checkpoint(
        run_dir,
        None if run["checkpoint"] is None else str(run["checkpoint"]),
    )
    params = _load_training_params(run_dir)
    checkpoint_step = _checkpoint_step(checkpoint, params)
    output_dir = (
        Path(str(run["output_dir"])).expanduser().resolve()
        if run["output_dir"]
        else run_dir / "gpu_eval" / f"step_{checkpoint_step:09d}"
    )
    return evaluate_checkpoint(
        run_dir=run_dir,
        checkpoint=checkpoint,
        output_dir=output_dir,
        episodes=int(options["episodes"]),
        num_envs=EVAL_NUM_ENVS,
        max_steps=TASK_EPISODE_STEPS,
        seed=EVAL_SEED,
        device=EVAL_DEVICE,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate an MJLab checkpoint without Hydra composition."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=TRAIN_EVAL_EPISODES)
    args = parser.parse_args(argv)
    evaluate_from_config(
        {
            "run": {
                "dir": str(args.run_dir),
                "checkpoint": str(args.checkpoint),
                "output_dir": str(args.output_dir),
            },
            "evaluation": {"episodes": int(args.episodes)},
        }
    )


if __name__ == "__main__":
    main()
