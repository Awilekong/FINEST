from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import mujoco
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
from envs.rl.mjlab.env import (
    INVALID_REASON_METRIC_KEYS,
    REWARD_COMPONENT_KEYS,
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)
from envs.rl.mjlab.inference import MjlabInferencePolicy
from envs.rl.mjlab.layout import (
    checkpoints_dir,
    latest_checkpoint,
    run_dir_from_checkpoint,
)
from envs.rl.mjlab.state import (
    CONNECTOR_STRICT_PENETRATION_THRESHOLD_M,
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
EPISODE_PHYSICS_DIAGNOSTIC_DTYPES = {
    "episode_steps": torch.int64,
    "ever_success": torch.bool,
    "ever_strict_success": torch.bool,
    "first_success_step": torch.int64,
    "first_strict_success_step": torch.int64,
    "qacc_at_first_success": torch.float32,
    "max_qacc_until_first_success": torch.float32,
    "max_qacc_after_success": torch.float32,
    "post_success_steps": torch.int64,
    "post_success_downward_steps": torch.int64,
    "min_root_z_after_success_m": torch.float32,
    "max_force_after_success_n": torch.float32,
    "max_penetration_after_success_m": torch.float32,
    "max_active_contacts": torch.int64,
    "max_nefc": torch.int64,
    "overflow_or": torch.int64,
    "max_solver_iterations": torch.int64,
    "terminal_qacc": torch.float32,
    "terminal_action_z": torch.float32,
    "terminal_root_z_m": torch.float32,
    "terminal_success_before_step": torch.bool,
    "terminal_new_success_this_step": torch.bool,
    "contact_capacity_per_world": torch.int64,
    "constraint_capacity_per_world": torch.int64,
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


def _episode_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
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


def _reward_component_summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    total_steps = max(1, sum(int(row["length"]) for row in rows))
    return {
        f"{key}_mean": (
            sum(float(row[key]) * int(row["length"]) for row in rows) / total_steps
        )
        for key in REWARD_COMPONENT_KEYS
    }


def _accumulate_reward_components(
    totals: dict[str, torch.Tensor],
    components: dict[str, torch.Tensor],
    active: torch.Tensor,
) -> None:
    for key, total in totals.items():
        component = components.get(key)
        if component is not None:
            total[active] += component[active].to(torch.float64)


def _recordable_dones(
    active: torch.Tensor,
    dones: torch.Tensor,
    terminal_invalid: torch.Tensor,
    *,
    synchronized_resets: bool = True,
) -> torch.Tensor:
    recordable = active & dones
    if synchronized_resets and bool(terminal_invalid.any()):
        recordable &= terminal_invalid
    return recordable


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
    if int(episodes) <= 0:
        raise ValueError("episodes must be positive")
    if int(num_envs) <= 0:
        raise ValueError("num_envs must be positive")
    params = _load_training_params(run_dir)
    synchronized_resets = (
        params["environment"].get("reset_mode", "synchronized") != "independent"
    )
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
    configure_torch_backends(allow_tf32=False)

    vector_width = min(int(episodes), int(num_envs))
    env_cfg = make_single_arm_insert_env_cfg(
        task_config(params),
        num_envs=vector_width,
        seed=int(seed),
    )
    environment = ForceBenchManagerBasedRlEnv(cfg=env_cfg, device=str(torch_device))
    state = environment.forcebench_state
    fixture_geom_mask = torch.zeros(
        state.model.ngeom, device=torch_device, dtype=torch.bool
    )
    for name in state.asset_names.get("socket_fixture_geoms", ()):
        fixture_geom_mask[state._id(mujoco.mjtObj.mjOBJ_GEOM, str(name))] = True
    profile_geom_mask = torch.zeros_like(fixture_geom_mask)
    if state.asset is not None:
        for name in state.asset.socket_profile_geoms:
            profile_geom_mask[state._id(mujoco.mjtObj.mjOBJ_GEOM, name)] = True
    # The built-in round insertion model has no generated-asset metadata and
    # no yaw constraint. It is also the regular_insert release default.
    phase_tolerance_deg = state.asset.phase_tolerance_deg if state.asset else None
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
            finished = torch.zeros(
                vector_width, device=torch_device, dtype=torch.bool
            )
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
            episode_invalid_reason = torch.zeros(
                vector_width, device=torch_device, dtype=torch.long
            )
            recorded = torch.zeros_like(episode_success)
            max_penetration = torch.zeros(
                vector_width, device=torch_device, dtype=torch.float32
            )
            max_wrist_force = torch.zeros_like(max_penetration)
            max_peg_qacc = torch.zeros_like(max_penetration)
            contact_steps = torch.zeros_like(episode_length)
            contact_totals = torch.zeros_like(max_penetration)
            max_contacts = torch.zeros_like(max_penetration)
            peg_fixture_contact_totals = torch.zeros_like(max_penetration)
            max_peg_fixture_contacts = torch.zeros_like(max_penetration)
            peg_profile_contact_totals = torch.zeros_like(max_penetration)
            max_peg_profile_contacts = torch.zeros_like(max_penetration)
            final_metrics = {
                key: torch.zeros_like(max_penetration)
                for key in (
                    "root_xy_m",
                    "root_z_m",
                    "tip_xy_m",
                    "tip_z_m",
                    "yaw_error_rad",
                    "penetration_m",
                    "peg_tilt_deg",
                    "wrist_force_n",
                )
            }
            episode_components = {
                key: torch.zeros(
                    vector_width,
                    device=torch_device,
                    dtype=torch.float64,
                )
                for key in REWARD_COMPONENT_KEYS
            }
            episode_physics_diagnostics = {
                key: torch.zeros(
                    vector_width,
                    device=torch_device,
                    dtype=dtype,
                )
                for key, dtype in EPISODE_PHYSICS_DIAGNOSTIC_DTYPES.items()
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
                _accumulate_reward_components(
                    episode_components,
                    environment.forcebench_state.reward_components,
                    active,
                )

                step_success = environment.forcebench_state.success().clone()
                step_strict_success = (
                    environment.forcebench_state.strict_success().clone()
                )
                step_invalid = environment.forcebench_state.invalid_physics().clone()
                step_invalid_reason = state.invalid_reason_code.clone()
                step_peg_qacc = (
                    state.data.qacc[
                        :, state.peg_qvel_adr : state.peg_qvel_adr + 6
                    ]
                    .abs()
                    .amax(dim=-1)
                )
                active_contacts = int(state.data.nacon[0].item())
                step_contacts = torch.zeros(
                    vector_width, device=torch_device, dtype=torch.float32
                )
                step_peg_fixture_contacts = torch.zeros_like(step_contacts)
                step_peg_profile_contacts = torch.zeros_like(step_contacts)
                if active_contacts:
                    contact_worlds = state.data.contact.worldid[:active_contacts].long()
                    contact_geoms = state.data.contact.geom[:active_contacts].long()
                    step_contacts = torch.bincount(
                        contact_worlds, minlength=vector_width
                    ).to(torch.float32)
                    geom0 = contact_geoms[:, 0]
                    geom1 = contact_geoms[:, 1]
                    peg0 = state._peg_geom_mask[geom0]
                    peg1 = state._peg_geom_mask[geom1]
                    fixture_pair = (
                        (peg0 & fixture_geom_mask[geom1])
                        | (peg1 & fixture_geom_mask[geom0])
                    )
                    profile_pair = (
                        (peg0 & profile_geom_mask[geom1])
                        | (peg1 & profile_geom_mask[geom0])
                    )
                    if bool(fixture_pair.any()):
                        step_peg_fixture_contacts = torch.bincount(
                            contact_worlds[fixture_pair], minlength=vector_width
                        ).to(torch.float32)
                    if bool(profile_pair.any()):
                        step_peg_profile_contacts = torch.bincount(
                            contact_worlds[profile_pair], minlength=vector_width
                        ).to(torch.float32)
                root_xy, root_z = environment.forcebench_state.root_to_socket_metrics()
                tip_xy, tip_z = environment.forcebench_state.tip_to_socket_metrics()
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
                terminal_invalid_mask = torch.zeros_like(step_invalid)
                if terminal_ids is not None:
                    terminal_ids = terminal_ids.to(torch_device, dtype=torch.long)
                    step_success[terminal_ids] = extras["terminal_success"].to(
                        torch_device, dtype=torch.bool
                    )
                    step_strict_success[terminal_ids] = extras[
                        "terminal_strict_success"
                    ].to(torch_device, dtype=torch.bool)
                    step_invalid[terminal_ids] = extras["terminal_invalid_physics"].to(
                        torch_device, dtype=torch.bool
                    )
                    step_invalid_reason[terminal_ids] = extras[
                        "terminal_invalid_reason_code"
                    ].to(torch_device, dtype=torch.long)
                    terminal_invalid_mask[terminal_ids] = extras[
                        "terminal_invalid_physics"
                    ].to(torch_device, dtype=torch.bool)
                    for key, terminal_key in TERMINAL_DIAGNOSTIC_KEYS.items():
                        step_metrics[key][terminal_ids] = extras[terminal_key].to(
                            torch_device
                        )
                    terminal_physics = extras.get(
                        "terminal_episode_physics_diagnostics", {}
                    )
                    for key, values in terminal_physics.items():
                        if key in episode_physics_diagnostics:
                            episode_physics_diagnostics[key][terminal_ids] = (
                                values.to(
                                    torch_device,
                                    dtype=EPISODE_PHYSICS_DIAGNOSTIC_DTYPES[key],
                                )
                            )
                episode_success |= active & step_success
                episode_strict_success |= active & step_strict_success
                invalid_physics |= active & step_invalid
                episode_invalid_reason = torch.where(
                    active & (step_invalid_reason != 0),
                    step_invalid_reason,
                    episode_invalid_reason,
                )
                max_peg_qacc = torch.maximum(
                    max_peg_qacc,
                    torch.where(active, step_peg_qacc, max_peg_qacc),
                )
                contact_steps[active] += 1
                contact_totals[active] += step_contacts[active]
                max_contacts = torch.maximum(
                    max_contacts,
                    torch.where(active, step_contacts, max_contacts),
                )
                peg_fixture_contact_totals[active] += step_peg_fixture_contacts[active]
                max_peg_fixture_contacts = torch.maximum(
                    max_peg_fixture_contacts,
                    torch.where(
                        active,
                        step_peg_fixture_contacts,
                        max_peg_fixture_contacts,
                    ),
                )
                peg_profile_contact_totals[active] += step_peg_profile_contacts[active]
                max_peg_profile_contacts = torch.maximum(
                    max_peg_profile_contacts,
                    torch.where(
                        active,
                        step_peg_profile_contacts,
                        max_peg_profile_contacts,
                    ),
                )
                # An emergency reset terminates every vectorized peer. Only
                # the truly invalid worlds are completed episodes; retry the
                # healthy censored peers in the next batch.
                done_to_record = _recordable_dones(
                    active,
                    dones,
                    terminal_invalid_mask,
                    synchronized_resets=synchronized_resets,
                )
                recorded |= done_to_record
                max_penetration = torch.maximum(
                    max_penetration,
                    torch.where(active, step_metrics["penetration_m"], max_penetration),
                )
                max_wrist_force = torch.maximum(
                    max_wrist_force,
                    torch.where(active, step_metrics["wrist_force_n"], max_wrist_force),
                )
                for key, value in step_metrics.items():
                    final_metrics[key][active] = value[active]
                finished |= active & dones
                episode_start = dones

            completed = recorded
            accepted_indices = (
                completed.nonzero(as_tuple=False).squeeze(-1).cpu().tolist()
            )[:batch_size]
            if not accepted_indices:
                raise RuntimeError("GPU evaluation batch produced no completed episodes")
            host_return = episode_return.cpu().tolist()
            host_length = episode_length.cpu().tolist()
            host_success = episode_success.cpu().tolist()
            host_strict_success = episode_strict_success.cpu().tolist()
            host_invalid = invalid_physics.cpu().tolist()
            host_invalid_reason = episode_invalid_reason.cpu().tolist()
            host_completed = completed.cpu().tolist()
            host_components = {
                key: values.cpu().tolist()
                for key, values in episode_components.items()
            }
            host_episode_physics = {
                key: values.cpu().tolist()
                for key, values in episode_physics_diagnostics.items()
            }
            host_final_metrics = {
                key: values.cpu().tolist()
                for key, values in final_metrics.items()
            }
            host_max_penetration = max_penetration.cpu().tolist()
            host_max_wrist_force = max_wrist_force.cpu().tolist()
            host_max_peg_qacc = max_peg_qacc.cpu().tolist()
            host_contact_steps = contact_steps.cpu().tolist()
            host_contact_totals = contact_totals.cpu().tolist()
            host_max_contacts = max_contacts.cpu().tolist()
            host_peg_fixture_contact_totals = (
                peg_fixture_contact_totals.cpu().tolist()
            )
            host_max_peg_fixture_contacts = max_peg_fixture_contacts.cpu().tolist()
            host_peg_profile_contact_totals = (
                peg_profile_contact_totals.cpu().tolist()
            )
            host_max_peg_profile_contacts = max_peg_profile_contacts.cpu().tolist()
            for accepted_offset, local_index in enumerate(accepted_indices):
                length = int(host_length[local_index])
                row = {
                    "episode": episode_offset + accepted_offset,
                    "return": float(host_return[local_index]),
                    "length": length,
                    "success": bool(host_success[local_index]),
                    "strict_success": bool(host_strict_success[local_index]),
                    "invalid_physics": bool(host_invalid[local_index]),
                    "invalid_reason_code": int(host_invalid_reason[local_index]),
                    "invalid_reason": (
                        INVALID_REASON_METRIC_KEYS[
                            int(host_invalid_reason[local_index]) - 1
                        ]
                        if int(host_invalid_reason[local_index]) > 0
                        else "none"
                    ),
                    "completed": bool(host_completed[local_index]),
                    **{
                        key: float(values[local_index]) / max(1, length)
                        for key, values in host_components.items()
                    },
                    **{
                        f"final_{key}": float(values[local_index])
                        for key, values in host_final_metrics.items()
                    },
                    "max_peg_socket_penetration_m": float(
                        host_max_penetration[local_index]
                    ),
                    "max_wrist_force_n": float(host_max_wrist_force[local_index]),
                    "max_peg_qacc": float(host_max_peg_qacc[local_index]),
                    "mean_active_contacts": float(
                        host_contact_totals[local_index]
                    )
                    / max(1, int(host_contact_steps[local_index])),
                    "max_active_contacts": int(host_max_contacts[local_index]),
                    "mean_peg_fixture_contacts": float(
                        host_peg_fixture_contact_totals[local_index]
                    )
                    / max(1, int(host_contact_steps[local_index])),
                    "max_peg_fixture_contacts": int(
                        host_max_peg_fixture_contacts[local_index]
                    ),
                    "mean_peg_profile_contacts": float(
                        host_peg_profile_contact_totals[local_index]
                    )
                    / max(1, int(host_contact_steps[local_index])),
                    "max_peg_profile_contacts": int(
                        host_max_peg_profile_contacts[local_index]
                    ),
                    **{
                        f"physics_{key}": values[local_index]
                        for key, values in host_episode_physics.items()
                    },
                }
                row["physics_invalid_after_prior_success"] = bool(
                    row["invalid_physics"]
                    and row["physics_terminal_success_before_step"]
                )
                row["physics_same_step_success_invalid_qacc"] = bool(
                    row["invalid_reason_code"] == 4
                    and row["physics_terminal_new_success_this_step"]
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
            episode_offset += len(accepted_indices)
            batch_index += 1
            error_console.print(
                "[gpu-eval] "
                f"checkpoint_step={checkpoint_step} "
                f"episodes={episode_offset}/{episodes} batches={batch_index}"
            )
        connector_applicable = bool(
            environment.forcebench_state.connector_diagnostics_applicable
        )
        insertion_depth_m = float(environment.forcebench_state.insertion_depth_m)
        reward_cfg = environment.forcebench_state.cfg["reward"]["tacinsert"]
        milestone_thresholds_m = {
            name: insertion_depth_m * float(reward_cfg[f"{name}_fraction"])
            for name in ("engage_half", "engage", "success")
        }
    finally:
        env.close()

    elapsed = time.perf_counter() - start_time
    summary = {
        "backend": "mjlab_gpu",
        "checkpoint": str(checkpoint),
        "checkpoint_timesteps": checkpoint_step,
        "device": str(torch_device),
        "num_envs": vector_width,
        "seed": int(seed),
        "max_steps": int(max_steps),
        "asset_id": params["environment"].get("asset_id"),
        "strict_connector_applicable": connector_applicable,
        "insertion_depth_m": insertion_depth_m,
        "engage_half_root_z_threshold_m": milestone_thresholds_m["engage_half"],
        "engage_root_z_threshold_m": milestone_thresholds_m["engage"],
        "success_root_z_threshold_m": milestone_thresholds_m["success"],
        "phase_tolerance_deg": phase_tolerance_deg,
        "strict_penetration_threshold_m": CONNECTOR_STRICT_PENETRATION_THRESHOLD_M,
        "elapsed_seconds": elapsed,
        "simulated_steps_per_second": (
            sum(row["length"] for row in rows) / elapsed if elapsed > 0.0 else 0.0
        ),
        **_episode_summary(rows),
        **_reward_component_summary(rows),
    }
    summary.update(
        {
            "invalid_reason_counts": {
                reason: sum(row["invalid_reason"] == reason for row in rows)
                for reason in sorted({row["invalid_reason"] for row in rows})
            },
            "max_peg_qacc": max(row["max_peg_qacc"] for row in rows),
            "mean_active_contacts": sum(
                row["mean_active_contacts"] * row["length"] for row in rows
            )
            / max(1, sum(row["length"] for row in rows)),
            "max_active_contacts": max(row["max_active_contacts"] for row in rows),
            "mean_peg_fixture_contacts": sum(
                row["mean_peg_fixture_contacts"] * row["length"] for row in rows
            )
            / max(1, sum(row["length"] for row in rows)),
            "max_peg_fixture_contacts": max(
                row["max_peg_fixture_contacts"] for row in rows
            ),
            "mean_peg_profile_contacts": sum(
                row["mean_peg_profile_contacts"] * row["length"] for row in rows
            )
            / max(1, sum(row["length"] for row in rows)),
            "max_peg_profile_contacts": max(
                row["max_peg_profile_contacts"] for row in rows
            ),
        }
    )
    summary["failure_reason_counts"] = {
        reason: sum(row["failure_reason"] == reason for row in rows)
        for reason in sorted({row["failure_reason"] for row in rows})
    }
    summary["valid_successes"] = sum(
        bool(row["success"]) and not bool(row["invalid_physics"])
        for row in rows
    )
    summary["valid_success_rate"] = summary["valid_successes"] / len(rows)
    summary["valid_strict_successes"] = sum(
        bool(row["strict_success"]) and not bool(row["invalid_physics"])
        for row in rows
    )
    summary["valid_strict_success_rate"] = (
        summary["valid_strict_successes"] / len(rows)
    )
    physics_diagnostics_enabled = bool(
        params["environment"].get("physics_diagnostics_enabled", False)
    )
    summary["physics_diagnostics_enabled"] = physics_diagnostics_enabled
    if physics_diagnostics_enabled:
        summary.update(
            {
                "physics_ever_success_episodes": sum(
                    bool(row["physics_ever_success"]) for row in rows
                ),
                "physics_ever_strict_success_episodes": sum(
                    bool(row["physics_ever_strict_success"]) for row in rows
                ),
                "physics_invalid_after_prior_success_episodes": sum(
                    bool(row["physics_invalid_after_prior_success"])
                    for row in rows
                ),
                "physics_same_step_success_invalid_qacc_episodes": sum(
                    bool(row["physics_same_step_success_invalid_qacc"])
                    for row in rows
                ),
                "physics_max_nefc": max(
                    int(row["physics_max_nefc"]) for row in rows
                ),
                "physics_max_solver_iterations": max(
                    int(row["physics_max_solver_iterations"])
                    for row in rows
                ),
                "physics_overflow_episodes": sum(
                    int(row["physics_overflow_or"]) != 0 for row in rows
                ),
                "physics_overflow_or": 0,
                "physics_contact_capacity_per_world": int(
                    rows[0]["physics_contact_capacity_per_world"]
                ),
                "physics_constraint_capacity_per_world": int(
                    rows[0]["physics_constraint_capacity_per_world"]
                ),
                "physics_max_terminal_qacc": max(
                    float(row["physics_terminal_qacc"]) for row in rows
                ),
            }
        )
        overflow_or = 0
        for row in rows:
            overflow_or |= int(row["physics_overflow_or"])
        summary["physics_overflow_or"] = overflow_or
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
    requested = config.get("environment")
    if requested is not None and requested.get("robot_id", "panda") != params["environment"].get("robot_id", "panda"):
        raise ValueError("Evaluation robot_id does not match checkpoint robot")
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
        num_envs=int(options.get("num_envs", EVAL_NUM_ENVS)),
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
    parser.add_argument("--num-envs", type=int, default=EVAL_NUM_ENVS)
    args = parser.parse_args(argv)
    evaluate_from_config(
        {
            "run": {
                "dir": str(args.run_dir),
                "checkpoint": str(args.checkpoint),
                "output_dir": str(args.output_dir),
            },
            "evaluation": {
                "episodes": int(args.episodes),
                "num_envs": int(args.num_envs),
            },
        }
    )


if __name__ == "__main__":
    main()
