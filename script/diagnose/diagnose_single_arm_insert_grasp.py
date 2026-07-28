import argparse
import csv
import os
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from benchmark.console import console
from envs.rl.sb3.train import _resolve_held_peg_mass
from envs.tasks import BackendId, create_cpu_environment, resolve_task_for_asset


DEFAULT_ASSETS = (
    "",
    "circle_clearance_1mm_rect_fixture_rlscale1p5_v2",
    "square_clearance_1mm_rect_fixture_rlscale1p5_v2",
    "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
    "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
)

METRIC_KEYS = (
    "reward",
    "keypoint_dist",
    "tip_to_socket_xy",
    "tip_to_socket_z",
    "root_to_socket_xy",
    "root_to_socket_z",
    "peg_tilt_deg",
    "pinch_to_grasp_dist",
    "finger_peg_max_penetration",
    "hand_socket_max_penetration",
    "peg_socket_max_penetration",
    "peg_table_max_penetration",
    "peg_qacc_max",
    "contact_count",
    "held_peg_mass",
    "held_peg_mass_scale",
    "gripper_hold_width",
    "rl_peg_grip_width",
    "rl_pregrasp_width",
    "rl_initial_hand_z",
)


def _default_output_dir() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("docs") / "reports" / "single_arm_grasp_diagnostics" / stamp


def _asset_label(asset_id: str | None) -> str:
    return asset_id or "default_round"


def _make_env(args: argparse.Namespace, asset_id: str | None):
    held_peg_mass, _ = _resolve_held_peg_mass(args.held_peg_mass, asset_id)
    return create_cpu_environment(
        resolve_task_for_asset(asset_id, BackendId.CPU_SB3),
        policy_mode=True,
        render_mode=None,
        seed=args.seed,
        controller_mode=args.controller_mode,
        controller_preset=args.controller_preset,
        gripper_hold_width=args.gripper_hold_width,
        gripper_stiffness=args.gripper_stiffness,
        gripper_damping=args.gripper_damping,
        gripper_force_limit=args.gripper_force_limit,
        physics_profile=args.physics_profile,
        safety_profile=args.safety_profile,
        reset_profile=args.reset_profile,
        reward_profile=args.reward_profile,
        action_profile=args.action_profile,
        state_profile=args.state_profile,
        grasp_profile=args.grasp_profile,
        held_peg_mass=held_peg_mass,
        asset_id=asset_id,
    )


def _row_from_info(
    asset_id: str | None, seed: int, phase: str, step: int, info: dict[str, Any]
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "asset_id": _asset_label(asset_id),
        "seed": seed,
        "phase": phase,
        "step": step,
        "succeed": bool(info.get("succeed", False)),
        "is_success": bool(info.get("is_success", info.get("succeed", False))),
        "invalid_physics": bool(info.get("invalid_physics", False)),
        "invalid_physics_reason": info.get("invalid_physics_reason", ""),
    }
    for key in METRIC_KEYS:
        value = info.get(key, np.nan)
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        row[key] = value
    return row


def _summary_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    groups = sorted({(row["asset_id"], row["phase"]) for row in rows})
    for asset_id, phase in groups:
        group = [
            row for row in rows if row["asset_id"] == asset_id and row["phase"] == phase
        ]
        summary: dict[str, Any] = {
            "asset_id": asset_id,
            "phase": phase,
            "n": len(group),
            "success_rate": sum(bool(row["is_success"]) for row in group)
            / max(1, len(group)),
            "invalid_rate": sum(bool(row["invalid_physics"]) for row in group)
            / max(1, len(group)),
            "invalid_reasons": ";".join(
                sorted(
                    {
                        str(row["invalid_physics_reason"])
                        for row in group
                        if row["invalid_physics_reason"]
                    }
                )
            ),
        }
        for key in METRIC_KEYS:
            values = [float(row[key]) for row in group if np.isfinite(float(row[key]))]
            summary[f"{key}_mean"] = statistics.mean(values) if values else np.nan
            summary[f"{key}_max"] = max(values) if values else np.nan
        summaries.append(summary)
    return summaries


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_diagnostics(args: argparse.Namespace) -> Path:
    asset_ids = tuple(args.asset_id) if args.asset_id else DEFAULT_ASSETS
    output_dir = args.output_dir or _default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for raw_asset_id in asset_ids:
        asset_id = raw_asset_id or None
        env = _make_env(args, asset_id)
        try:
            for offset in range(args.num_seeds):
                seed = args.seed + offset
                _, reset_info = env.reset(seed=seed)
                reset_reward = (
                    float(env._compute_reward())
                    if hasattr(env, "_compute_reward")
                    else np.nan
                )
                reset_success = (
                    bool(env._compute_success_metrics())
                    if hasattr(env, "_compute_success_metrics")
                    else False
                )
                reset_reason = (
                    env._invalid_physics_reason(
                        env._compute_observation(), reset_reward
                    )
                    if hasattr(env, "_invalid_physics_reason")
                    else ""
                )
                reset_metrics = (
                    env._compute_info(reset_success, reset_reward, reset_reason)
                    if hasattr(env, "_compute_info")
                    else reset_info
                )
                rows.append(_row_from_info(asset_id, seed, "reset", 0, reset_metrics))

                action = np.zeros(env.action_space.shape, dtype=np.float32)
                info: dict[str, Any] = reset_metrics
                for step in range(1, args.zero_steps + 1):
                    _, _, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        break
                rows.append(_row_from_info(asset_id, seed, "zero_action", step, info))
        finally:
            env.close()

    detail_path = output_dir / "detail.csv"
    summary_path = output_dir / "summary.csv"
    _write_csv(detail_path, rows)
    _write_csv(summary_path, _summary_rows(rows))
    console.print(f"[grasp-diagnostics] detail={detail_path}", style="success")
    console.print(f"[grasp-diagnostics] summary={summary_path}", style="success")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose single-arm InsertJoco generated-asset reset/grasp stability."
    )
    parser.add_argument(
        "--asset-id",
        action="append",
        default=[],
        help="Asset id to diagnose. Use empty string for default round.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--zero-steps", type=int, default=20)
    parser.add_argument("--controller-mode", default="mujoco_opspace")
    parser.add_argument("--controller-preset", default="current")
    parser.add_argument("--gripper-hold-width", type=float, default=0.0)
    parser.add_argument("--gripper-stiffness", type=float, default=7500.0)
    parser.add_argument("--gripper-damping", type=float, default=250.0)
    parser.add_argument("--gripper-force-limit", type=float, default=40.0)
    parser.add_argument("--physics-profile", default="soft_contact")
    parser.add_argument("--safety-profile", default="tail_safe")
    parser.add_argument("--reset-profile", default="current")
    parser.add_argument("--reward-profile", default="current")
    parser.add_argument("--action-profile", default="current")
    parser.add_argument("--state-profile", default="current")
    parser.add_argument("--grasp-profile", default="free")
    parser.add_argument(
        "--held-peg-mass",
        default=0.064125,
        help="Held peg mass in kg, or 'auto' to use the training script's generated-asset-aware mass.",
    )
    args = parser.parse_args()
    run_diagnostics(args)


if __name__ == "__main__":
    main()
