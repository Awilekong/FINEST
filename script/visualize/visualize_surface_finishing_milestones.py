from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mediapy
import numpy as np
import torch

from envs.rl.common.profile import compose_profile
from envs.rl.mjlab.config import resolved_config, task_config
from envs.rl.mjlab.env import (
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config/surface_finishing/mjlab/default/train.yaml"
DEFAULT_OUTPUT = ROOT / "artifacts/task2_surface_finishing"


def _camera(environment: ForceBenchManagerBasedRlEnv, suffix: str) -> str:
    names = [
        environment.sim.mj_model.camera(index).name
        for index in range(environment.sim.mj_model.ncam)
    ]
    matches = [name for name in names if name and name.rsplit("/", 1)[-1] == suffix]
    if len(matches) != 1:
        raise KeyError(f"Expected one camera ending with {suffix!r}; available={names}")
    return str(matches[0])


def _montage(frames: list[np.ndarray]) -> np.ndarray:
    if not frames:
        raise ValueError("Cannot build a montage without frames")
    indices = np.linspace(0, len(frames) - 1, 4).round().astype(int)
    selected = [frames[index] for index in indices]
    return np.concatenate(
        (
            np.concatenate(selected[:2], axis=1),
            np.concatenate(selected[2:], axis=1),
        ),
        axis=0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render reality-grounded Task 2 visual and contact milestones."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=31)
    args = parser.parse_args()

    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    output_dir = (
        args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    _, source = compose_profile(
        config_path,
        overrides=["runtime.num_envs=1"],
        expected_mode="train",
    )
    config = resolved_config(source, mode="train")
    env_cfg = make_single_arm_insert_env_cfg(
        task_config(config), num_envs=1, seed=args.seed
    )
    env_cfg.viewer.width = 640
    env_cfg.viewer.height = 480
    env_cfg.viewer.env_idx = 0
    env_cfg.viewer.max_extra_envs = 0
    environment = ForceBenchManagerBasedRlEnv(
        env_cfg, device=args.device, render_mode="rgb_array"
    )
    try:
        environment.reset()
        overview = _camera(environment, "surface_finish_overview")
        side = _camera(environment, "surface_finish_side")
        front = _camera(environment, "front")
        mediapy.write_image(
            str(output_dir / "asset_ready.png"),
            environment.render_camera(overview),
        )
        mediapy.write_image(
            str(output_dir / "scene_ready.png"),
            environment.render_camera(front),
        )

        state = environment.forcebench_state
        frames: list[np.ndarray] = []
        forces: list[float] = []
        progress_values: list[float] = []
        coverage_values: list[float] = []
        compression_values: list[float] = []
        invalid_seen = False
        max_tilt_deg = 0.0
        for _ in range(480):
            diagnostics = state.task_diagnostics()
            force = float(diagnostics["finish_normal_force_n"][0].item())
            progress = float(diagnostics["finish_progress_fraction"][0].item())
            coverage = float(diagnostics["finish_coverage_fraction"][0].item())
            compression = float(
                diagnostics["finish_pad_compression_m"][0].item()
            )
            contact = bool(state.current_surface_contact[0].item())
            surface_x_axis = state.data.xmat[0, state.socket_body_id, :, 0]
            surface_y_axis = state.data.xmat[0, state.socket_body_id, :, 1]
            local_tip = state._tip_in_surface_frame()[0]
            travel = 0.0 if not contact and force < 3.0 else 0.80
            lateral = float(np.clip(-30.0 * local_tip[1].item(), -0.60, 0.60))
            z_action = float(np.clip(-0.36 * (10.0 - force), -1.0, 0.80))
            action = torch.zeros((1, 6), device=environment.device)
            action[0, 0] = (
                travel * surface_x_axis[0] + lateral * surface_y_axis[0]
            )
            action[0, 1] = (
                travel * surface_x_axis[1] + lateral * surface_y_axis[1]
            )
            action[0, 2] = z_action
            _, _, terminated, truncated, _ = environment.step(action)
            invalid_seen |= bool(terminated[0].item())
            max_tilt_deg = max(
                max_tilt_deg, float(state.peg_tilt_deg()[0].item())
            )
            if bool(terminated[0].item() or truncated[0].item()):
                break
            frames.append(environment.render_camera(side))
            forces.append(force)
            progress_values.append(progress)
            coverage_values.append(coverage)
            compression_values.append(compression)
            if progress >= 0.99 and coverage >= 1.0:
                break

        fps = max(1, round(1.0 / float(environment.step_dt)))
        mediapy.write_video(
            str(output_dir / "physics_contact_sanity.mp4"), frames, fps=fps
        )
        mediapy.write_image(
            str(output_dir / "physics_contact_sanity_keyframes.png"),
            _montage(frames),
        )
        final_diagnostics = state.task_diagnostics()
        final_geometry_success = bool(state.geometry_success()[0].item())
        final_phase_success = bool(state.phase_success()[0].item())
        summary = {
            "task_id": state.cfg["task_id"],
            "asset_id": state.asset_id,
            "real_world_operation": state.task_parameters["real_world_operation"],
            "seed": args.seed,
            "frames": len(frames),
            "fps": fps,
            "max_normal_force_n": max(forces, default=0.0),
            "max_pad_compression_m": max(compression_values, default=0.0),
            "max_tool_tilt_deg": max_tilt_deg,
            "max_contact_tilt_deg": float(
                final_diagnostics["finish_max_contact_tilt_deg"][0].item()
            ),
            "invalid_physics_seen": invalid_seen,
            "final_success": bool(state.success()[0].item()),
            "final_strict_success": bool(state.strict_success()[0].item()),
            "final_geometry_success": final_geometry_success,
            "final_phase_success": final_phase_success,
            "final_yaw_error_deg": float(
                torch.rad2deg(state.symmetry_yaw_error_rad()[0]).item()
            ),
            "final_progress_fraction": progress_values[-1],
            "final_coverage_fraction": coverage_values[-1],
            "final_lateral_error_m": float(
                final_diagnostics["finish_lateral_error_m"][0].item()
            ),
            "final_remaining_distance_m": float(
                final_diagnostics["finish_remaining_distance_m"][0].item()
            ),
            "final_max_normal_force_n": float(
                final_diagnostics["finish_max_normal_force_n"][0].item()
            ),
            "final_valid_contact_steps": float(
                state.valid_contact_steps[0].item()
            ),
            "final_contact_fraction": float(
                final_diagnostics["finish_contact_fraction"][0].item()
            ),
            "final_force_in_band_fraction": float(
                final_diagnostics["finish_force_in_band_fraction"][0].item()
            ),
            "scripted_physics_sanity_only": True,
        }
        with (output_dir / "physics_contact_sanity.json").open(
            "w", encoding="utf-8"
        ) as stream:
            json.dump(summary, stream, indent=2, sort_keys=True)
            stream.write("\n")
        print(json.dumps(summary, indent=2, sort_keys=True))
    finally:
        environment.close()


if __name__ == "__main__":
    main()
