#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402

from benchmark.console import console  # noqa: E402
from finest_runtime import output_root  # noqa: E402
from envs.bimanual_assembly import (  # noqa: E402
    PandaBimanualAssemblyGymEnv,
    PandaSingleAssemblyGymEnv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test an FINEST generated asset in the Panda env.")
    parser.add_argument(
        "--asset-id",
        default="square_clearance_1mm_rect_fixture_rlscale1p5_v2",
    )
    parser.add_argument("--mode", choices=("single", "bimanual"), default="single")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--camera", default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output PNG path. Defaults to FINEST's output root under generated_insert_assets/<asset_id>/.",
    )
    return parser.parse_args()


def render_top_focus(env) -> np.ndarray:
    renderer = mujoco.Renderer(env.model, height=640, width=640)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE

    peg_pos = env.data.xpos[env._peg_body_id]
    socket_pos = env.data.xpos[env._socket_body_id]
    lookat = (peg_pos + socket_pos) / 2.0
    lookat[2] = max(float(peg_pos[2]), float(socket_pos[2]))
    camera.lookat[:] = lookat
    camera.distance = max(0.55, float(np.linalg.norm((peg_pos - socket_pos)[:2])) * 1.7)
    camera.azimuth = 90.0
    camera.elevation = -90.0

    try:
        renderer.update_scene(env.data, camera=camera)
        return renderer.render()
    finally:
        renderer.close()


def main() -> None:
    args = parse_args()
    camera = args.camera or ("front" if args.mode == "single" else "ego")
    render_focus_top = camera == "top_focus"
    env_camera = "front" if render_focus_top else camera
    env_cls = PandaSingleAssemblyGymEnv if args.mode == "single" else PandaBimanualAssemblyGymEnv
    env = env_cls(
        asset_id=args.asset_id,
        render_mode="rgb_array",
        image_obs=True,
        randomize=False,
        camera_keys=(env_camera,),
    )

    try:
        obs, info = env.reset()
        action = (
            {
                "right": np.zeros(8, dtype=np.float32),
                "left": np.zeros(8, dtype=np.float32),
            }
            if args.mode == "bimanual"
            else np.zeros(env.action_space.shape, dtype=np.float32)
        )
        last_info = info
        for _ in range(args.steps):
            obs, reward, terminated, truncated, last_info = env.step(action)
            if terminated or truncated:
                break

        frame = render_top_focus(env) if render_focus_top else obs["images"][camera]
        out = args.out or (
            output_root()
            / "generated_insert_assets"
            / args.asset_id
            / f"env_{args.mode}_{camera}.png"
        )
        if not out.is_absolute():
            out = REPO_ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(out, frame)
        console.print(f"asset_id: {args.asset_id}")
        console.print(f"mode: {args.mode}")
        console.print(f"camera: {camera}")
        console.print(f"obs_state_keys: {sorted(obs['state'])}")
        console.print(f"image_shape: {frame.shape}")
        console.print(f"last_info: {last_info}")
        try:
            display_path = out.relative_to(REPO_ROOT)
        except ValueError:
            display_path = out
        console.print(f"saved: {display_path}", style="success")
    finally:
        env.close()


if __name__ == "__main__":
    main()
