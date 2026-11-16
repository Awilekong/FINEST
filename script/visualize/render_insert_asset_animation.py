#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import imageio
import imageio.v3 as iio
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from benchmark.console import console  # noqa: E402
from finest_runtime import output_root  # noqa: E402

ASSET_ROOT = REPO_ROOT / "assets" / "mujoco" / "finest_assets"
SPEC_PATH = REPO_ROOT / "assets" / "spec" / "asset_spec_rlscale1p5.yaml"
PREVIEW_ROOT = output_root() / "generated_insert_assets"

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a generated FINEST asset insertion animation.")
    parser.add_argument("--asset-id", default="square_clearance_1mm_rect_fixture_rlscale1p5_v2")
    parser.add_argument("--asset-root", type=Path, default=ASSET_ROOT)
    parser.add_argument("--spec", type=Path, default=SPEC_PATH)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--view", choices=("demo", "front", "top"), default="demo")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--gif-out", type=Path, default=None)
    parser.add_argument("--contact-sheet-out", type=Path, default=None)
    parser.add_argument("--no-mp4", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--no-contact-sheet", action="store_true")
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def mm_to_m(value_mm: float, scale: float) -> float:
    return value_mm * 0.001 * scale


def obj_id(model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str) -> int:
    idx = mujoco.mj_name2id(model, obj_type, name)
    if idx < 0:
        raise ValueError(f"Missing MuJoCo object: {name}")
    return idx


def freejoint_qpos_adr(model: mujoco.MjModel, body_name: str) -> int:
    body_id = obj_id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if model.body_jntnum[body_id] != 1:
        raise ValueError(f"Body does not have exactly one joint: {body_name}")
    joint_id = int(model.body_jntadr[body_id])
    if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"Body joint is not freejoint: {body_name}")
    return int(model.jnt_qposadr[joint_id])


def optional_freejoint_qpos_adr(model: mujoco.MjModel, body_name: str) -> int | None:
    body_id = obj_id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if model.body_jntnum[body_id] == 0:
        return None
    return freejoint_qpos_adr(model, body_name)


def set_freejoint(data: mujoco.MjData, adr: int, pos: np.ndarray) -> None:
    data.qpos[adr : adr + 7] = [float(pos[0]), float(pos[1]), float(pos[2]), 1.0, 0.0, 0.0, 0.0]


def smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    return a[None, :] * (1.0 - t[:, None]) + b[None, :] * t[:, None]


def repeat_pos(pos: np.ndarray, n: int) -> np.ndarray:
    return np.repeat(pos[None, :], n, axis=0)


def build_tip_trajectory(
    initial_tip: np.ndarray,
    socket_center_xy: np.ndarray,
    entry_z: float,
    bottom_top_z: float,
    scale: float,
    fps: int,
) -> np.ndarray:
    hover_z = entry_z + mm_to_m(18.0, scale)
    approach_z = entry_z + mm_to_m(3.0, scale)
    final_z = bottom_top_z + mm_to_m(0.15, scale)

    p0 = initial_tip.copy()
    p0[2] = entry_z + mm_to_m(4.0, scale)
    p1 = np.asarray([p0[0], p0[1], hover_z], dtype=np.float64)
    p2 = np.asarray([socket_center_xy[0], socket_center_xy[1], hover_z], dtype=np.float64)
    p3 = np.asarray([socket_center_xy[0], socket_center_xy[1], approach_z], dtype=np.float64)
    p4 = np.asarray([socket_center_xy[0], socket_center_xy[1], final_z], dtype=np.float64)

    n_hold_start = max(6, int(0.35 * fps))
    n_lift = max(12, int(0.8 * fps))
    n_translate = max(18, int(1.25 * fps))
    n_approach = max(12, int(0.7 * fps))
    n_insert = max(24, int(1.4 * fps))
    n_hold_end = max(12, int(0.8 * fps))

    parts = [
        repeat_pos(p0, n_hold_start),
        lerp(p0, p1, smoothstep(np.linspace(0.0, 1.0, n_lift))),
        lerp(p1, p2, smoothstep(np.linspace(0.0, 1.0, n_translate))),
        lerp(p2, p3, smoothstep(np.linspace(0.0, 1.0, n_approach))),
        lerp(p3, p4, smoothstep(np.linspace(0.0, 1.0, n_insert))),
        repeat_pos(p4, n_hold_end),
    ]
    return np.concatenate(parts, axis=0)


def render_frames(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    peg_adr: int,
    socket_body_id: int,
    socket_adr: int | None,
    socket_pos: np.ndarray,
    tip_positions: np.ndarray,
    view: str,
    height: int,
    width: int,
) -> list[np.ndarray]:
    renderer = mujoco.Renderer(model, height=height, width=width)
    scene_option = mujoco.MjvOption()
    scene_option.geomgroup[:] = 0
    scene_option.geomgroup[1] = 1

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    lookat = np.asarray([socket_pos[0] - 0.035, socket_pos[1], socket_pos[2] + 0.14], dtype=np.float64)
    camera.lookat[:] = lookat
    camera.distance = 0.54
    camera.azimuth = 135.0
    camera.elevation = -24.0

    frames: list[np.ndarray] = []
    try:
        for peg_pos in tip_positions:
            data.qpos[:] = model.qpos0
            data.qvel[:] = 0.0
            if socket_adr is None:
                model.body_pos[socket_body_id] = socket_pos
            else:
                set_freejoint(data, socket_adr, socket_pos)
            set_freejoint(data, peg_adr, peg_pos)
            mujoco.mj_forward(model, data)
            if view == "demo":
                renderer.update_scene(data, camera=camera, scene_option=scene_option)
            else:
                renderer.update_scene(data, camera=view, scene_option=scene_option)
            frames.append(renderer.render().copy())
    finally:
        renderer.close()
    return frames


def write_mp4(path: Path, frames: list[np.ndarray], fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(frame)


def write_gif(path: Path, frames: list[np.ndarray], fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    step = max(1, fps // 12)
    gif_frames = frames[::step]
    iio.imwrite(path, gif_frames, duration=1000.0 / max(1, fps // step), loop=0)


def write_contact_sheet(path: Path, frames: list[np.ndarray], title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    picks = np.linspace(0, len(frames) - 1, 6, dtype=int)
    thumbs: list[Image.Image] = []
    for idx in picks:
        img = Image.fromarray(frames[int(idx)]).convert("RGB")
        img.thumbnail((220, 220), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (220, 220), (18, 20, 24))
        tile.paste(img, ((220 - img.width) // 2, (220 - img.height) // 2))
        thumbs.append(tile)

    width = 24 + len(thumbs) * 220 + (len(thumbs) - 1) * 10 + 24
    height = 300
    sheet = Image.new("RGB", (width, height), (34, 37, 42))
    draw = ImageDraw.Draw(sheet)
    try:
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        label_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        title_font = label_font = ImageFont.load_default()
    draw.text((24, 18), title, fill=(235, 238, 242), font=title_font)
    labels = ["start", "lift", "align", "approach", "insert", "hold"]
    for i, tile in enumerate(thumbs):
        x = 24 + i * (220 + 10)
        y = 66
        sheet.paste(tile, (x, y))
        draw.rectangle((x, y, x + 219, y + 219), outline=(72, 79, 88), width=1)
        draw.text((x + 8, y + 226), labels[i], fill=(210, 218, 228), font=label_font)
    sheet.save(path)


def main() -> None:
    args = parse_args()
    asset_root = args.asset_root if args.asset_root.is_absolute() else REPO_ROOT / args.asset_root
    spec_path = args.spec if args.spec.is_absolute() else REPO_ROOT / args.spec
    meta_path = asset_root / args.asset_id / "metadata.yaml"
    metadata = load_yaml(meta_path)
    spec = load_yaml(spec_path)

    scene_path = REPO_ROOT / metadata["preview_scene_path"]
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)

    names = metadata["names"]
    peg_adr = freejoint_qpos_adr(model, names["peg_body"])
    socket_body_id = obj_id(model, mujoco.mjtObj.mjOBJ_BODY, names["socket_body"])
    socket_adr = optional_freejoint_qpos_adr(model, names["socket_body"])
    socket_pos = np.asarray(
        model.qpos0[socket_adr : socket_adr + 3]
        if socket_adr is not None
        else model.body_pos[socket_body_id],
        dtype=np.float64,
    )
    initial_tip = np.asarray(model.qpos0[peg_adr : peg_adr + 3], dtype=np.float64)

    scale = float(metadata["sim_scale"])
    socket_cfg = spec["base_geometry"]["socket"]
    base_plate_thickness_mm = float(
        metadata.get("socket_base_plate_thickness_mm", socket_cfg["base_plate_thickness_mm"])
    )
    socket_wall_height_mm = float(metadata.get("socket_wall_height_mm", socket_cfg["wall_height_mm"]))
    bottom_contact_thickness_mm = float(
        metadata.get("socket_bottom_contact_thickness_mm", socket_cfg["bottom_contact_thickness_mm"])
    )
    entry_z = socket_pos[2] + mm_to_m(
        base_plate_thickness_mm + socket_wall_height_mm,
        scale,
    )
    bottom_top_z = socket_pos[2] + mm_to_m(
        base_plate_thickness_mm + bottom_contact_thickness_mm,
        scale,
    )
    tip_positions = build_tip_trajectory(
        initial_tip=initial_tip,
        socket_center_xy=socket_pos[:2],
        entry_z=entry_z,
        bottom_top_z=bottom_top_z,
        scale=scale,
        fps=args.fps,
    )

    frames = render_frames(
        model=model,
        data=data,
        peg_adr=peg_adr,
        socket_body_id=socket_body_id,
        socket_adr=socket_adr,
        socket_pos=socket_pos,
        tip_positions=tip_positions,
        view=args.view,
        height=args.height,
        width=args.width,
    )

    default_dir = PREVIEW_ROOT / args.asset_id
    out = args.out or (default_dir / f"insertion_{args.view}.mp4")
    if not out.is_absolute():
        out = REPO_ROOT / out
    if not args.no_mp4:
        write_mp4(out, frames, args.fps)

    gif_out = args.gif_out or (default_dir / f"insertion_{args.view}.gif")
    if not args.no_gif:
        if not gif_out.is_absolute():
            gif_out = REPO_ROOT / gif_out
        write_gif(gif_out, frames, args.fps)

    sheet_out = args.contact_sheet_out or (default_dir / f"insertion_{args.view}_contact_sheet.png")
    if not args.no_contact_sheet:
        if not sheet_out.is_absolute():
            sheet_out = REPO_ROOT / sheet_out
        write_contact_sheet(sheet_out, frames, f"{args.asset_id}: insertion {args.view}")

    console.print(f"asset_id: {args.asset_id}")
    console.print(f"frames: {len(frames)}")
    console.print(f"fps: {args.fps}")
    if not args.no_mp4:
        console.print(
            f"mp4: {out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out}",
            style="success",
        )
    if not args.no_gif:
        console.print(
            f"gif: {gif_out.relative_to(REPO_ROOT) if gif_out.is_relative_to(REPO_ROOT) else gif_out}"
        )
    if not args.no_contact_sheet:
        console.print(
            f"contact_sheet: {sheet_out.relative_to(REPO_ROOT)}", style="success"
        )


if __name__ == "__main__":
    main()
