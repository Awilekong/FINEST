#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Any

import imageio.v3 as iio
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path(__file__).resolve().parents[2]
ASSET_ROOT = REPO_ROOT / "assets" / "mujoco" / "insertjoco_assets"

sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MUJOCO_GL", "egl")

from benchmark.console import console  # noqa: E402
from finest_runtime import output_root  # noqa: E402
from envs.bimanual_assembly import (  # noqa: E402
    PandaBimanualAssemblyGymEnv,
    PandaSingleAssemblyGymEnv,
)

DEFAULT_REPORT_DIR = output_root() / "logs" / "insert_asset_env_smoke"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch smoke-test generated InsertJoco assets inside Panda envs.")
    parser.add_argument("--asset-id", action="append", default=[], help="Asset id to test. Can be repeated.")
    parser.add_argument("--asset-list", type=Path, default=None, help="Text file with one asset id per line.")
    parser.add_argument(
        "--asset-glob",
        default="*_rect_fixture_rlscale1p5_v*",
        help="Glob under insertjoco_assets when no list is given.",
    )
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--modes", nargs="+", choices=("single", "bimanual"), default=["single", "bimanual"])
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--save-sample-renders", action="store_true")
    parser.add_argument(
        "--save-per-asset-renders",
        action="store_true",
        help="Save every env render to docs/pics/generated_insert_assets/<asset_id>/env_<mode>_<camera>.png.",
    )
    parser.add_argument("--sample-clearance-token", default="1mm")
    return parser.parse_args()


def load_asset_ids(args: argparse.Namespace) -> list[str]:
    if args.asset_id:
        return sorted(dict.fromkeys(args.asset_id))
    if args.asset_list:
        path = args.asset_list if args.asset_list.is_absolute() else REPO_ROOT / args.asset_list
        values = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
        return sorted(dict.fromkeys(value for value in values if value and not value.startswith("#")))
    return sorted(path.name for path in ASSET_ROOT.glob(args.asset_glob) if path.is_dir())


def zero_action(env: Any, mode: str) -> Any:
    if mode == "bimanual":
        return {
            "right": np.zeros(8, dtype=np.float32),
            "left": np.zeros(8, dtype=np.float32),
        }
    return np.zeros(env.action_space.shape, dtype=np.float32)


def finite_state(obs: dict[str, Any]) -> bool:
    return all(np.all(np.isfinite(np.asarray(value))) for value in obs["state"].values())


def run_one(asset_id: str, mode: str, steps: int) -> tuple[dict[str, Any], np.ndarray | None]:
    env_cls = PandaSingleAssemblyGymEnv if mode == "single" else PandaBimanualAssemblyGymEnv
    camera = "front" if mode == "single" else "ego"
    started = time.time()
    env = None
    sample_frame = None
    try:
        env = env_cls(
            asset_id=asset_id,
            render_mode="rgb_array",
            image_obs=True,
            randomize=False,
            camera_keys=(camera,),
            hz=1000,
        )
        obs, info = env.reset()
        action = zero_action(env, mode)
        last_info = info
        reward = 0.0
        terminated = False
        truncated = False
        for _ in range(steps):
            obs, reward, terminated, truncated, last_info = env.step(action)
            if terminated or truncated:
                break

        frame = obs["images"][camera]
        sample_frame = np.asarray(frame)
        state_ok = finite_state(obs)
        image_ok = sample_frame.ndim == 3 and sample_frame.shape[2] == 3 and float(np.std(sample_frame)) > 0.0
        result = {
            "asset_id": asset_id,
            "mode": mode,
            "camera": camera,
            "passed": bool(state_ok and image_ok),
            "state_finite": bool(state_ok),
            "image_nonblank": bool(image_ok),
            "image_shape": "x".join(str(v) for v in sample_frame.shape),
            "image_std": float(np.std(sample_frame)),
            "nbody": int(env.model.nbody),
            "ngeom": int(env.model.ngeom),
            "steps": steps,
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "last_info": last_info,
            "duration_s": time.time() - started,
            "error": "",
        }
        return result, sample_frame
    except Exception as exc:  # noqa: BLE001
        return (
            {
                "asset_id": asset_id,
                "mode": mode,
                "camera": camera,
                "passed": False,
                "state_finite": False,
                "image_nonblank": False,
                "image_shape": "",
                "image_std": "",
                "nbody": "",
                "ngeom": "",
                "steps": steps,
                "reward": "",
                "terminated": "",
                "truncated": "",
                "last_info": {},
                "duration_s": time.time() - started,
                "error": repr(exc),
            },
            None,
        )
    finally:
        if env is not None:
            env.close()


def shape_label(asset_id: str) -> str:
    return asset_id.split("_clearance_", maxsplit=1)[0]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "asset_id",
        "mode",
        "camera",
        "passed",
        "state_finite",
        "image_nonblank",
        "image_shape",
        "image_std",
        "nbody",
        "ngeom",
        "steps",
        "reward",
        "terminated",
        "truncated",
        "duration_s",
        "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fieldnames} for row in rows)


def write_sample_sheet(path: Path, samples: dict[tuple[str, str], np.ndarray], asset_ids: list[str]) -> None:
    preferred_order = [
        "circle",
        "square",
        "triangle_upright",
        "triangle_inverted",
        "pentagon",
        "octagon",
        "usb_a",
        "type_c",
    ]
    mode_order = ["single", "bimanual"]
    selected_assets = {
        shape_label(asset_id): asset_id
        for asset_id in asset_ids
        if "_clearance_1mm_" in asset_id
    }
    shape_order = [shape for shape in preferred_order if shape in selected_assets]
    shape_order.extend(sorted(set(selected_assets) - set(shape_order)))
    if not shape_order:
        shape_order = [shape_label(asset_id) for asset_id in asset_ids[: min(6, len(asset_ids))]]
    tile_w, tile_h = 220, 220
    left, top = 140, 88
    gap = 10
    width = left + len(shape_order) * tile_w + (len(shape_order) - 1) * gap + 24
    height = top + len(mode_order) * tile_h + (len(mode_order) - 1) * 42 + 28
    sheet = Image.new("RGB", (width, height), (34, 37, 42))
    draw = ImageDraw.Draw(sheet)
    try:
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 25)
        label_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    except Exception:
        title_font = label_font = ImageFont.load_default()

    draw.text((24, 22), "rect_fixture 1mm env smoke samples", font=title_font, fill=(235, 238, 242))
    for col, shape in enumerate(shape_order):
        x = left + col * (tile_w + gap)
        draw.text((x + 6, 58), shape.replace("triangle_", "tri "), font=label_font, fill=(210, 218, 228))

    for row, mode in enumerate(mode_order):
        y = top + row * (tile_h + 42)
        draw.text((24, y + 94), mode, font=label_font, fill=(210, 218, 228))
        for col, shape in enumerate(shape_order):
            x = left + col * (tile_w + gap)
            asset_id = selected_assets.get(shape)
            frame = samples.get((asset_id, mode)) if asset_id else None
            tile = Image.new("RGB", (tile_w, tile_h), (18, 20, 24))
            if frame is not None:
                img = Image.fromarray(frame).convert("RGB")
                img.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
                tile.paste(img, ((tile_w - img.width) // 2, (tile_h - img.height) // 2))
            sheet.paste(tile, (x, y))
            draw.rectangle((x, y, x + tile_w - 1, y + tile_h - 1), outline=(72, 79, 88), width=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> None:
    args = parse_args()
    asset_ids = load_asset_ids(args)
    if not asset_ids:
        raise SystemExit("No asset ids selected.")

    report_dir = args.report_dir if args.report_dir.is_absolute() else REPO_ROOT / args.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    samples: dict[tuple[str, str], np.ndarray] = {}
    for asset_id in asset_ids:
        for mode in args.modes:
            row, frame = run_one(asset_id, mode, args.steps)
            rows.append(row)
            status = "PASS" if row["passed"] else "FAIL"
            console.print(
                f"{status} {asset_id} {mode}",
                style="success" if row["passed"] else "error",
            )
            if (
                args.save_sample_renders
                and frame is not None
                and f"_clearance_{args.sample_clearance_token}_" in asset_id
            ):
                samples[(asset_id, mode)] = frame
                iio.imwrite(report_dir / f"{asset_id}_{mode}_{row['camera']}.png", frame)
            if args.save_per_asset_renders and frame is not None:
                out = REPO_ROOT / "docs" / "pics" / "generated_insert_assets" / asset_id / f"env_{mode}_{row['camera']}.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                iio.imwrite(out, frame)

    summary = {
        "asset_count": len(asset_ids),
        "mode_count": len(args.modes),
        "case_count": len(rows),
        "passed_count": sum(bool(row["passed"]) for row in rows),
        "failed_count": sum(not bool(row["passed"]) for row in rows),
        "steps": args.steps,
        "modes": args.modes,
    }
    yaml_path = report_dir / "env_smoke_report.yaml"
    csv_path = report_dir / "env_smoke_report.csv"
    asset_list_path = report_dir / "asset_ids.txt"
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump({"summary": summary, "results": rows}, f, sort_keys=False)
    write_csv(csv_path, rows)
    asset_list_path.write_text("\n".join(asset_ids) + "\n", encoding="utf-8")
    if args.save_sample_renders:
        write_sample_sheet(report_dir / "sample_env_renders.png", samples, asset_ids)

    console.print(
        f"smoke cases: {summary['passed_count']}/{summary['case_count']} passed",
        style=(
            "success"
            if summary["passed_count"] == summary["case_count"]
            else "warning"
        ),
    )
    for path in (yaml_path, csv_path):
        display_path = path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
        console.print(f"report: {display_path}")
    if summary["failed_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
