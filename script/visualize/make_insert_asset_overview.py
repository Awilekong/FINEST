#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from benchmark.console import console  # noqa: E402
from finest_runtime import output_root  # noqa: E402

PREVIEW_ROOT = output_root() / "generated_insert_assets"
ASSET_ROOT = REPO_ROOT / "assets" / "mujoco" / "finest_assets"
CLEARANCE_ORDER = [2.0, 1.0, 0.5, 0.1, 0.05, 0.02, 0.01]
SHAPE_ORDER = [
    "circle",
    "square",
    "triangle_upright",
    "triangle_inverted",
    "pentagon",
    "octagon",
    "usb_a",
    "type_c",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create overview sheets for generated FINEST asset previews.")
    parser.add_argument("--asset-glob", required=True, help="Glob under FINEST's output root in generated_insert_assets.")
    parser.add_argument(
        "--views",
        nargs="+",
        default=["profile", "tip", "front", "top", "env_single_front", "env_bimanual_ego"],
        help="Preview basenames without .png.",
    )
    parser.add_argument(
        "--out-prefix",
        type=Path,
        required=True,
        help="Output prefix. The script writes <prefix>_<view>.png.",
    )
    parser.add_argument("--title", default="FINEST generated assets")
    return parser.parse_args()


def load_metadata(asset_id: str) -> dict[str, Any]:
    path = ASSET_ROOT / asset_id / "metadata.yaml"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def clearance_from_id(asset_id: str) -> float:
    match = re.search(r"_clearance_([^_]+)mm_", asset_id)
    if not match:
        return 0.0
    return float(match.group(1).replace("p", "."))


def clearance_label(value: float) -> str:
    return f"{value:g}mm"


def asset_records(asset_glob: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for preview_dir in sorted(PREVIEW_ROOT.glob(asset_glob)):
        if not preview_dir.is_dir():
            continue
        asset_id = preview_dir.name
        metadata = load_metadata(asset_id)
        records.append(
            {
                "asset_id": asset_id,
                "preview_dir": preview_dir,
                "shape": metadata.get("shape") or asset_id.split("_clearance_")[0],
                "clearance": float(metadata.get("clearance_mm", clearance_from_id(asset_id))),
            }
        )
    return records


def sorted_unique(values: list[Any], preferred: list[Any] | None = None) -> list[Any]:
    preferred = preferred or []
    out = [value for value in preferred if value in values]
    out.extend(sorted({value for value in values if value not in out}))
    return out


def load_font(path: str, size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def write_sheet(records: list[dict[str, Any]], view: str, out_path: Path, title: str) -> None:
    shapes = sorted_unique([record["shape"] for record in records], SHAPE_ORDER)
    clearances = sorted_unique([record["clearance"] for record in records], CLEARANCE_ORDER)
    by_key = {(record["shape"], record["clearance"]): record for record in records}

    tile_w, tile_h = 190, 190
    top = 92
    row_gap, col_gap = 16, 10
    title_font = load_font("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
    label_font = load_font("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    max_shape_width = max(
        measure.textbbox((0, 0), str(shape), font=label_font)[2]
        for shape in shapes
    )
    left = max(130, max_shape_width + 48)
    grid_width = left + len(clearances) * tile_w + max(0, len(clearances) - 1) * col_gap + 28
    title_text = f"{title}: {view}"
    title_width = measure.textbbox((0, 0), title_text, font=title_font)[2] + 48
    width = max(grid_width, title_width)
    height = top + len(shapes) * tile_h + max(0, len(shapes) - 1) * row_gap + 30
    sheet = Image.new("RGB", (width, height), (34, 37, 42))
    draw = ImageDraw.Draw(sheet)

    draw.text((24, 20), title_text, font=title_font, fill=(235, 238, 242))
    for col, clearance in enumerate(clearances):
        x = left + col * (tile_w + col_gap)
        draw.text((x + 8, 58), clearance_label(float(clearance)), font=label_font, fill=(210, 218, 228))

    for row, shape in enumerate(shapes):
        y = top + row * (tile_h + row_gap)
        draw.text((24, y + tile_h // 2 - 9), str(shape), font=label_font, fill=(210, 218, 228))
        for col, clearance in enumerate(clearances):
            x = left + col * (tile_w + col_gap)
            tile = Image.new("RGB", (tile_w, tile_h), (18, 20, 24))
            record = by_key.get((shape, clearance))
            if record is not None:
                image_path = record["preview_dir"] / f"{view}.png"
                if image_path.exists():
                    img = Image.open(image_path).convert("RGB")
                    img.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
                    tile.paste(img, ((tile_w - img.width) // 2, (tile_h - img.height) // 2))
            sheet.paste(tile, (x, y))
            draw.rectangle((x, y, x + tile_w - 1, y + tile_h - 1), outline=(72, 79, 88), width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main() -> None:
    args = parse_args()
    records = asset_records(args.asset_glob)
    if not records:
        raise SystemExit(f"No preview directories matched: {args.asset_glob}")

    out_prefix = args.out_prefix if args.out_prefix.is_absolute() else REPO_ROOT / args.out_prefix
    for view in args.views:
        out_path = out_prefix.with_name(f"{out_prefix.name}_{view}.png")
        write_sheet(records, view, out_path, args.title)
        console.print(f"wrote {out_path.relative_to(REPO_ROOT)}", style="success")


if __name__ == "__main__":
    main()
