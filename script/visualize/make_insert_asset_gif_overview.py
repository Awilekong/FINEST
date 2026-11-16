#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageSequence


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from benchmark.console import console  # noqa: E402
from finest_runtime import output_root  # noqa: E402

PREVIEW_ROOT = output_root() / "generated_insert_assets"


@dataclass(frozen=True)
class PanelSpec:
    label: str
    asset_id: str


RLSCALE1P5_V2_PANELS = [
    PanelSpec("Circle", "circle_clearance_1mm_rect_fixture_rlscale1p5_v2"),
    PanelSpec("Square", "square_clearance_1mm_rect_fixture_rlscale1p5_v2"),
    PanelSpec("Triangle", "triangle_upright_clearance_1mm_rect_fixture_rlscale1p5_v2"),
    PanelSpec("Pentagon", "pentagon_clearance_1mm_rect_fixture_rlscale1p5_v2"),
    PanelSpec("Octagon", "octagon_clearance_1mm_rect_fixture_rlscale1p5_v2"),
    PanelSpec("USB-A", "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v3"),
    PanelSpec("Type-C", "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v3"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create an animated GIF overview from generated insertion demos.")
    parser.add_argument("--preview-root", type=Path, default=PREVIEW_ROOT)
    parser.add_argument(
        "--out",
        type=Path,
        default=PREVIEW_ROOT / "insert_asset_animation_overview_representatives.gif",
    )
    parser.add_argument(
        "--poster-out",
        type=Path,
        default=PREVIEW_ROOT / "insert_asset_animation_overview_representatives.png",
    )
    parser.add_argument("--tile-size", type=int, default=252)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--duration-ms", type=int, default=50)
    return parser.parse_args()


def load_font(path: str, size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def read_gif(path: Path) -> list[Image.Image]:
    if not path.exists():
        raise FileNotFoundError(path)
    with Image.open(path) as gif:
        return [frame.convert("RGB") for frame in ImageSequence.Iterator(gif)]


def fit_panel(frame: Image.Image, size: int) -> Image.Image:
    image = frame.copy()
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (size, size), (10, 12, 15))
    tile.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return tile


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = box[0] + (box[2] - box[0] - text_w) // 2
    y = box[1] + (box[3] - box[1] - text_h) // 2 - 1
    draw.text((x, y), text, font=font, fill=fill)


def make_frame(
    panel_frames: list[list[Image.Image]],
    panel_specs: list[PanelSpec],
    frame_idx: int,
    tile_size: int,
    columns: int,
    title_font: ImageFont.ImageFont,
    label_font: ImageFont.ImageFont,
    title: str,
    subtitle: str,
) -> Image.Image:
    rows = (len(panel_specs) + columns - 1) // columns
    margin = 24
    gap = 14
    title_h = 52
    label_h = 30
    panel_h = label_h + tile_size
    width = margin * 2 + columns * tile_size + (columns - 1) * gap
    height = margin * 2 + title_h + rows * panel_h + (rows - 1) * gap
    canvas = Image.new("RGB", (width, height), (30, 33, 38))
    draw = ImageDraw.Draw(canvas)

    draw.text((margin, 16), title, font=title_font, fill=(238, 241, 245))
    draw.text((margin, 43), subtitle, font=label_font, fill=(172, 181, 193))

    for panel_idx, spec in enumerate(panel_specs):
        row = panel_idx // columns
        col = panel_idx % columns
        x = margin + col * (tile_size + gap)
        y = margin + title_h + row * (panel_h + gap)
        label_box = (x, y, x + tile_size, y + label_h)
        draw.rounded_rectangle((x, y, x + tile_size, y + panel_h), radius=6, fill=(18, 20, 24), outline=(68, 75, 84), width=1)
        draw_centered_text(draw, label_box, spec.label, label_font, (224, 230, 238))
        frames = panel_frames[panel_idx]
        tile = fit_panel(frames[frame_idx % len(frames)], tile_size)
        canvas.paste(tile, (x, y + label_h))
    return canvas


def main() -> None:
    args = parse_args()
    preview_root = args.preview_root if args.preview_root.is_absolute() else REPO_ROOT / args.preview_root
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    poster_out = args.poster_out if args.poster_out.is_absolute() else REPO_ROOT / args.poster_out

    panel_specs = RLSCALE1P5_V2_PANELS
    title = "FINEST RL-scale 1.5 V2 Insertion Overview"
    subtitle = "Regular shapes: 1 mm clearance; connectors: fixed 0.5 mm clearance"

    panel_frames = [read_gif(preview_root / spec.asset_id / "insertion_demo.gif") for spec in panel_specs]
    frame_count = max(len(frames) for frames in panel_frames)
    title_font = load_font("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 23)
    label_font = load_font("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)

    frames = [
        make_frame(
            panel_frames=panel_frames,
            panel_specs=panel_specs,
            frame_idx=i,
            tile_size=args.tile_size,
            columns=args.columns,
            title_font=title_font,
            label_font=label_font,
            title=title,
            subtitle=subtitle,
        )
        for i in range(frame_count)
    ]

    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(poster_out)
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=args.duration_ms,
        loop=0,
        optimize=True,
    )
    console.print(f"wrote {out.relative_to(REPO_ROOT)}", style="success")
    console.print(f"wrote {poster_out.relative_to(REPO_ROOT)}", style="success")


if __name__ == "__main__":
    main()
