#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT_PATH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT_PATH))

from benchmark.console import console  # noqa: E402

from script.asset.generate_insert_assets import (  # noqa: E402
    REPO_ROOT,
    SPEC_PATH,
    add_dimension_override_args,
    add_clearance_args,
    apply_dimension_overrides,
    generate_asset,
    load_spec,
    render_connector_tip_preview,
    render_previews,
    render_profile_preview,
    resolve_clearances_for_shape,
    select_shapes,
)


VISUAL_STRATEGY = "base_plate_with_rectangular_fixture_visual"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate InsertJoco assets with rectangular fixture socket visuals.")
    parser.add_argument("--spec", type=Path, default=SPEC_PATH)
    parser.add_argument("--shape", default="square", help="Shape id to generate, or all_regular/all_connectors/all.")
    add_clearance_args(parser)
    add_dimension_override_args(parser)
    parser.add_argument("--asset-id-suffix", default="rect_fixture_rlscale1p5_v3")
    parser.add_argument(
        "--socket-collision-layout",
        choices=("overlapping_boxes", "nonoverlap_convex"),
        default="nonoverlap_convex",
    )
    parser.add_argument(
        "--peg-collision-layout",
        choices=("overlapping_boxes", "nonoverlap_convex"),
        default="nonoverlap_convex",
    )
    parser.add_argument(
        "--socket-base-collision-layout",
        choices=("overlapping_plate", "nonoverlap_convex"),
        default="nonoverlap_convex",
    )
    parser.add_argument("--fixture-size-mm", nargs=2, type=float, default=None, metavar=("X", "Y"))
    parser.add_argument(
        "--regular-handle-shape",
        choices=("spec", "profile", "circle"),
        default="spec",
        help=(
            "Handle cross-section for regular assets. 'spec' uses per-shape rules from the selected spec; "
            "'profile' and 'circle' are explicit overrides useful for ablations/diagnostics."
        ),
    )
    parser.add_argument(
        "--connector-visual-detail",
        choices=("simple", "shell"),
        default="simple",
        help="Connector visual detail. Specs using shell_wall_pieces force shell detail for collision consistency.",
    )
    parser.add_argument("--skip-render", action="store_true")
    return parser.parse_args()


def main() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    args = parse_args()
    spec = load_spec(args.spec)
    apply_dimension_overrides(spec, args)
    shapes = select_shapes(spec, args.shape)

    for shape in shapes:
        for clearance_mm in resolve_clearances_for_shape(args, spec, shape):
            result = generate_asset(
                spec,
                shape,
                clearance_mm,
                visual_strategy_override=VISUAL_STRATEGY,
                asset_id_suffix=args.asset_id_suffix,
                fixture_size_mm=args.fixture_size_mm,
                connector_visual_detail=args.connector_visual_detail,
                regular_handle_shape=args.regular_handle_shape,
                socket_collision_layout=args.socket_collision_layout,
                peg_collision_layout=args.peg_collision_layout,
                socket_base_collision_layout=args.socket_base_collision_layout,
            )
            render_paths = []
            if not args.skip_render:
                render_paths.extend(
                    render_previews(
                        result["scene_path"],
                        result["preview_dir"],
                        result["asset_id"],
                        result["profile_args"]["socket_vertices"],
                        result["profile_args"]["base_size_m"],
                    )
                )
                render_paths.append(render_profile_preview(result["preview_dir"], **result["profile_args"]))
                if result["profile_args"]["connector_detail"] is not None:
                    render_paths.append(
                        render_connector_tip_preview(
                            result["preview_dir"],
                            result["profile_args"]["peg_vertices"],
                            result["profile_args"]["connector_detail"],
                        )
                    )
            console.print(f"generated {result['asset_id']}", style="success")
            console.print(f"  xml: {result['xml_path'].relative_to(REPO_ROOT)}")
            console.print(f"  scene: {result['scene_path'].relative_to(REPO_ROOT)}")
            console.print(
                f"  metadata: {result['metadata_path'].relative_to(REPO_ROOT)}"
            )
            for path in render_paths:
                console.print(f"  preview: {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
