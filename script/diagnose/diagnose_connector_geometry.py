#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.console import error_console  # noqa: E402
from finest_runtime import output_root  # noqa: E402
from envs.tasks import BackendId, create_cpu_environment, resolve_task  # noqa: E402


DEFAULT_ASSET_IDS = (
    "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v3",
    "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v3",
)
YAW_DEGREES = (0.0, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 30.0, 45.0, 90.0, 180.0)
STRICT_PENETRATION_THRESHOLD_M = 0.001


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep connector insertion depth and yaw without training."
    )
    parser.add_argument("--asset-id", action="append", dest="asset_ids")
    parser.add_argument("--depth-samples", type=int, default=11)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=output_root() / "logs" / "connector_geometry_diagnostics",
    )
    return parser.parse_args()


def _pair_contact_metrics(environment: Any) -> tuple[int, float]:
    peg = int(environment._peg_body_id)
    socket = int(environment._socket_body_id)
    count = 0
    penetration = 0.0
    for index in range(int(environment.data.ncon)):
        contact = environment.data.contact[index]
        body1 = int(environment.model.geom_bodyid[int(contact.geom1)])
        body2 = int(environment.model.geom_bodyid[int(contact.geom2)])
        if {body1, body2} == {peg, socket}:
            count += 1
            penetration = max(penetration, max(0.0, -float(contact.dist)))
    return count, penetration


def _symmetric_yaw_error_deg(shape: str, yaw_deg: float) -> float:
    period = 180.0 if shape == "type_c" else 360.0
    return abs((yaw_deg + period / 2.0) % period - period / 2.0)


def diagnose_asset(
    asset_id: str, depth_samples: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    environment = create_cpu_environment(
        resolve_task("connector_insert", asset_id, BackendId.CPU_SB3),
        policy_mode=True,
        render_mode=None,
        image_obs=False,
        randomize=False,
        seed=0,
        asset_id=asset_id,
    )
    try:
        environment.reset(seed=0)
        state = environment.unwrapped
        metadata = state._asset_metadata
        shape = str(metadata["shape"])
        phase_tolerance_deg = float(state._asset.phase_tolerance_deg)
        socket_position = state.data.xpos[state._socket_body_id].copy()
        socket_rotation = Rotation.from_matrix(
            state.data.xmat[state._socket_body_id].reshape(3, 3)
        )
        tip_local_z = float(state.model.site_pos[state.peg_tip_site_id, 2])
        entry_root_z = float(state._socket_top_local_z - tip_local_z)
        rows: list[dict[str, Any]] = []

        for yaw_deg in YAW_DEGREES:
            yaw_error_deg = _symmetric_yaw_error_deg(shape, yaw_deg)
            peg_rotation = socket_rotation * Rotation.from_euler(
                "z", yaw_deg, degrees=True
            )
            for depth_index, root_z in enumerate(
                np.linspace(entry_root_z, 0.0, depth_samples)
            ):
                peg_position = socket_position + socket_rotation.apply(
                    [0.0, 0.0, root_z]
                )
                state.data.qpos[state._peg_qpos_adr : state._peg_qpos_adr + 3] = (
                    peg_position
                )
                state.data.qpos[state._peg_qpos_adr + 3 : state._peg_qpos_adr + 7] = (
                    peg_rotation.as_quat(scalar_first=True)
                )
                state.data.qvel[state._peg_qvel_adr : state._peg_qvel_adr + 6] = 0.0
                mujoco.mj_forward(state.model, state.data)
                contact_count, penetration = _pair_contact_metrics(state)
                reward_config = state._reward_config["tacinsert"]
                geometry_success = bool(
                    state._success_mask_for_threshold(
                        float(reward_config["success_fraction"]),
                        float(reward_config["milestone_xy_threshold_m"]),
                    )
                )
                strict_success = bool(
                    geometry_success
                    and yaw_error_deg <= phase_tolerance_deg
                    and penetration <= STRICT_PENETRATION_THRESHOLD_M
                )
                rows.append(
                    {
                        "asset_id": asset_id,
                        "shape": shape,
                        "yaw_deg": yaw_deg,
                        "symmetric_yaw_error_deg": yaw_error_deg,
                        "depth_index": depth_index,
                        "root_z_from_socket_m": float(root_z),
                        "tip_z_from_bottom_m": float(root_z),
                        "peg_socket_contact_count": contact_count,
                        "max_penetration_m": penetration,
                        "geometry_success": geometry_success,
                        "strict_success": strict_success,
                    }
                )

        by_yaw = {}
        for yaw_deg in YAW_DEGREES:
            selected = [row for row in rows if row["yaw_deg"] == yaw_deg]
            final = selected[-1]
            by_yaw[f"{yaw_deg:g}"] = {
                "symmetric_yaw_error_deg": final["symmetric_yaw_error_deg"],
                "contact_depth_samples": sum(
                    int(row["peg_socket_contact_count"] > 0) for row in selected
                ),
                "max_path_penetration_m": max(
                    float(row["max_penetration_m"]) for row in selected
                ),
                "final_geometry_success": final["geometry_success"],
                "final_strict_success": final["strict_success"],
            }
        summary = {
            "asset_id": asset_id,
            "shape": shape,
            "entry_root_z_m": entry_root_z,
            "depth_samples": depth_samples,
            "phase_tolerance_deg": phase_tolerance_deg,
            "strict_penetration_threshold_m": STRICT_PENETRATION_THRESHOLD_M,
            "yaw_sweep": by_yaw,
        }
        return rows, summary
    finally:
        environment.close()


def _markdown(summaries: list[dict[str, Any]]) -> str:
    lines = [
        "# Connector geometry diagnostics",
        "",
        "This is a kinematic collision sweep; it does not modify the assets or train a policy.",
        "",
        "Strict success uses each asset's phase tolerance and peg/socket "
        f"penetration <= {STRICT_PENETRATION_THRESHOLD_M * 1000:g} mm, "
        "in addition to task geometry success.",
        "",
    ]
    for summary in summaries:
        lines.extend(
            [
                f"## {summary['shape']}",
                "",
                f"Asset: `{summary['asset_id']}`",
                "",
                "| yaw | symmetric error | contact depth samples | max penetration | geometry final | strict final |",
                "| ---: | ---: | ---: | ---: | :---: | :---: |",
            ]
        )
        for yaw, values in summary["yaw_sweep"].items():
            lines.append(
                f"| {yaw} deg | {values['symmetric_yaw_error_deg']:.1f} deg | "
                f"{values['contact_depth_samples']}/{summary['depth_samples']} | "
                f"{values['max_path_penetration_m'] * 1000:.3f} mm | "
                f"{values['final_geometry_success']} | "
                f"{values['final_strict_success']} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    if args.depth_samples < 2:
        raise ValueError("--depth-samples must be at least 2")
    output_dir = (
        args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    summaries = []
    for asset_id in args.asset_ids or DEFAULT_ASSET_IDS:
        rows, summary = diagnose_asset(asset_id, args.depth_samples)
        all_rows.extend(rows)
        summaries.append(summary)

    with (output_dir / "sweep.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    payload = {"assets": summaries}
    (output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "summary.md").write_text(_markdown(summaries), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    error_console.print(f"saved: {output_dir}", style="success")


if __name__ == "__main__":
    main()
