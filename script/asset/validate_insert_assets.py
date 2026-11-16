#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from benchmark.console import console  # noqa: E402
from envs.assets import build_insert_arena_xml, load_insert_asset  # noqa: E402
from finest_runtime import output_root  # noqa: E402

SPEC_PATH = REPO_ROOT / "assets" / "spec" / "asset_spec_rlscale1p5.yaml"
DEFAULT_ASSET_ROOT = REPO_ROOT / "assets" / "mujoco" / "insertjoco_assets"
DEFAULT_REPORT_DIR = output_root() / "logs" / "insert_asset_validation"
BOTTOM_CONTACT_PROBE_M = 1.0e-6


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def mm_to_m(value_mm: float, scale: float) -> float:
    return value_mm * 0.001 * scale


def metadata_paths(asset_root: Path, asset_ids: list[str]) -> list[Path]:
    if asset_ids:
        return [asset_root / asset_id / "metadata.yaml" for asset_id in asset_ids]
    return sorted(asset_root.glob("*/metadata.yaml"))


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


def contact_pairs(model: mujoco.MjModel, data: mujoco.MjData) -> list[dict[str, Any]]:
    pairs = []
    for idx in range(data.ncon):
        contact = data.contact[idx]
        geom1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1)
        geom2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2)
        pairs.append(
            {
                "geom1": geom1,
                "geom2": geom2,
                "dist": float(contact.dist),
            }
        )
    return pairs


def has_pair(pairs: list[dict[str, Any]], first: str, second: str) -> bool:
    names = {first, second}
    return any({pair["geom1"], pair["geom2"]} == names for pair in pairs)


def has_any_pair(pairs: list[dict[str, Any]], first_names: set[str], second: str) -> bool:
    return any(
        (pair["geom1"] in first_names and pair["geom2"] == second)
        or (pair["geom2"] in first_names and pair["geom1"] == second)
        for pair in pairs
    )


def has_peg_wall_pair(
    pairs: list[dict[str, Any]],
    peg_geoms: set[str],
    wall_geoms: set[str],
) -> bool:
    for pair in pairs:
        names = (pair["geom1"], pair["geom2"])
        peg_geom = next((name for name in names if name in peg_geoms), None)
        if peg_geom is None:
            continue
        other = names[1] if names[0] == peg_geom else names[0]
        if other in wall_geoms:
            return True
    return False


def set_freejoint(data: mujoco.MjData, adr: int, pos: np.ndarray) -> None:
    data.qpos[adr : adr + 7] = [float(pos[0]), float(pos[1]), float(pos[2]), 1.0, 0.0, 0.0, 0.0]


def eval_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    peg_adr: int,
    socket_body_id: int,
    socket_adr: int | None,
    socket_pos: np.ndarray,
    peg_pos: np.ndarray,
) -> list[dict[str, Any]]:
    data.qpos[:] = model.qpos0
    data.qvel[:] = 0.0
    if socket_adr is None:
        model.body_pos[socket_body_id] = socket_pos
    else:
        set_freejoint(data, socket_adr, socket_pos)
    set_freejoint(data, peg_adr, peg_pos)
    mujoco.mj_forward(model, data)
    return contact_pairs(model, data)


def check_file(path: Path) -> dict[str, Any]:
    try:
        display_path = path.relative_to(REPO_ROOT)
    except ValueError:
        display_path = path
    return {
        "path": str(display_path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
    }


def validate_one(
    meta_path: Path,
    spec: dict[str, Any],
    *,
    require_previews: bool = False,
) -> dict[str, Any]:
    meta = load_yaml(meta_path)
    names = meta["names"]
    xml_path = REPO_ROOT / meta["xml_path"]
    scene_value = meta.get("preview_scene_path")
    scene_path = REPO_ROOT / scene_value if scene_value else None
    preview_paths = {key: REPO_ROOT / value for key, value in meta.get("preview_paths", {}).items()}
    schema_version = str(meta.get("schema_version", ""))

    result: dict[str, Any] = {
        "asset_id": meta["asset_id"],
        "shape": meta["shape"],
        "clearance_mm": (
            float(meta["clearance_mm"]) if "clearance_mm" in meta else None
        ),
        "checks": {},
        "contact_samples": {},
    }

    compile_path = xml_path
    if schema_version == "0.4":
        asset = load_insert_asset(str(meta["asset_id"]))
        compile_path = build_insert_arena_xml(asset, bimanual=False)

    try:
        if not xml_path.is_file():
            raise FileNotFoundError(f"Metadata XML path does not exist: {xml_path}")
        model = mujoco.MjModel.from_xml_path(str(compile_path))
        result["checks"]["compile_mjcf"] = {
            "passed": True,
            "nbody": int(model.nbody),
            "ngeom": int(model.ngeom),
            "source_path": str(xml_path.relative_to(REPO_ROOT)),
            "compiled_path": str(compile_path.relative_to(REPO_ROOT)),
        }
    except Exception as exc:  # noqa: BLE001
        result["checks"]["compile_mjcf"] = {"passed": False, "error": str(exc)}
        result["passed"] = False
        return result

    if scene_path is None:
        result["checks"]["compile_preview_scene"] = {
            "passed": True,
            "skipped": True,
            "reason": "asset schema does not define a preview scene",
        }
    else:
        try:
            scene_model = mujoco.MjModel.from_xml_path(str(scene_path))
            result["checks"]["compile_preview_scene"] = {
                "passed": True,
                "nbody": int(scene_model.nbody),
                "ngeom": int(scene_model.ngeom),
            }
        except Exception as exc:  # noqa: BLE001
            result["checks"]["compile_preview_scene"] = {
                "passed": False,
                "error": str(exc),
            }

    preview_checks = {}
    for key in ("profile", "front", "top"):
        if key in preview_paths:
            info = check_file(preview_paths[key])
            info["passed"] = bool(info["exists"] and info["size_bytes"] > 0)
            preview_checks[key] = info
    result["checks"]["preview_files"] = {
        "passed": all(item["passed"] for item in preview_checks.values()) if preview_checks else False,
        "required": require_previews,
        "files": preview_checks,
    }

    if schema_version != "0.3":
        result["passed"] = all(
            check.get("passed", False)
            for name, check in result["checks"].items()
            if name != "preview_files" or require_previews
        )
        return result

    data = mujoco.MjData(model)
    peg_adr = freejoint_qpos_adr(model, names["peg_body"])
    socket_body_id = obj_id(model, mujoco.mjtObj.mjOBJ_BODY, names["socket_body"])
    socket_adr = optional_freejoint_qpos_adr(model, names["socket_body"])
    peg_geoms = set(names.get("peg_collision_geoms", [names["peg_collision_geom"]]))
    wall_geoms = set(names["socket_wall_geoms"])
    bottom_geom = names["socket_bottom_contact_geom"]
    for peg_geom in peg_geoms:
        obj_id(model, mujoco.mjtObj.mjOBJ_GEOM, peg_geom)
    for wall_geom in wall_geoms:
        obj_id(model, mujoco.mjtObj.mjOBJ_GEOM, wall_geom)
    obj_id(model, mujoco.mjtObj.mjOBJ_GEOM, bottom_geom)

    scale = float(meta["sim_scale"])
    socket_cfg = spec["base_geometry"]["socket"]
    base_t_m = mm_to_m(float(socket_cfg["base_plate_thickness_mm"]), scale)
    bottom_top_m = float(
        meta.get(
            "socket_bottom_contact_top_m",
            base_t_m
            + mm_to_m(float(socket_cfg["bottom_contact_thickness_mm"]), scale),
        )
    )
    clearance_m = float(meta["clearance_exported_m"])
    clearance_half_m = clearance_m / 2.0
    offset_multiplier = float(spec["validation"]["small_offset_collision_check"]["lateral_offset_multiplier_of_half_clearance"])
    wall_h_m = mm_to_m(float(meta.get("socket_wall_height_mm", socket_cfg["wall_height_mm"])), scale)
    side_clearance_above_bottom = min(
        0.01,
        max(0.0, base_t_m + wall_h_m - bottom_top_m) * 0.5,
    )
    side_check_z = bottom_top_m + side_clearance_above_bottom
    bottom_check_z = bottom_top_m
    tip_site_z_m = mm_to_m(float(meta.get("tip_site_z_mm", 0.0)), scale)

    socket_pos = np.asarray(
        model.qpos0[socket_adr : socket_adr + 3]
        if socket_adr is not None
        else model.body_pos[socket_body_id],
        dtype=np.float64,
    )
    centered_pairs = eval_contacts(
        model,
        data,
        peg_adr,
        socket_body_id,
        socket_adr,
        socket_pos,
        np.asarray([socket_pos[0], socket_pos[1], side_check_z - tip_site_z_m], dtype=np.float64),
    )
    centered_wall_contact = has_peg_wall_pair(centered_pairs, peg_geoms, wall_geoms)
    socket_tongue = names.get("socket_tongue_collision_geom")
    centered_internal_contact = bool(
        socket_tongue and has_any_pair(centered_pairs, peg_geoms, socket_tongue)
    )
    result["checks"]["centered_peg_fit_check"] = {
        "passed": not centered_wall_contact and not centered_internal_contact,
        "wall_contact": centered_wall_contact,
        "internal_contact": centered_internal_contact,
        "num_contacts": len(centered_pairs),
        "z_m": side_check_z,
    }
    result["contact_samples"]["centered"] = centered_pairs

    offset_m = clearance_half_m * offset_multiplier
    offset_pairs = eval_contacts(
        model,
        data,
        peg_adr,
        socket_body_id,
        socket_adr,
        socket_pos,
        np.asarray(
            [socket_pos[0] + offset_m, socket_pos[1], side_check_z - tip_site_z_m],
            dtype=np.float64,
        ),
    )
    offset_wall_contact = has_peg_wall_pair(offset_pairs, peg_geoms, wall_geoms)
    result["checks"]["small_offset_collision_check"] = {
        "passed": offset_wall_contact,
        "wall_contact": offset_wall_contact,
        "offset_m": offset_m,
        "offset_mm_nominal": offset_m / (scale * 0.001),
        "num_contacts": len(offset_pairs),
        "z_m": side_check_z,
    }
    result["contact_samples"]["small_offset"] = offset_pairs

    bottom_pairs = eval_contacts(
        model,
        data,
        peg_adr,
        socket_body_id,
        socket_adr,
        socket_pos,
        np.asarray(
            [
                socket_pos[0],
                socket_pos[1],
                bottom_check_z - tip_site_z_m - BOTTOM_CONTACT_PROBE_M,
            ],
            dtype=np.float64,
        ),
    )
    bottom_contact = has_any_pair(bottom_pairs, peg_geoms, bottom_geom)
    result["checks"]["bottom_contact_success_check"] = {
        "passed": bottom_contact,
        "bottom_contact": bottom_contact,
        "num_contacts": len(bottom_pairs),
        "z_m": bottom_check_z,
        "probe_penetration_m": BOTTOM_CONTACT_PROBE_M,
    }
    result["contact_samples"]["bottom"] = bottom_pairs

    result["passed"] = all(
        check.get("passed", False)
        for name, check in result["checks"].items()
        if name != "preview_files" or require_previews
    )
    return result


def flatten_for_csv(row: dict[str, Any]) -> dict[str, Any]:
    checks = row["checks"]
    return {
        "asset_id": row["asset_id"],
        "shape": row["shape"],
        "clearance_mm": row["clearance_mm"],
        "passed": row["passed"],
        "compile_mjcf": checks.get("compile_mjcf", {}).get("passed", False),
        "compile_preview_scene": checks.get("compile_preview_scene", {}).get("passed", False),
        "preview_files": checks.get("preview_files", {}).get("passed", False),
        "centered_peg_fit_check": checks.get("centered_peg_fit_check", {}).get("passed", False),
        "small_offset_collision_check": checks.get("small_offset_collision_check", {}).get("passed", False),
        "bottom_contact_success_check": checks.get("bottom_contact_success_check", {}).get("passed", False),
        "small_offset_mm_nominal": checks.get("small_offset_collision_check", {}).get("offset_mm_nominal", ""),
    }


def write_reports(results: list[dict[str, Any]], report_dir: Path) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = report_dir / "validation_report.yaml"
    csv_path = report_dir / "validation_report.csv"
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump({"results": results}, f, sort_keys=False)

    rows = [flatten_for_csv(result) for result in results]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["asset_id"])
        writer.writeheader()
        writer.writerows(rows)
    return yaml_path, csv_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate generated InsertJoco insertion assets.")
    parser.add_argument("--spec", type=Path, default=SPEC_PATH)
    parser.add_argument("--asset-root", type=Path, default=DEFAULT_ASSET_ROOT)
    parser.add_argument("--asset-id", action="append", default=[], help="Asset id to validate. Can be repeated.")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--require-previews",
        action="store_true",
        help="Fail validation when profile/front/top preview images are absent.",
    )
    return parser.parse_args()


def main() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    args = parse_args()
    spec = load_yaml(args.spec)
    asset_root = args.asset_root if args.asset_root.is_absolute() else REPO_ROOT / args.asset_root
    report_dir = args.report_dir if args.report_dir.is_absolute() else REPO_ROOT / args.report_dir
    paths = metadata_paths(asset_root, args.asset_id)
    if not paths:
        raise SystemExit(f"No metadata.yaml files found under {asset_root}")

    results = []
    for path in paths:
        if not path.exists():
            raise SystemExit(f"Missing metadata file: {path}")
        result = validate_one(path, spec, require_previews=args.require_previews)
        results.append(result)
        status = "PASS" if result.get("passed") else "FAIL"
        console.print(
            f"{status} {result['asset_id']}",
            style="success" if result["passed"] else "error",
        )

    yaml_path, csv_path = write_reports(results, report_dir)
    passed = sum(1 for result in results if result.get("passed"))
    console.print(
        f"validated {len(results)} assets: {passed} passed, "
        f"{len(results) - passed} failed",
        style="success" if passed == len(results) else "warning",
    )
    for report_path in (yaml_path, csv_path):
        try:
            display_path = report_path.relative_to(REPO_ROOT)
        except ValueError:
            display_path = report_path
        console.print(f"report: {display_path}")
    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
