from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from script.asset.validate_insert_assets import (  # noqa: E402
    SPEC_PATH,
    load_yaml,
    validate_one,
)


ASSET_ROOT = ROOT / "assets" / "mujoco" / "insertjoco_assets"


def test_asset_metadata_paths_stay_inside_the_platform_layout() -> None:
    for metadata_path in sorted(ASSET_ROOT.glob("*/metadata.yaml")):
        with metadata_path.open(encoding="utf-8") as stream:
            metadata = yaml.safe_load(stream)

        xml_path = ROOT / metadata["xml_path"]
        assert xml_path.is_file(), metadata_path
        assert xml_path.is_relative_to(ASSET_ROOT), metadata_path

        preview_scene = metadata.get("preview_scene_path")
        if preview_scene:
            preview_path = ROOT / preview_scene
            assert preview_path.is_file(), metadata_path
            assert preview_path.is_relative_to(ROOT / "assets" / "mujoco"), metadata_path

        for value in metadata.get("mesh_paths", {}).values():
            mesh_paths = value if isinstance(value, list) else [value]
            for mesh_path in mesh_paths:
                resolved_mesh = ROOT / mesh_path
                assert resolved_mesh.is_file(), metadata_path
                assert resolved_mesh.is_relative_to(ASSET_ROOT), metadata_path


def test_specialized_assets_are_supported_by_the_asset_validator() -> None:
    spec = load_yaml(SPEC_PATH)
    for asset_id in ("charger_z_v1", "native_z_involute_gear_recess_v1"):
        result = validate_one(ASSET_ROOT / asset_id / "metadata.yaml", spec)
        assert result["passed"], result
        assert result["checks"]["compile_mjcf"]["passed"]
        assert result["checks"]["compile_preview_scene"]["skipped"]
