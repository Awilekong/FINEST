from __future__ import annotations

import hashlib
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import yaml


_SIM_ROOT = Path(__file__).resolve().parent
_XML_ROOT = _SIM_ROOT / "envs" / "xmls"
_ASSET_ROOT = _XML_ROOT / "insertjoco_assets"
BIMANUAL_XML_PATH = _XML_ROOT / "arena_insertjoco_bimanual.xml"
SINGLE_XML_PATH = _XML_ROOT / "arena_insertjoco_single.xml"
_ASSET_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

PANDA_HOME = np.asarray(
    (0, -0.785, 0, -2.35, 0, 1.57, np.pi / 4), dtype=np.float64
)
GENERATED_PEG_INIT_POS = np.asarray([-0.10, -0.16, 0.94], dtype=np.float64)
GENERATED_PEG_INIT_QUAT = np.asarray(
    [
        0.6963632329919215,
        -0.12279351667347495,
        0.6963632329919215,
        0.12279351667347495,
    ],
    dtype=np.float64,
)
GENERATED_SOCKET_INIT_POS = np.asarray([-0.10, 0.16, 0.92], dtype=np.float64)
GENERATED_SOCKET_INIT_QUAT = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

DEFAULT_PEG_BODY = "industreal_round_peg_8mm"
DEFAULT_SOCKET_BODY = "industreal_tray_insert_round_peg_8mm"
DEFAULT_PEG_JOINT = "industreal_round_peg_8mm_joint"
DEFAULT_SOCKET_JOINT = "industreal_tray_insert_round_peg_8mm_joint"
DEFAULT_PEG_GEOM = "industreal_round_peg_8mm_collision"
DEFAULT_SOCKET_BOTTOM_GEOM = "industreal_tray_insert_round_peg_8mm_bottom_contact"
DEFAULT_PEG_GRASP_SITE = "industreal_round_peg_8mm_rl_grasp_site"
DEFAULT_PEG_TIP_SITE = "industreal_round_peg_8mm_insert_tip_site"
DEFAULT_SOCKET_SITE = "industreal_tray_insert_round_peg_8mm_socket_site"

CONNECTOR_STRICT_YAW_TOLERANCE_DEG = 10.0
CONNECTOR_STRICT_PENETRATION_TOLERANCE_M = 0.001

_REQUIRED_NAMES = {
    "peg_body",
    "socket_body",
    "peg_collision_geom",
    "socket_bottom_contact_geom",
    "grasp_site",
    "tip_site",
    "socket_entry_site",
    "socket_bottom_site",
    "peg_collision_geoms",
}
_YAW_SYMMETRY_ORDER = {
    "usb_a": 1,
    "type_c": 2,
    "square": 4,
    "triangle_upright": 3,
    "triangle_inverted": 3,
    "pentagon": 5,
    "octagon": 8,
}


def _plain_mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping")
    return {str(key): item for key, item in value.items()}


@dataclass(frozen=True)
class InsertAsset:
    asset_id: str
    metadata_path: Path
    xml_path: Path
    metadata: dict[str, Any]
    names: dict[str, Any]

    @property
    def shape(self) -> str:
        return str(self.metadata["shape"])

    @property
    def family(self) -> str:
        return str(self.metadata["family"])

    @property
    def peg_joint(self) -> str:
        return str(self.names.get("peg_joint", f"{self.asset_id}_peg_joint"))

    @property
    def socket_joint(self) -> str | None:
        if bool(self.metadata.get("socket_fixed_body", True)):
            return None
        return str(self.names.get("socket_joint", f"{self.asset_id}_socket_joint"))

    @property
    def socket_wall_geoms(self) -> tuple[str, ...]:
        values = self.names.get("socket_wall_geoms")
        if not isinstance(values, list) or not values:
            raise ValueError(
                f"InsertJoco asset '{self.asset_id}' has no socket_wall_geoms contract"
            )
        return tuple(str(value) for value in values)

    @property
    def yaw_symmetry_order(self) -> int:
        value = self.metadata.get(
            "yaw_symmetry_order", _YAW_SYMMETRY_ORDER.get(self.shape, 0)
        )
        order = int(value)
        if order < 0:
            raise ValueError("yaw_symmetry_order must be non-negative")
        return order

    @property
    def connector_diagnostics_applicable(self) -> bool:
        return self.family == "connector_profile"


def load_insert_asset(asset_id: str) -> InsertAsset:
    if not isinstance(asset_id, str) or not _ASSET_ID_PATTERN.fullmatch(asset_id):
        raise ValueError(f"Invalid InsertJoco asset_id: {asset_id!r}")
    asset_dir = _ASSET_ROOT / asset_id
    metadata_path = asset_dir / "metadata.yaml"
    xml_path = asset_dir / f"{asset_id}.xml"
    if not metadata_path.is_file() or not xml_path.is_file():
        raise FileNotFoundError(
            f"Unknown InsertJoco asset_id '{asset_id}': {metadata_path}"
        )
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = _plain_mapping(yaml.safe_load(handle) or {}, "asset metadata")
    if metadata.get("asset_id") != asset_id:
        raise ValueError(
            f"Asset metadata id {metadata.get('asset_id')!r} does not match {asset_id!r}"
        )
    for key in ("shape", "family", "names"):
        if key not in metadata:
            raise ValueError(f"Asset metadata is missing {key!r}: {metadata_path}")
    names = _plain_mapping(metadata["names"], "asset metadata names")
    missing_names = sorted(_REQUIRED_NAMES - names.keys())
    if missing_names:
        raise ValueError(
            f"Asset metadata is missing runtime names {missing_names}: {metadata_path}"
        )
    return InsertAsset(
        asset_id=asset_id,
        metadata_path=metadata_path,
        xml_path=xml_path,
        metadata=metadata,
        names=names,
    )


def _indent_xml(element: ET.Element, level: int = 0) -> None:
    space = "\n" + level * "  "
    if len(element):
        if not element.text or not element.text.strip():
            element.text = space + "  "
        for child in element:
            _indent_xml(child, level + 1)
        if not child.tail or not child.tail.strip():
            child.tail = space
    if level and (not element.tail or not element.tail.strip()):
        element.tail = space


def _arena_cache_root() -> Path:
    configured = os.environ.get("DEXJOCO_CACHE_DIR")
    base = (
        Path(configured).expanduser()
        if configured
        else Path(tempfile.gettempdir()) / "dexjoco"
    )
    return base / "generated_insert_arenas"


def _arena_fingerprint(asset: InsertAsset, base_path: Path) -> str:
    digest = hashlib.sha256()
    for source in (base_path, asset.metadata_path, asset.xml_path):
        digest.update(source.read_bytes())
    return digest.hexdigest()[:16]


def build_insert_arena_xml(asset: InsertAsset, *, bimanual: bool) -> Path:
    base_path = BIMANUAL_XML_PATH if bimanual else SINGLE_XML_PATH
    mode = "bimanual" if bimanual else "single"
    cache_root = _arena_cache_root()
    fingerprint = _arena_fingerprint(asset, base_path)
    arena_path = cache_root / f"{asset.asset_id}_{mode}_{fingerprint}.xml"
    if arena_path.is_file():
        return arena_path

    tree = ET.parse(base_path)
    root = tree.getroot()
    mujoco_memory = asset.metadata.get("mujoco_memory")
    if mujoco_memory:
        size = root.find("size")
        if size is None:
            size = ET.Element("size")
            option = root.find("option")
            root.insert(list(root).index(option) + 1 if option is not None else 0, size)
        size.set("memory", str(mujoco_memory))

    old_asset_includes = {
        "industreal_round_peg_8mm.xml",
        "industreal_tray_insert_round_peg_8mm.xml",
        "industreal_tray_insert_round_peg_8mm_fixed.xml",
    }
    insertion_index = 0
    for index, child in enumerate(list(root)):
        if child.tag != "include":
            continue
        insertion_index = index + 1
        if child.get("file") in old_asset_includes:
            root.remove(child)
            insertion_index = max(0, insertion_index - 1)

    cache_root.mkdir(parents=True, exist_ok=True)
    base_dir = base_path.parent.resolve()
    for element in root.iter():
        file_attribute = element.get("file")
        if not file_attribute or os.path.isabs(file_attribute):
            continue
        element.set(
            "file",
            os.path.relpath((base_dir / file_attribute).resolve(), cache_root),
        )
    root.insert(
        insertion_index,
        ET.Element(
            "include",
            {"file": os.path.relpath(asset.xml_path.resolve(), cache_root)},
        ),
    )

    for sensor in root.findall("sensor/*"):
        sensor_name = sensor.get("name")
        if sensor_name in {"assembly_peg_pos", "assembly_peg_quat"}:
            sensor.set("objname", str(asset.names["peg_body"]))
        elif sensor_name in {"assembly_socket_pos", "assembly_socket_quat"}:
            sensor.set("objname", str(asset.names["socket_body"]))
    for keyframe in root.findall("keyframe"):
        root.remove(keyframe)

    equality = root.find("equality")
    if equality is not None:
        for weld in list(equality.findall("weld")):
            if weld.get("name") == "insertjoco_held_peg_weld":
                equality.remove(weld)
    worldbody = root.find("worldbody")
    if worldbody is not None:
        for body in list(worldbody.findall("body")):
            if body.get("name") == "insertjoco_held_peg_anchor":
                worldbody.remove(body)

    _indent_xml(root)
    temporary_path = arena_path.with_name(
        f".{arena_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        tree.write(temporary_path, encoding="utf-8", xml_declaration=True)
        os.replace(temporary_path, arena_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return arena_path


def insertion_depth_m(
    model: mujoco.MjModel,
    asset: InsertAsset | None,
    socket_entry_site_id: int | None,
    socket_bottom_site_id: int,
    *,
    legacy_depth_m: float,
) -> float:
    if asset is None:
        return float(legacy_depth_m)
    configured = asset.metadata.get("rl_insertion_depth_m")
    if configured is not None:
        depth = float(configured)
    elif asset.connector_diagnostics_applicable and socket_entry_site_id is not None:
        depth = abs(
            float(model.site_pos[socket_entry_site_id, 2])
            - float(model.site_pos[socket_bottom_site_id, 2])
        )
    else:
        depth = float(legacy_depth_m)
    if not np.isfinite(depth) or depth <= 0.0:
        raise ValueError("RL insertion depth must be finite and positive")
    return depth


def geom_xy_width(model: mujoco.MjModel, geom_id: int) -> float:
    geom_type = int(model.geom_type[geom_id])
    geom_size = model.geom_size[geom_id]
    if geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
        mesh_id = int(model.geom_dataid[geom_id])
        if mesh_id < 0:
            return 0.0
        start = int(model.mesh_vertadr[mesh_id])
        count = int(model.mesh_vertnum[mesh_id])
        vertices = model.mesh_vert[start : start + count].copy()
        rotation = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[geom_id])
        vertices = vertices @ rotation.reshape(3, 3).T
        vertices += model.geom_pos[geom_id]
        return float(np.max(np.ptp(vertices[:, :2], axis=0)))
    if geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
        return float(2.0 * max(geom_size[0], geom_size[1]))
    if geom_type in {
        int(mujoco.mjtGeom.mjGEOM_SPHERE),
        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        int(mujoco.mjtGeom.mjGEOM_CYLINDER),
    }:
        return float(2.0 * geom_size[0])
    if geom_type == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        return float(2.0 * max(geom_size[0], geom_size[1]))
    return 0.0


def infer_peg_grip_width(
    model: mujoco.MjModel,
    asset: InsertAsset | None,
    peg_body_id: int,
    *,
    default_width_m: float,
) -> float:
    configured = (asset.metadata if asset else {}).get("peg_grip_width_m")
    if configured is not None:
        width = float(configured)
        if np.isfinite(width) and width > 0.0:
            return width
    handle_name = asset.names.get("peg_handle_collision_geom") if asset else None
    if handle_name:
        handle_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, str(handle_name)
        )
        if handle_id >= 0:
            width = geom_xy_width(model, int(handle_id))
            if np.isfinite(width) and width > 0.0:
                return width
    widths = [
        geom_xy_width(model, geom_id)
        for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) == int(peg_body_id)
        and "collision"
        in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "")
    ]
    finite = [width for width in widths if np.isfinite(width) and width > 0.0]
    return float(max(finite)) if finite else float(default_width_m)
