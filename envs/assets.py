from __future__ import annotations

import hashlib
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import yaml

from ._GLOBAL_CONFIGS import GENERATED_ASSETS_PATH
from ._GLOBAL_CONFIGS import MUJOCO_ASSETS_PATH

_XML_ROOT = MUJOCO_ASSETS_PATH
_ASSET_ROOT = _XML_ROOT / "finest_assets"
_GRASP_FIXTURE_ROOT = _XML_ROOT / "grasp_fixtures"
GENERATED_ARENA_ROOT = GENERATED_ASSETS_PATH / "arenas"
BIMANUAL_XML_PATH = _XML_ROOT / "arena_finest_bimanual.xml"
SINGLE_XML_PATH = _XML_ROOT / "arena_finest_single.xml"
_ASSET_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_GENERATED_ARENA_LAYOUT_VERSION = b"assets/generated/arenas-v2-grasp-fixtures"

PANDA_HOME = np.asarray((0, -0.785, 0, -2.35, 0, 1.57, np.pi / 4), dtype=np.float64)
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


def _string_sequence(value: Any, path: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{path} must be a non-empty sequence")
    result = tuple(str(item) for item in value)
    if any(not item for item in result):
        raise ValueError(f"{path} must not contain empty values")
    return result


def _vector(value: Any, path: str, size: int) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{path} must contain {size} finite values")
    return result


@dataclass(frozen=True)
class GraspFixtureAsset:
    fixture_id: str
    metadata_path: Path
    xml_path: Path
    metadata: dict[str, Any]
    names: dict[str, Any]

    @property
    def body(self) -> str:
        return str(self.names["body"])

    @property
    def collision_geoms(self) -> tuple[str, ...]:
        return _string_sequence(
            self.names["collision_geoms"], "names.collision_geoms"
        )

    @property
    def supported_backends(self) -> tuple[str, ...]:
        return _string_sequence(
            self.metadata["supported_backends"], "supported_backends"
        )

    def supports_backend(self, backend: str) -> bool:
        return str(backend) in self.supported_backends

    @property
    def sha256(self) -> str:
        digest = hashlib.sha256()
        for source in (self.metadata_path, self.xml_path):
            digest.update(source.read_bytes())
        return digest.hexdigest()


def load_grasp_fixture(fixture_id: str) -> GraspFixtureAsset:
    if not isinstance(fixture_id, str) or not _ASSET_ID_PATTERN.fullmatch(fixture_id):
        raise ValueError(f"Invalid grasp fixture_id: {fixture_id!r}")
    fixture_dir = _GRASP_FIXTURE_ROOT / fixture_id
    metadata_path = fixture_dir / "metadata.yaml"
    xml_path = fixture_dir / f"{fixture_id}.xml"
    if not metadata_path.is_file() or not xml_path.is_file():
        raise FileNotFoundError(
            f"Unknown grasp fixture_id '{fixture_id}': {metadata_path}"
        )
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = _plain_mapping(yaml.safe_load(handle) or {}, "fixture metadata")
    if metadata.get("fixture_id") != fixture_id:
        raise ValueError(
            f"Fixture metadata id {metadata.get('fixture_id')!r} does not match "
            f"{fixture_id!r}"
        )
    if str(metadata.get("schema_version", "")) != "0.1":
        raise ValueError(f"Unsupported grasp fixture schema: {metadata_path}")
    names = _plain_mapping(metadata.get("names"), "fixture metadata names")
    for key in ("body", "collision_geoms"):
        if key not in names:
            raise ValueError(f"Fixture metadata is missing names.{key}: {metadata_path}")
    fixture = GraspFixtureAsset(
        fixture_id=fixture_id,
        metadata_path=metadata_path,
        xml_path=xml_path,
        metadata=metadata,
        names=names,
    )
    fixture.collision_geoms
    fixture.supported_backends
    return fixture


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
    def schema_version(self) -> str:
        return str(self.metadata.get("schema_version", ""))

    @property
    def sha256(self) -> str:
        """Fingerprint every runtime file in the versioned asset package."""
        digest = hashlib.sha256()
        runtime_suffixes = {".xml", ".yaml", ".yml", ".stl", ".obj", ".mtl"}
        sources = sorted(
            path
            for path in self.metadata_path.parent.rglob("*")
            if path.is_file() and path.suffix.lower() in runtime_suffixes
        )
        for source in sources:
            relative = source.relative_to(self.metadata_path.parent).as_posix()
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(source.read_bytes())
            digest.update(b"\0")
        return digest.hexdigest()

    @property
    def supported_backends(self) -> tuple[str, ...]:
        values = self.metadata.get("supported_backends")
        return (
            ("cpu_sb3", "mjlab")
            if values is None
            else _string_sequence(values, "supported_backends")
        )

    @property
    def supported_arm_modes(self) -> tuple[str, ...]:
        values = self.metadata.get("supported_arm_modes")
        return (
            ("single", "bimanual")
            if values is None
            else _string_sequence(values, "supported_arm_modes")
        )

    def supports_backend(self, backend: str) -> bool:
        return str(backend) in self.supported_backends

    def supports_arm_mode(self, mode: str) -> bool:
        return str(mode) in self.supported_arm_modes

    @property
    def rl_calibration(self) -> dict[str, Any]:
        value = self.metadata.get("rl_calibration", {})
        return _plain_mapping(value, "rl_calibration")

    @property
    def task_parameters(self) -> dict[str, Any]:
        value = self.metadata.get("task_parameters", {})
        return _plain_mapping(value, "task_parameters")

    def initial_pose(self, object_name: str) -> tuple[np.ndarray, np.ndarray] | None:
        initial = self.metadata.get("initial_pose")
        if initial is None:
            return None
        values = _plain_mapping(initial, "initial_pose")
        position_key = f"{object_name}_position"
        quaternion_key = f"{object_name}_quaternion"
        if position_key not in values or quaternion_key not in values:
            raise ValueError(
                f"initial_pose must define {position_key!r} and {quaternion_key!r}"
            )
        return (
            _vector(values[position_key], f"initial_pose.{position_key}", 3),
            _vector(values[quaternion_key], f"initial_pose.{quaternion_key}", 4),
        )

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
                f"FINEST asset '{self.asset_id}' has no socket_wall_geoms contract"
            )
        return tuple(str(value) for value in values)

    @property
    def peg_profile_geoms(self) -> tuple[str, ...]:
        values = self.names.get(
            "peg_profile_geoms",
            self.names.get("peg_collision_geoms", [self.names["peg_collision_geom"]]),
        )
        return _string_sequence(values, "names.peg_profile_geoms")

    @property
    def socket_profile_geoms(self) -> tuple[str, ...]:
        values = self.names.get("socket_profile_geoms", self.socket_wall_geoms)
        return _string_sequence(values, "names.socket_profile_geoms")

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
    def phase_tolerance_deg(self) -> float | None:
        value = self.metadata.get("phase_tolerance_deg")
        if self.yaw_symmetry_order == 0:
            if value is not None:
                raise ValueError(
                    "phase_tolerance_deg must be null for continuously symmetric assets"
                )
            return None
        if value is None:
            raise ValueError(
                f"FINEST asset '{self.asset_id}' is missing phase_tolerance_deg"
            )
        tolerance = float(value)
        maximum = 180.0 / float(self.yaw_symmetry_order)
        if not np.isfinite(tolerance) or not 0.0 < tolerance <= maximum:
            raise ValueError(
                "phase_tolerance_deg must be finite and in "
                f"(0, {maximum}] for yaw_symmetry_order={self.yaw_symmetry_order}"
            )
        return tolerance

    @property
    def connector_diagnostics_applicable(self) -> bool:
        return self.family == "connector_profile"

    @property
    def grasp_fixture(self) -> GraspFixtureAsset | None:
        fixture_id = self.metadata.get("grasp_fixture_id")
        return None if fixture_id is None else load_grasp_fixture(str(fixture_id))


def load_insert_asset(asset_id: str) -> InsertAsset:
    if not isinstance(asset_id, str) or not _ASSET_ID_PATTERN.fullmatch(asset_id):
        raise ValueError(f"Invalid FINEST asset_id: {asset_id!r}")
    asset_dir = _ASSET_ROOT / asset_id
    metadata_path = asset_dir / "metadata.yaml"
    xml_path = asset_dir / f"{asset_id}.xml"
    if not metadata_path.is_file() or not xml_path.is_file():
        raise FileNotFoundError(
            f"Unknown FINEST asset_id '{asset_id}': {metadata_path}"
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
    schema_version = str(metadata.get("schema_version", ""))
    if schema_version not in {"0.3", "0.4"}:
        raise ValueError(
            f"Unsupported FINEST asset schema {schema_version!r}: {metadata_path}"
        )
    asset = InsertAsset(
        asset_id=asset_id,
        metadata_path=metadata_path,
        xml_path=xml_path,
        metadata=metadata,
        names=names,
    )
    asset.phase_tolerance_deg
    fixture = asset.grasp_fixture
    if fixture is not None:
        compatible = _string_sequence(
            fixture.metadata.get("compatible_insert_asset_ids"),
            "compatible_insert_asset_ids",
        )
        if asset.asset_id not in compatible:
            raise ValueError(
                f"Grasp fixture {fixture.fixture_id!r} is not compatible with "
                f"{asset.asset_id!r}"
            )
    if schema_version == "0.4":
        if asset.family != "specialized_insertion":
            raise ValueError(
                f"Schema 0.4 assets must use family='specialized_insertion': "
                f"{metadata_path}"
            )
        if not asset.supports_backend("cpu_sb3"):
            raise ValueError(f"Specialized asset must support cpu_sb3: {metadata_path}")
        for object_name in ("peg", "socket"):
            initial_pose = asset.initial_pose(object_name)
            if initial_pose is None or np.linalg.norm(initial_pose[1]) <= 1.0e-8:
                raise ValueError(
                    f"Specialized asset has invalid {object_name} initial pose: "
                    f"{metadata_path}"
                )
        asset.peg_profile_geoms
        asset.socket_profile_geoms
        calibration = asset.rl_calibration
        calibration_keys = {
            "hand_initial_offset",
            "pregrasp_width_m",
            "hand_yaw_offset_rad",
            "held_mass_kg",
            "held_gravcomp",
        }
        missing_calibration = sorted(calibration_keys - calibration.keys())
        if missing_calibration:
            raise ValueError(
                f"Specialized asset is missing RL calibration "
                f"{missing_calibration}: {metadata_path}"
            )
        _vector(
            calibration["hand_initial_offset"],
            "rl_calibration.hand_initial_offset",
            3,
        )
        pregrasp_width = float(calibration["pregrasp_width_m"])
        if not np.isfinite(pregrasp_width) or not 0.0 <= pregrasp_width <= 0.08:
            raise ValueError(
                f"rl_calibration.pregrasp_width_m must be in [0, 0.08]: {metadata_path}"
            )
        for key in ("hand_yaw_offset_rad", "held_gravcomp"):
            if not np.isfinite(float(calibration[key])):
                raise ValueError(
                    f"rl_calibration.{key} must be finite: {metadata_path}"
                )
        held_mass = calibration["held_mass_kg"]
        if held_mass is not None and (
            not np.isfinite(float(held_mass)) or float(held_mass) <= 0.0
        ):
            raise ValueError(
                f"rl_calibration.held_mass_kg must be null or positive: {metadata_path}"
            )
        if not asset.task_parameters:
            raise ValueError(
                f"Specialized asset requires task_parameters: {metadata_path}"
            )
        if asset.shape == "gear_assembly":
            required_parameters = {
                "success_xy_m",
                "success_bottom_error_m",
                "bottom_overtravel_m",
                "success_tilt_deg",
            }
            missing_parameters = sorted(
                required_parameters - asset.task_parameters.keys()
            )
            if missing_parameters:
                raise ValueError(
                    "Gear assembly asset is missing success parameters "
                    f"{missing_parameters}: {metadata_path}"
                )
            if any(
                not np.isfinite(float(asset.task_parameters[key]))
                or float(asset.task_parameters[key]) <= 0.0
                for key in required_parameters
            ):
                raise ValueError(
                    f"Gear assembly success parameters must be positive: {metadata_path}"
                )
    return asset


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


def _arena_fingerprint(
    asset: InsertAsset,
    base_path: Path,
    fixture: GraspFixtureAsset | None,
) -> str:
    digest = hashlib.sha256()
    digest.update(_GENERATED_ARENA_LAYOUT_VERSION)
    for source in (base_path, asset.metadata_path, asset.xml_path):
        # Cached include paths depend on the checkout location as well as bytes.
        digest.update(str(source.resolve()).encode("utf-8") + b"\0")
        digest.update(source.read_bytes())
    if fixture is not None:
        digest.update(str(fixture.xml_path.resolve()).encode("utf-8") + b"\0")
        digest.update(fixture.metadata_path.read_bytes())
        digest.update(fixture.xml_path.read_bytes())
    return digest.hexdigest()[:16]


def build_insert_arena_xml(
    asset: InsertAsset,
    *,
    bimanual: bool,
    include_grasp_fixture: bool = False,
) -> Path:
    arm_mode = "bimanual" if bimanual else "single"
    if not asset.supports_arm_mode(arm_mode):
        raise ValueError(
            f"FINEST asset '{asset.asset_id}' does not support {arm_mode} mode"
        )
    base_path = BIMANUAL_XML_PATH if bimanual else SINGLE_XML_PATH
    mode = "bimanual" if bimanual else "single"
    fixture = asset.grasp_fixture if include_grasp_fixture else None
    cache_root = GENERATED_ARENA_ROOT
    fingerprint = _arena_fingerprint(asset, base_path, fixture)
    variant = "_grasp_fixture" if fixture is not None else ""
    arena_path = cache_root / f"{asset.asset_id}_{mode}{variant}_{fingerprint}.xml"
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
    if fixture is not None:
        root.insert(
            insertion_index + 1,
            ET.Element(
                "include",
                {"file": os.path.relpath(fixture.xml_path.resolve(), cache_root)},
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
            if weld.get("name") == "finest_held_peg_weld":
                equality.remove(weld)
    worldbody = root.find("worldbody")
    if worldbody is not None:
        for body in list(worldbody.findall("body")):
            if body.get("name") == "finest_held_peg_anchor":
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


def build_robot_arena_xml(
    asset: InsertAsset | None, *, bimanual: bool, robot_id: str = "panda",
    include_grasp_fixture: bool = False,
) -> Path:
    """Compose the existing task arena with the selected robot."""
    from envs.flexiv_visuals import flexiv_visual_model
    from envs.robots import get_robot, robot_xml

    robot = get_robot(robot_id)
    if robot_id != "panda" and (bimanual or include_grasp_fixture):
        raise ValueError("Flexiv currently supports single-arm insert_only RL")
    source = (
        build_insert_arena_xml(asset, bimanual=bimanual, include_grasp_fixture=include_grasp_fixture)
        if asset else (BIMANUAL_XML_PATH if bimanual else SINGLE_XML_PATH)
    )
    if robot_id == "panda":
        return source
    # Apply render materials to the verified robot MJCF before including it.
    # Its generated mesh paths are absolute, so its elements can be inlined.
    visual_model = flexiv_visual_model(robot_xml(robot_id))
    fingerprint = hashlib.sha256(
        source.read_bytes() + str(source).encode() + ET.tostring(visual_model)
        + str(robot.identity()).encode() + b"rethink-pedestal-v1"
    ).hexdigest()[:16]
    destination = GENERATED_ARENA_ROOT / f"{robot_id}_{fingerprint}.xml"
    if destination.is_file():
        return destination
    root = ET.parse(source).getroot()
    for element in root.iter():
        filename = element.get("file")
        if filename:
            path = (source.parent / filename).resolve()
            element.set("file", str(path))
    for key in root.findall("keyframe"):
        root.remove(key)

    # The Panda include carries the workcell stand. Restore it in the arena
    # when that include is replaced by the standalone Rizon arm model.
    stand_dir = _XML_ROOT / "rethink_mount"
    ET.SubElement(root.find("asset"), "mesh", name="pedestal", file=str(stand_dir / "pedestal.stl"))
    mount = ET.SubElement(
        root.find("worldbody"), "body", name="rizon_mount",
        pos=" ".join(map(str, robot.base_position)),
    )
    ET.SubElement(mount, "include", file=str(stand_dir / "stand_bodies.xml"))
    # Bridge the recessed mounting face. The plate top is at the arm origin.
    ET.SubElement(
        mount, "geom", name="rizon_mount_plate", type="cylinder",
        pos="0 0 -0.013", size="0.10 0.013", rgba="0.32 0.34 0.36 1",
    )
    panda_include = next(
        inc for inc in root.findall("include") if Path(inc.attrib["file"]).name == "finest_panda_hand.xml"
    )
    index = list(root).index(panda_include)
    root[index:index + 1] = list(visual_model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    ET.ElementTree(root).write(temporary, encoding="utf-8", xml_declaration=True)
    os.replace(temporary, destination)
    return destination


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
        handle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, str(handle_name))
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
