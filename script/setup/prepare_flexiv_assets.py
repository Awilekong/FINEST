"""Prepare pinned Rizon4S + Grav assets outside the checkout (no Isaac dependency)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET

import yaml
from scipy.spatial.transform import Rotation

from envs.robots import FLEXIV, ROOT, robot_asset_root
from script.setup.grav_backing import add_backing_meshes

FINGERTIP_OBJ = "grav_finger_tip.obj"


def _numbers(values) -> str:
    return " ".join(str(float(value)) for value in values)


def _origin(element: ET.Element | None) -> dict[str, str]:
    if element is None:
        return {}
    result = {"pos": element.get("xyz", "0 0 0")}
    rpy = [float(x) for x in element.get("rpy", "0 0 0").split()]
    result["quat"] = _numbers(
        Rotation.from_euler("xyz", rpy).as_quat(scalar_first=True)
    )
    return result


def build_robot(destination: Path) -> None:
    arm = destination / "arm/flexiv_rizon4s"
    grav = destination / "grav"
    # MuJoCo reads only the first OBJ group. Both fingertips use one MJCF
    # material, so combine the three CAD groups without changing face indices.
    tip_source = grav / "meshes/Grav/visual/finger_tip.obj"
    tip_visual = destination / FINGERTIP_OBJ
    tip_visual.write_text("\n".join(
        line for line in tip_source.read_text().splitlines()
        if not line.startswith(("g ", "usemtl ", "mtllib "))
    ) + "\n")
    root = ET.parse(arm / "flexiv_rizon4s.xml").getroot()
    compiler = root.find("compiler")
    compiler.attrib.clear()
    compiler.set("angle", "radian")
    compiler.set("autolimits", "true")
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", str(arm / "assets" / mesh.get("file")))
    for tag in ("option", "keyframe", "sensor", "actuator"):
        for element in root.findall(tag):
            root.remove(element)
    base = root.find("worldbody/body")
    base.set("pos", _numbers(FLEXIV.base_position))
    # Menagerie omits the inertial of the fixed base. Without an explicit
    # tensor MuJoCo assigns it a mass inferred from its visual mesh.
    base_inertia = yaml.safe_load(
        (grav / "config/Rizon4s/inertia_parameters.yaml").read_text()
    )["inertia_parameters"]["base_link"]
    ET.SubElement(
        base, "inertial", mass=str(base_inertia["mass"]),
        pos=_numbers(base_inertia["origin"][k] for k in "xyz"),
        fullinertia=_numbers(base_inertia["inertia"][k] for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")),
    )
    # Keep upstream inertias/geometry; use effort control for the task OSC.
    for joint, armature in zip(
        base.iter("joint"), (3.17, 3.17, 1.38, 1.38, 0.13, 0.13, 0.13)
    ):
        joint.set("armature", str(armature))
    actuator = ET.SubElement(root, "actuator")
    for name, joint, limit in zip(
        FLEXIV.arm_actuators, FLEXIV.arm_joints, FLEXIV.torque_limits
    ):
        ET.SubElement(
            actuator, "motor", name=name, joint=joint, ctrlrange=f"{-limit} {limit}"
        )
    kinematics = yaml.safe_load(
        (grav / "config/Rizon4s/default_kinematics.yaml").read_text()
    )
    transform = kinematics["kinematics"]["link7_to_flange"]
    flange = ET.SubElement(
        base.find(".//body[@name='link7']"),
        "body",
        name="flange",
        pos=_numbers([transform[key] for key in ("x", "y", "z")]),
        quat=_numbers(
            Rotation.from_euler(
                "xyz", [transform[key] for key in ("roll", "pitch", "yaw")]
            ).as_quat(scalar_first=True)
        ),
    )
    source = (
        (grav / "urdf/common/grav_macro.xacro").read_text().replace("${prefix}", "")
    )
    macro = ET.fromstring(source).find("{http://wiki.ros.org/xacro}macro")
    links = {element.get("name"): element for element in macro.findall("link")}
    joints = macro.findall("joint")
    asset = root.find("asset")
    backing_meshes = add_backing_meshes(asset, tip_source)
    equality = ET.SubElement(root, "equality")

    def add_link(name: str, parent: ET.Element, joint: ET.Element) -> None:
        body = ET.SubElement(parent, "body", name=name, **_origin(joint.find("origin")))
        if joint.get("type") != "fixed":
            limit = joint.find("limit")
            joint_name = joint.get("name")
            ET.SubElement(
                body,
                "joint",
                name=joint_name,
                type="hinge",
                axis=joint.find("axis").get("xyz"),
                range=f"{limit.get('lower')} {limit.get('upper')}",
                damping="0.05",
                armature="0.01",
            )
            if joint_name != FLEXIV.finger_joints[0]:
                mimic = joint.find("mimic")
                ET.SubElement(
                    equality,
                    "joint",
                    joint1=joint_name,
                    joint2=mimic.get("joint"),
                    polycoef=f"{mimic.get('offset', '0')} {mimic.get('multiplier', '1')} 0 0 0",
                    solref="0.004 1",
                )
        link = links[name]
        inertial = link.find("inertial")
        mass = float(inertial.find("mass").get("value"))
        if mass > 0:
            inertia = inertial.find("inertia")
            ET.SubElement(
                body,
                "inertial",
                pos=inertial.find("origin").get("xyz"),
                mass=str(mass),
                fullinertia=" ".join(
                    inertia.get(key)
                    for key in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
                ),
            )
        else:
            # The vendor accounts for mass on other links in the assembly.
            # Otherwise MuJoCo infers a second mass from the fixed pad's box.
            ET.SubElement(body, "inertial", pos=inertial.find("origin").get("xyz"),
                          mass="0", diaginertia="0 0 0")
        for kind in ("visual", "collision"):
            for index, shape in enumerate(link.findall(kind)):
                mesh = shape.find("geometry/mesh")
                file = grav / mesh.get("filename").replace("${mesh_prefix_path}", "")
                if file == tip_source:
                    file = tip_visual
                mesh_name = f"grav_{name}_{kind}_{index}"
                ET.SubElement(
                    asset,
                    "mesh",
                    name=mesh_name,
                    file=str(file),
                    scale=mesh.get("scale", "1 1 1"),
                )
                attributes = dict(
                    type="mesh",
                    mesh=mesh_name,
                    name=mesh_name,
                    **_origin(shape.find("origin")),
                )
                if kind == "visual":
                    attributes.update(
                        contype="0",
                        conaffinity="0",
                        density="0",
                        group="1",
                        rgba="0.2 0.2 0.22 1",
                    )
                else:
                    attributes.update(group="3", friction="1 0.005 0.0001", condim="4")
                    if name.endswith("finger_tip"):
                        # The supplied convex STL has a slightly non-planar
                        # gripping face (13.16--13.46 mm). Represent its flat
                        # pad by a box so MuJoCo supplies a contact manifold.
                        # Dimensions follow the distal pad in finger_tip.stl;
                        # the full manufacturer mesh remains the visual.
                        for part, backing in enumerate(backing_meshes):
                            ET.SubElement(
                                body, "geom", {**attributes, "mesh": backing, "density": "0",
                                               "name": f"grav_{name}_backing_{part}"},
                            )
                        attributes.pop("mesh")
                        attributes.update(
                            type="box",
                            pos="0 0.009 0.01785",
                            quat="1 0 0 0",
                            size="0.0065 0.0044 0.01785",
                        )
                ET.SubElement(body, "geom", **attributes)
        for child in joints:
            child_name = child.find("child").get("link")
            if child.find("parent").get("link") == name and child_name not in (
                "unused_finger_width_link",
                "grav_tcp",
            ):
                add_link(child_name, body, child)

    add_link(
        "grav_base_link",
        flange,
        next(j for j in joints if j.get("name") == "gripper_base_joint"),
    )
    hand = flange.find("body")
    ET.SubElement(hand, "site", name=FLEXIV.wrist_site, size="0.002")
    # Manufacturer grav_tcp reference; task grasp offsets remain explicit.
    ET.SubElement(hand, "site", name=FLEXIV.tcp_site, pos="0 0 0.18", size="0.003")
    ET.SubElement(
        hand,
        "camera",
        name="handcam_rgb",
        pos="0.14 0.03 0.04",
        fovy="60",
        quat="-0.353553 0.612372 -0.612372 0.352553",
    )
    tendon = ET.SubElement(root, "tendon")
    split = ET.SubElement(tendon, "fixed", name="grav_drive")
    for name in ("left_outer_knuckle_joint", "right_outer_knuckle_joint"):
        ET.SubElement(split, "joint", joint=name, coef="0.5")
    ET.SubElement(
        actuator,
        "position",
        name=FLEXIV.gripper_actuator,
        tendon="grav_drive",
        kp="200",
        kv="4",
        ctrlrange="-0.155 0.7854",
        forcerange="-2 2",
    )
    sensor = ET.SubElement(root, "sensor")
    ET.SubElement(sensor, "force", name=FLEXIV.force_sensor, site=FLEXIV.wrist_site)
    ET.SubElement(sensor, "torque", name=FLEXIV.torque_sensor, site=FLEXIV.wrist_site)
    ET.SubElement(
        sensor,
        "framepos",
        name=FLEXIV.position_sensor,
        objtype="site",
        objname=FLEXIV.tcp_site,
    )
    ET.SubElement(
        sensor,
        "framequat",
        name=FLEXIV.orientation_sensor,
        objtype="site",
        objname=FLEXIV.tcp_site,
    )
    # The source description assumes self-collision filtering inside the
    # gripper linkage. Contact with the task and table remains enabled.
    contact = ET.SubElement(root, "contact")
    hand_names = ("flange", *FLEXIV.hand_bodies)
    for i, first in enumerate(hand_names):
        for second in hand_names[i + 1 :]:
            ET.SubElement(contact, "exclude", body1=first, body2=second)
    ET.indent(root)
    ET.ElementTree(root).write(
        destination / "robot.xml", encoding="utf-8", xml_declaration=True
    )


def main() -> None:
    destination = robot_asset_root()
    destination.mkdir(parents=True, exist_ok=True)
    lock = json.loads((ROOT / "assets/robots/flexiv_sources.json").read_text())
    hashes = {}
    for source in lock["sources"]:
        for item in source["files"]:
            path = destination / source["directory"] / item["path"]
            data = path.read_bytes() if path.is_file() else None

            def valid(value):
                return (
                    value is not None
                    and hashlib.sha1(
                        f"blob {len(value)}\0".encode() + value
                    ).hexdigest()
                    == item["git_blob_sha1"]
                )

            if not valid(data):
                url = f"https://raw.githubusercontent.com/{source['repository']}/{source['revision']}/{item['path']}"
                data = subprocess.run(
                    [
                        "curl",
                        "--fail",
                        "--silent",
                        "--show-error",
                        "--location",
                        "--retry",
                        "3",
                        "--retry-all-errors",
                        "--max-time",
                        "60",
                        url,
                    ],
                    check=True,
                    capture_output=True,
                ).stdout
                if not valid(data):
                    raise ValueError(f"Upstream checksum mismatch: {url}")
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(path.suffix + ".tmp")
                temporary.write_bytes(data)
                os.replace(temporary, path)
            hashes[str(path.relative_to(destination))] = hashlib.sha256(
                data
            ).hexdigest()
    build_robot(destination)
    for filename in ("robot.xml", FINGERTIP_OBJ):
        hashes[filename] = hashlib.sha256((destination / filename).read_bytes()).hexdigest()
    (destination / "manifest.json").write_text(
        json.dumps({"robot": FLEXIV.identity(), "sha256": hashes}, indent=2) + "\n"
    )
    print(destination / "robot.xml")


if __name__ == "__main__":
    main()
