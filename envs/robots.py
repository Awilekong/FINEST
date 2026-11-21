"""Robot-specific mechanics shared by CPU MuJoCo and MJLab."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Literal

import numpy as np

from finest_runtime import model_root

RobotId = Literal["panda", "flexiv_rizon4s_grav"]
ROOT = Path(__file__).resolve().parents[1]

# Alternative wrist seed for the two directions of the reset rotation, and
# checkpoints on the nominal vertical insertion used to score the IK branches.
FLEXIV_IK_WRIST_OFFSET = np.pi / 4
FLEXIV_IK_TRAVEL_FRACTIONS = (0.5, 1.0)


@dataclass(frozen=True)
class RobotSpec:
    robot_id: str
    home: tuple[float, ...]
    torque_limits: tuple[float, ...]
    finger_joints: tuple[str, ...]
    finger_signs: tuple[float, ...]
    hand_bodies: tuple[str, ...]
    finger_bodies: tuple[str, ...]
    max_width: float
    force_sensor: str
    torque_sensor: str
    position_sensor: str
    orientation_sensor: str
    gripper_pd: tuple[float, float, float] | None = None
    physics_dt: float = 0.002
    base_position: tuple[float, float, float] = (-0.8, 0.0, 0.924)
    arm_joints: tuple[str, ...] = tuple(f"joint{i}" for i in range(1, 8))
    arm_actuators: tuple[str, ...] = tuple(f"actuator{i}" for i in range(1, 8))
    tcp_site: str = "pinch"
    wrist_site: str = "attachment_site"
    gripper_actuator: str = "gripper_actuator"

    def width_to_control(self, width: float) -> float:
        width = float(np.clip(width, 0.0, self.max_width))
        return width * 0.5 if self.robot_id == "panda" else 9.404 * width - 0.155

    def finger_positions(self, width: float) -> np.ndarray:
        return self.width_to_control(width) * np.asarray(self.finger_signs)

    def measured_width(self, qpos: np.ndarray) -> float:
        if self.robot_id == "panda":
            return float(np.sum(qpos))
        return float(np.clip((qpos[0] + 0.155) / 9.404, 0.0, self.max_width))

    def identity(self) -> dict:
        payload = asdict(self)
        if self.robot_id != "panda":
            for name in (
                "assets/robots/flexiv_sources.json",
                "script/setup/prepare_flexiv_assets.py",
                "script/setup/grav_backing.py",
            ):
                payload[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        return {
            "robot_id": self.robot_id,
            "model_fingerprint": hashlib.sha256(
                json.dumps(payload, sort_keys=True).encode()
            ).hexdigest(),
        }


PANDA = RobotSpec(
    robot_id="panda",
    home=(0, -0.785, 0, -2.35, 0, 1.57, np.pi / 4),
    torque_limits=(87, 87, 87, 87, 12, 12, 12),
    finger_joints=("finger_joint1", "finger_joint2"),
    finger_signs=(1, 1),
    hand_bodies=("panda_hand", "left_finger", "right_finger"),
    finger_bodies=("left_finger", "right_finger"),
    max_width=0.08,
    force_sensor="panda/wrist_force",
    torque_sensor="panda/wrist_torque",
    position_sensor="franka/flange_pos",
    orientation_sensor="franka/flange_quat",
)
FLEXIV = RobotSpec(
    robot_id="flexiv_rizon4s_grav",
    home=(0, -0.698, 0, 1.571, 0, 0.698, 0),
    torque_limits=(123, 123, 64, 64, 39, 39, 39),
    finger_joints=(
        "left_outer_knuckle_joint",
        "left_inner_finger_joint",
        "left_inner_knuckle_joint",
        "right_outer_knuckle_joint",
        "right_inner_finger_joint",
        "right_inner_knuckle_joint",
    ),
    finger_signs=(1, -1, 1, 1, -1, 1),
    hand_bodies=(
        "grav_base_link",
        "left_outer_bar",
        "left_inner_bar",
        "left_finger_mount",
        "left_finger_tip",
        "right_outer_bar",
        "right_inner_bar",
        "right_finger_mount",
        "right_finger_tip",
    ),
    finger_bodies=("left_finger_tip", "right_finger_tip"),
    max_width=0.1,
    force_sensor="flexiv/wrist_force",
    torque_sensor="flexiv/wrist_torque",
    position_sensor="flexiv/tcp_pos",
    orientation_sensor="flexiv/tcp_quat",
    gripper_pd=(200.0, 4.0, 2.0),
    physics_dt=0.0005,
)


def get_robot(robot_id: str = "panda") -> RobotSpec:
    try:
        return {"panda": PANDA, "flexiv_rizon4s_grav": FLEXIV}[robot_id]
    except KeyError as error:
        raise ValueError(
            f"Unknown robot_id={robot_id!r}; expected panda or flexiv_rizon4s_grav"
        ) from error


def robot_asset_root() -> Path:
    return model_root() / "robots" / FLEXIV.robot_id / "v4"


def robot_xml(robot_id: str) -> Path:
    robot = get_robot(robot_id)
    if robot.robot_id == "panda":
        return ROOT / "assets/mujoco/finest_panda_hand.xml"
    path = robot_asset_root() / "robot.xml"
    manifest = path.with_name("manifest.json")
    if not path.is_file() or not manifest.is_file():
        raise FileNotFoundError(
            "Flexiv assets are missing. Run: python -m script.setup.prepare_flexiv_assets"
        )
    value = json.loads(manifest.read_text())
    if value.get("robot") != robot.identity():
        raise ValueError(
            "Flexiv assets are stale. Run: python -m script.setup.prepare_flexiv_assets"
        )
    for relative, expected in value["sha256"].items():
        source = path.parent / relative
        if (
            not source.is_file()
            or hashlib.sha256(source.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(f"Flexiv asset checksum mismatch: {source}")
    return path


def require_panda_workflow(environment: dict, workflow: str) -> None:
    if get_robot(environment.get("robot_id", "panda")).robot_id != "panda":
        raise ValueError(
            f"Flexiv currently supports insert_only RL training/evaluation; {workflow} is not supported"
        )
