"""Validated YAML configuration for one InsertJoco real-robot deployment."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from .action import ActionLimits
from .admittance import NativeAdmittanceConfig
from .contact import ContactRecoveryConfig
from .contract import INSERTION_DEPLOYMENT_CONTRACT
from .transforms import finite_vector, normalize_quat_wxyz
from .wrench import WrenchProcessorConfig


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return dict(value)


def _pose(value: Any, name: str) -> tuple[float, ...]:
    node = _mapping(value, name)
    position = finite_vector(node.get("position_m"), 3, f"{name}.position_m")
    quat = normalize_quat_wxyz(node.get("quaternion_wxyz"), name)
    return tuple(np.concatenate((position, quat)).tolist())


@dataclass(frozen=True)
class RobotConfig:
    ip: str
    expected_serial: str
    expected_axis_count: int
    expected_firmware: str
    report_type: str


@dataclass(frozen=True)
class CalibrationConfig:
    policy_from_api_pose: tuple[float, ...]
    policy_from_api_verified: bool
    socket_position_base_m: tuple[float, ...]
    socket_position_verified: bool
    wrench_frame_verified: bool


@dataclass(frozen=True)
class ObservationNoiseConfig:
    socket_position_step_std_m: tuple[float, ...]
    seed: int


@dataclass(frozen=True)
class SafetyConfig:
    workspace_lower_m: tuple[float, ...]
    workspace_upper_m: tuple[float, ...]
    max_translation_step_m: tuple[float, ...]
    max_yaw_step_rad: float
    max_initial_down_tilt_rad: float
    command_speed_mm_s: float
    command_acc_mm_s2: float
    stop_force_norm_n: float
    stop_torque_norm_nm: float
    stop_raw_force_norm_n: float
    stop_raw_torque_norm_nm: float


@dataclass(frozen=True)
class DeploymentConfig:
    path: Path
    sha256: str
    profile_name: str
    policy_artifact: Path
    expected_artifact_sha256: str
    torch_num_threads: int
    robot: RobotConfig
    calibration: CalibrationConfig
    observation_noise: ObservationNoiseConfig
    wrench: WrenchProcessorConfig
    contact_recovery: ContactRecoveryConfig
    native_admittance: NativeAdmittanceConfig
    safety: SafetyConfig

    def motion_readiness_errors(self) -> list[str]:
        errors: list[str] = []
        if not self.calibration.policy_from_api_verified:
            errors.append("policy_from_api transform is not physically verified")
        if not self.calibration.socket_position_verified:
            errors.append("socket position is not physically verified")
        if not self.calibration.wrench_frame_verified:
            errors.append("six-axis wrench frame/sign mapping is not verified")
        if self.contact_recovery.enabled and not self.contact_recovery.verified:
            errors.append(
                "directional contact-recovery thresholds are not physically verified"
            )
        errors.extend(self.native_admittance.readiness_errors())
        if (
            not self.expected_artifact_sha256
            or "placeholder" in self.expected_artifact_sha256
        ):
            errors.append("policy artifact SHA256 is not pinned")
        return errors


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_deployment_config(path: str | Path) -> DeploymentConfig:
    config_path = Path(path).expanduser().resolve()
    encoded = config_path.read_bytes()
    root = _mapping(yaml.safe_load(encoded), "deployment config")
    if int(root.get("version", -1)) != 1:
        raise ValueError("deployment config version must be 1")
    robot_node = _mapping(root.get("robot"), "robot")
    calibration_node = _mapping(root.get("calibration"), "calibration")
    observation_noise_node = _mapping(
        root.get("observation_noise", {}), "observation_noise"
    )
    wrench_node = _mapping(root.get("wrench"), "wrench")
    contact_recovery_node = _mapping(
        root.get("contact_recovery", {}), "contact_recovery"
    )
    native_admittance_node = _mapping(
        root.get("native_admittance", {}), "native_admittance"
    )
    safety_node = _mapping(root.get("safety"), "safety")

    policy_from_api_node = _mapping(
        calibration_node.get("policy_from_api"), "calibration.policy_from_api"
    )
    socket_node = _mapping(calibration_node.get("socket"), "calibration.socket")
    workspace_lower = finite_vector(
        safety_node.get("workspace_lower_m"), 3, "safety.workspace_lower_m"
    )
    workspace_upper = finite_vector(
        safety_node.get("workspace_upper_m"), 3, "safety.workspace_upper_m"
    )
    if np.any(workspace_lower >= workspace_upper):
        raise ValueError("workspace lower bounds must be below upper bounds")
    action_limits = ActionLimits(
        max_translation_step_m=tuple(
            finite_vector(
                safety_node.get("max_translation_step_m"),
                3,
                "safety.max_translation_step_m",
            )
        ),
        max_yaw_step_rad=float(safety_node["max_yaw_step_rad"]),
        max_initial_down_tilt_rad=float(safety_node["max_initial_down_tilt_rad"]),
    )
    wrench = WrenchProcessorConfig(
        rotation_sensor_to_policy=tuple(
            tuple(float(item) for item in row)
            for row in wrench_node["rotation_sensor_to_policy"]
        ),
        axis_sign=tuple(float(item) for item in wrench_node["axis_sign"]),
        input_scale=tuple(float(item) for item in wrench_node["input_scale"]),
        input_bias=tuple(float(item) for item in wrench_node["input_bias"]),
        ema_alpha=float(wrench_node.get("ema_alpha", 0.25)),
        tare_samples=int(wrench_node.get("tare_samples", 100)),
        hard_force_norm_n=float(wrench_node["hard_force_norm_n"]),
        hard_torque_norm_nm=float(wrench_node["hard_torque_norm_nm"]),
    )
    artifact = Path(str(root["policy_artifact"])).expanduser()
    if not artifact.is_absolute():
        artifact = (config_path.parent / artifact).resolve()
    config = DeploymentConfig(
        path=config_path,
        sha256=sha256_bytes(encoded),
        profile_name=str(root["profile_name"]),
        policy_artifact=artifact,
        expected_artifact_sha256=str(root["policy_artifact_sha256"]).lower(),
        torch_num_threads=int(root.get("torch_num_threads", 4)),
        robot=RobotConfig(
            ip=str(robot_node["ip"]),
            expected_serial=str(robot_node["expected_serial"]),
            expected_axis_count=int(robot_node.get("expected_axis_count", 7)),
            expected_firmware=str(robot_node["expected_firmware"]),
            report_type=str(robot_node.get("report_type", "real")),
        ),
        calibration=CalibrationConfig(
            policy_from_api_pose=_pose(
                policy_from_api_node, "calibration.policy_from_api"
            ),
            policy_from_api_verified=bool(policy_from_api_node.get("verified", False)),
            socket_position_base_m=tuple(
                finite_vector(
                    socket_node.get("position_base_m"),
                    3,
                    "calibration.socket.position_base_m",
                )
            ),
            socket_position_verified=bool(socket_node.get("verified", False)),
            wrench_frame_verified=bool(wrench_node.get("frame_verified", False)),
        ),
        observation_noise=ObservationNoiseConfig(
            socket_position_step_std_m=tuple(
                finite_vector(
                    observation_noise_node.get(
                        "socket_position_step_std_m", [0.0, 0.0, 0.0]
                    ),
                    3,
                    "observation_noise.socket_position_step_std_m",
                )
            ),
            seed=int(observation_noise_node.get("seed", 0)),
        ),
        wrench=wrench,
        contact_recovery=ContactRecoveryConfig(
            enabled=bool(contact_recovery_node.get("enabled", False)),
            verified=bool(contact_recovery_node.get("verified", False)),
            insertion_direction_policy=tuple(
                finite_vector(
                    contact_recovery_node.get(
                        "insertion_direction_policy", [0.0, 0.0, -1.0]
                    ),
                    3,
                    "contact_recovery.insertion_direction_policy",
                )
            ),
            contact_force_enter_n=float(
                contact_recovery_node.get("contact_force_enter_n", 12.0)
            ),
            unload_until_force_n=float(
                contact_recovery_node.get("unload_until_force_n", 8.0)
            ),
            contact_force_release_n=float(
                contact_recovery_node.get("contact_force_release_n", 4.0)
            ),
            max_inward_step_m=float(
                contact_recovery_node.get("max_inward_step_m", 0.0005)
            ),
            unload_step_m=float(contact_recovery_node.get("unload_step_m", 0.0001)),
            enter_confirm_steps=int(
                contact_recovery_node.get("enter_confirm_steps", 1)
            ),
            release_confirm_steps=int(
                contact_recovery_node.get("release_confirm_steps", 5)
            ),
            minimum_recovery_steps=int(
                contact_recovery_node.get("minimum_recovery_steps", 15)
            ),
            maximum_recovery_steps=int(
                contact_recovery_node.get("maximum_recovery_steps", 100)
            ),
            lateral_force_stop_n=float(
                contact_recovery_node.get("lateral_force_stop_n", 12.0)
            ),
        ),
        native_admittance=NativeAdmittanceConfig(
            enabled=bool(native_admittance_node.get("enabled", False)),
            controller_mode=int(native_admittance_node.get("controller_mode", 0)),
            reference_frame=str(native_admittance_node.get("reference_frame", "tool")),
            compliant_axes=tuple(
                finite_vector(
                    native_admittance_node.get("compliant_axes", [0, 0, 1, 0, 0, 0]),
                    6,
                    "native_admittance.compliant_axes",
                )
            ),
            mass=tuple(
                finite_vector(
                    native_admittance_node.get(
                        "mass", [0.06, 0.06, 0.06, 0.0006, 0.0006, 0.0006]
                    ),
                    6,
                    "native_admittance.mass",
                )
            ),
            stiffness=tuple(
                finite_vector(
                    native_admittance_node.get(
                        "stiffness", [300.0, 300.0, 300.0, 4.0, 4.0, 4.0]
                    ),
                    6,
                    "native_admittance.stiffness",
                )
            ),
            damping=tuple(
                finite_vector(
                    native_admittance_node.get("damping", [0.0] * 6),
                    6,
                    "native_admittance.damping",
                )
            ),
            controller_load_verified=bool(
                native_admittance_node.get("controller_load_verified", False)
            ),
            controller_zero_verified=bool(
                native_admittance_node.get("controller_zero_verified", False)
            ),
            compliant_axis_verified=bool(
                native_admittance_node.get("compliant_axis_verified", False)
            ),
            parameters_verified=bool(
                native_admittance_node.get("parameters_verified", False)
            ),
            command_mode_verified=bool(
                native_admittance_node.get("command_mode_verified", False)
            ),
            max_command_buffer_count=int(
                native_admittance_node.get("max_command_buffer_count", 1)
            ),
            disable_sensor_on_stop=bool(
                native_admittance_node.get("disable_sensor_on_stop", True)
            ),
        ),
        safety=SafetyConfig(
            workspace_lower_m=tuple(workspace_lower),
            workspace_upper_m=tuple(workspace_upper),
            max_translation_step_m=action_limits.max_translation_step_m,
            max_yaw_step_rad=action_limits.max_yaw_step_rad,
            max_initial_down_tilt_rad=action_limits.max_initial_down_tilt_rad,
            command_speed_mm_s=float(safety_node["command_speed_mm_s"]),
            command_acc_mm_s2=float(safety_node["command_acc_mm_s2"]),
            stop_force_norm_n=float(safety_node["stop_force_norm_n"]),
            stop_torque_norm_nm=float(safety_node["stop_torque_norm_nm"]),
            stop_raw_force_norm_n=float(safety_node["stop_raw_force_norm_n"]),
            stop_raw_torque_norm_nm=float(safety_node["stop_raw_torque_norm_nm"]),
        ),
    )
    if (
        float(root.get("control_rate_hz", -1.0))
        != INSERTION_DEPLOYMENT_CONTRACT.control_rate_hz
    ):
        raise ValueError("deployment control rate does not match the trained policy")
    if config.robot.report_type != "real":
        raise ValueError("xArm deployment requires the real report stream")
    if config.torch_num_threads < 1:
        raise ValueError("torch_num_threads must be positive")
    if np.any(np.asarray(config.observation_noise.socket_position_step_std_m) < 0.0):
        raise ValueError("observation socket-position noise std must be non-negative")
    if config.contact_recovery.enabled:
        if (
            config.contact_recovery.contact_force_enter_n
            >= config.safety.stop_force_norm_n
        ):
            raise ValueError(
                "contact-recovery entry force must be below the processed-force "
                "emergency stop"
            )
        if (
            config.contact_recovery.lateral_force_stop_n
            >= config.safety.stop_force_norm_n
        ):
            raise ValueError(
                "contact-recovery lateral stop must be below the processed-force "
                "emergency stop"
            )
        max_step = max(config.safety.max_translation_step_m)
        if config.contact_recovery.max_inward_step_m > max_step:
            raise ValueError(
                "contact-recovery inward step exceeds the hardware translation cap"
            )
        if config.contact_recovery.unload_step_m > max_step:
            raise ValueError(
                "contact-recovery unload step exceeds the hardware translation cap"
            )
    for name, value in (
        ("command_speed_mm_s", config.safety.command_speed_mm_s),
        ("command_acc_mm_s2", config.safety.command_acc_mm_s2),
        ("stop_force_norm_n", config.safety.stop_force_norm_n),
        ("stop_torque_norm_nm", config.safety.stop_torque_norm_nm),
        ("stop_raw_force_norm_n", config.safety.stop_raw_force_norm_n),
        ("stop_raw_torque_norm_nm", config.safety.stop_raw_torque_norm_nm),
    ):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"safety.{name} must be positive and finite")
    if config.safety.stop_raw_force_norm_n >= config.wrench.hard_force_norm_n:
        raise ValueError("raw force stop must be below the wrench hard limit")
    if config.safety.stop_raw_torque_norm_nm >= config.wrench.hard_torque_norm_nm:
        raise ValueError("raw torque stop must be below the wrench hard limit")
    return config


__all__ = [
    "CalibrationConfig",
    "ContactRecoveryConfig",
    "DeploymentConfig",
    "NativeAdmittanceConfig",
    "ObservationNoiseConfig",
    "RobotConfig",
    "SafetyConfig",
    "load_deployment_config",
    "sha256_bytes",
]
