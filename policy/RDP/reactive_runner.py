"""ROS-free port of the upstream RDP RealRunner reactive inference state machine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from policy.RDP.contract import ImageTransform, RdpContract
from policy.RDP.conversion import _letterbox_rgb, quaternion_wxyz_to_pose_9d
from policy.RDP.rdp_training.reactive_diffusion_policy.common.action_utils import (
    absolute_actions_to_relative_actions,
    relative_actions_to_absolute_actions,
)
from policy.RDP.rdp_training.reactive_diffusion_policy.common.ensemble import (
    EnsembleBuffer,
)
from policy.RDP.rdp_training.reactive_diffusion_policy.common.space_utils import (
    ortho6d_to_rotation_matrix,
)

GRIPPER_WIDTH_MAX_M = 0.08
GRIPPER_OBSERVATION_TOLERANCE_M = 1.0e-4


@dataclass(frozen=True)
class ReactiveRunnerConfig:
    """Timing values expressed in InsertJoco's 50 Hz control steps."""

    control_fps: int = 50
    inference_fps: float = 12.5
    n_obs_steps: int = 2
    obs_temporal_downsample_ratio: int = 4
    dataset_obs_temporal_downsample_ratio: int = 4
    tcp_action_update_interval: int = 32
    gripper_action_update_interval: int = 32
    latency_step: int = 8
    gripper_latency_step: int = 17
    action_interpolation_ratio: int = 1
    downsample_extended_obs: bool = False

    def validate(self) -> None:
        values = {
            "control_fps": self.control_fps,
            "inference_fps": self.inference_fps,
            "n_obs_steps": self.n_obs_steps,
            "obs_temporal_downsample_ratio": (
                self.obs_temporal_downsample_ratio
            ),
            "dataset_obs_temporal_downsample_ratio": (
                self.dataset_obs_temporal_downsample_ratio
            ),
            "tcp_action_update_interval": self.tcp_action_update_interval,
            "gripper_action_update_interval": (
                self.gripper_action_update_interval
            ),
        }
        if any(float(value) <= 0 for value in values.values()):
            raise ValueError(f"RDP runner values must be positive: {values}")
        ratio = self.control_fps / self.inference_fps
        if not float(ratio).is_integer():
            raise ValueError("control_fps / inference_fps must be an integer")
        if self.latency_step < 0 or self.gripper_latency_step < 0:
            raise ValueError("RDP latency steps must be non-negative")
        if self.action_interpolation_ratio != 1:
            raise ValueError(
                "InsertJoco RDP currently preserves upstream interpolation ratio 1"
            )
        for name, interval in (
            ("tcp_action_update_interval", self.tcp_action_update_interval),
            (
                "gripper_action_update_interval",
                self.gripper_action_update_interval,
            ),
        ):
            if interval % self.steps_per_inference != 0:
                raise ValueError(
                    f"{name} must be divisible by steps_per_inference"
                )

    @property
    def steps_per_inference(self) -> int:
        return int(self.control_fps / self.inference_fps)


def _stack_last_n(values: list[np.ndarray], n_steps: int) -> np.ndarray:
    """Match RealRobotEnvironment.stack_last_n_obs padding exactly."""

    if not values:
        raise ValueError("Cannot stack an empty observation history")
    result = np.zeros((n_steps, *values[-1].shape), dtype=values[-1].dtype)
    start_index = -min(n_steps, len(values))
    result[start_index:] = np.asarray(values[start_index:])
    if n_steps > len(values):
        result[:start_index] = result[start_index]
    return result


class ObservationHistory:
    """Provide the same newest-first downsampling used by upstream get_obs."""

    def __init__(self, max_steps: int = 256) -> None:
        self._values: deque[dict[str, np.ndarray]] = deque(maxlen=max_steps)

    def clear(self) -> None:
        self._values.clear()

    def append(self, value: dict[str, np.ndarray]) -> None:
        self._values.append(
            {
                key: np.asarray(item).copy()
                for key, item in value.items()
            }
        )

    def get_obs(
        self,
        obs_steps: int,
        temporal_downsample_ratio: int,
    ) -> dict[str, np.ndarray]:
        if not self._values:
            raise ValueError("RDP observation history is empty")
        newest_to_oldest = list(reversed(self._values))[
            : obs_steps * temporal_downsample_ratio
        ]
        selected = newest_to_oldest[::temporal_downsample_ratio][:obs_steps]
        selected.reverse()
        return {
            key: _stack_last_n(
                [observation[key] for observation in selected],
                obs_steps,
            )
            for key in selected[0]
        }


def benchmark_observation_to_rdp(
    observation: dict[str, Any],
    *,
    image_transform: ImageTransform,
    nominal_gripper_width: float,
    image_mapping: dict[str, str],
    contract: RdpContract,
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Map raw benchmark fields to the exact arrays used by RDP training."""

    state = observation.get("state")
    images = observation.get("images")
    if not isinstance(state, dict) or not isinstance(images, dict):
        raise TypeError("RDP requires benchmark state and images mappings")
    try:
        position = np.asarray(state["eef_pos"], dtype=np.float32).reshape(1, 3)
        quaternion = np.asarray(
            state["eef_quat_wxyz"], dtype=np.float32
        ).reshape(1, 4)
        wrench = np.asarray(
            state["wrist_wrench_processed"], dtype=np.float32
        ).reshape(6)
        gripper_width = (
            np.asarray(state["gripper_width"], dtype=np.float32).reshape(1)
            if contract.task_mode == "grasp_then_insert"
            else np.asarray([nominal_gripper_width], dtype=np.float32)
        )
        external = np.asarray(images[image_mapping["external_img"]])
        wrist = np.asarray(images[image_mapping["left_wrist_img"]])
    except KeyError as error:
        raise ValueError(
            f"RDP benchmark observation is missing {error.args[0]!r}"
        ) from error
    if external.dtype != np.uint8 or wrist.dtype != np.uint8:
        raise ValueError("RDP benchmark RGB images must be uint8")
    raw_gripper_width = gripper_width.copy()
    if not np.isfinite(raw_gripper_width).all():
        raise ValueError(
            "RDP gripper observation contains NaN or Inf: "
            f"{raw_gripper_width.tolist()!r}"
        )
    if (
        np.any(raw_gripper_width < -GRIPPER_OBSERVATION_TOLERANCE_M)
        or np.any(
            raw_gripper_width
            > GRIPPER_WIDTH_MAX_M + GRIPPER_OBSERVATION_TOLERANCE_M
        )
    ):
        raise ValueError(
            "RDP gripper observation exceeds the mechanical range "
            f"[0.0, {GRIPPER_WIDTH_MAX_M}] with tolerance "
            f"{GRIPPER_OBSERVATION_TOLERANCE_M}: "
            f"{raw_gripper_width.tolist()!r}"
        )
    gripper_width = np.clip(
        raw_gripper_width,
        0.0,
        GRIPPER_WIDTH_MAX_M,
    ).astype(np.float32, copy=False)
    if diagnostics is not None:
        diagnostics.update(
            {
                "observed_gripper_width_raw": float(raw_gripper_width[0]),
                "observed_gripper_width": float(gripper_width[0]),
                "observed_gripper_width_clipped": bool(
                    gripper_width[0] != raw_gripper_width[0]
                ),
            }
        )
    return {
        "external_img": _letterbox_rgb(external, image_transform),
        "left_wrist_img": _letterbox_rgb(wrist, image_transform),
        "left_robot_tcp_pose": quaternion_wxyz_to_pose_9d(
            position, quaternion
        )[0],
        "left_robot_gripper_width": gripper_width,
        "left_robot_tcp_wrench": wrench,
    }


def preprocess_policy_observation(
    observation: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Match RealRunner.pre_process_obs for one relative-action arm."""

    absolute_pose = observation["left_robot_tcp_pose"].copy()
    base_absolute_action = absolute_pose[-1].copy()
    relative_pose = absolute_actions_to_relative_actions(
        absolute_pose,
        base_absolute_action=base_absolute_action,
    )
    processed = {
        "external_img": np.moveaxis(
            observation["external_img"].astype(np.float32) / 255.0,
            -1,
            1,
        ),
        "left_wrist_img": np.moveaxis(
            observation["left_wrist_img"].astype(np.float32) / 255.0,
            -1,
            1,
        ),
        "left_robot_tcp_pose": relative_pose,
        "left_robot_gripper_width": observation[
            "left_robot_gripper_width"
        ].copy(),
        "left_robot_tcp_wrench": observation[
            "left_robot_tcp_wrench"
        ].copy(),
    }
    return processed, base_absolute_action


def latent_action_with_runner_fields(
    latent_action: np.ndarray,
    *,
    base_absolute_action: np.ndarray,
    n_obs_steps: int,
    dataset_obs_temporal_downsample_ratio: int,
) -> np.ndarray:
    """Append the same absolute base and extended-observation step as RealRunner."""

    action = np.asarray(latent_action)
    if action.ndim != 2:
        raise ValueError("RDP latent action must have shape (T, D)")
    base = np.asarray(base_absolute_action)[None].repeat(action.shape[0], axis=0)
    first_step = n_obs_steps * dataset_obs_temporal_downsample_ratio
    extended_steps = np.arange(
        first_step,
        action.shape[0] + first_step,
        dtype=action.dtype,
    )[:, None]
    return np.concatenate((action, base, extended_steps), axis=-1)


def split_latent_buffer_action(
    value: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Undo RealRunner's latent buffer packing for a single 9D TCP arm."""

    packed = np.asarray(value)
    if packed.ndim != 1 or packed.shape[0] <= 10:
        raise ValueError("Invalid packed RDP latent buffer action")
    extended_obs_step = int(packed[-1])
    base_absolute_action = packed[-10:-1].copy()
    latent_action = packed[:-10].copy()
    return latent_action, base_absolute_action, extended_obs_step


def decoded_relative_to_absolute(
    decoded_action: np.ndarray,
    base_absolute_action: np.ndarray,
) -> np.ndarray:
    return relative_actions_to_absolute_actions(
        np.asarray(decoded_action),
        np.asarray(base_absolute_action),
    )


def absolute_target_to_insertjoco_delta(
    target_action: np.ndarray,
    current_pose_9d: np.ndarray,
    *,
    position_threshold: np.ndarray,
    yaw_threshold: float,
    current_commanded_yaw: float | None = None,
    tcp_position_clip: np.ndarray | None = None,
    tcp_rotation_clip: np.ndarray | None = None,
) -> np.ndarray:
    """Replace only RealRunner's absolute robot-command hardware boundary."""

    target = np.asarray(target_action, dtype=np.float64)
    current = np.asarray(current_pose_9d, dtype=np.float64)
    if target.shape != (10,) or current.shape != (9,):
        raise ValueError("RDP target/current pose shapes must be (10,) and (9,)")
    target_position = target[:3].copy()
    if tcp_position_clip is not None:
        target_position = np.clip(
            target_position,
            tcp_position_clip[0],
            tcp_position_clip[1],
        )
    target_rotation = ortho6d_to_rotation_matrix(target[None, 3:9])[0]
    current_rotation = ortho6d_to_rotation_matrix(current[None, 3:9])[0]
    target_euler = Rotation.from_matrix(target_rotation).as_euler("xyz")
    current_euler = Rotation.from_matrix(current_rotation).as_euler("xyz")
    if tcp_rotation_clip is not None:
        target_euler = np.clip(
            target_euler,
            tcp_rotation_clip[0],
            tcp_rotation_clip[1],
        )
    yaw_reference = (
        current_euler[2]
        if current_commanded_yaw is None
        else float(current_commanded_yaw)
    )
    yaw_delta = (
        target_euler[2] - yaw_reference + np.pi
    ) % (2.0 * np.pi) - np.pi
    action = np.zeros(6, dtype=np.float32)
    action[:3] = (target_position - current[:3]) / np.asarray(
        position_threshold, dtype=np.float64
    )
    action[5] = yaw_delta / float(yaw_threshold)
    if not np.isfinite(action).all():
        raise ValueError("Adapted InsertJoco action contains NaN or Inf")
    return action


def pose9_yaw(pose_9d: np.ndarray) -> float:
    pose = np.asarray(pose_9d, dtype=np.float64)
    if pose.shape != (9,):
        raise ValueError("RDP TCP pose must have shape (9,)")
    rotation = ortho6d_to_rotation_matrix(pose[None, 3:9])[0]
    return float(Rotation.from_matrix(rotation).as_euler("xyz")[2])


__all__ = [
    "EnsembleBuffer",
    "ObservationHistory",
    "ReactiveRunnerConfig",
    "absolute_target_to_insertjoco_delta",
    "benchmark_observation_to_rdp",
    "decoded_relative_to_absolute",
    "latent_action_with_runner_fields",
    "pose9_yaw",
    "preprocess_policy_observation",
    "split_latent_buffer_action",
]
