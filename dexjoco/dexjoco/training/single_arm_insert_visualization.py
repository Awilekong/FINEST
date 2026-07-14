from __future__ import annotations

import csv
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

_FORCE_COLORS = ((230, 75, 75), (70, 190, 95), (85, 145, 245))
_TORQUE_COLORS = ((245, 165, 55), (65, 205, 220), (225, 95, 220))
TRUE_SOCKET_COLOR = (35, 235, 85, 255)
OBSERVED_SOCKET_COLOR = (245, 55, 210, 255)

__all__ = [
    "EVAL_METRIC_FIELDS",
    "OBSERVED_SOCKET_COLOR",
    "TRUE_SOCKET_COLOR",
    "PolicyVideoOverlay",
    "add_socket_markers_to_scene",
    "close_writers",
    "metric_row",
    "open_writers",
    "plot_reward_curve",
    "socket_markers",
    "write_metrics",
]

EVAL_METRIC_FIELDS = (
    "policy",
    "episode",
    "step",
    "reward",
    "succeed",
    "is_success",
    "keypoint_dist",
    "tip_to_socket_xy",
    "tip_to_socket_z",
    "root_to_socket_xy",
    "root_to_socket_z",
    "peg_tilt_deg",
    "peg_angvel_norm",
    "peg_qacc_max",
    "pinch_to_grasp_dist",
    "finger_peg_max_penetration",
    "hand_socket_max_penetration",
    "peg_socket_max_penetration",
    "contact_count",
    "arm_tau_norm",
    "arm_tau_max_abs",
    "arm_tau_saturation_frac",
    "action_norm",
    "action_delta_norm",
    "step_wall_time",
    "mujoco_warning",
    "invalid_physics",
    "invalid_physics_reason",
    "controller_mode",
    "controller_preset",
    "safety_profile",
    "held_peg_mass",
    "held_peg_mass_scale",
    "gripper_hold_width",
    "gripper_stiffness",
    "gripper_damping",
    "gripper_force_limit",
    "physics_profile",
    "wrist_force_norm",
    "wrist_torque_norm",
    "reward_xy",
    "reward_z",
    "reward_action",
    "reward_action_gradient",
    "reward_engage_half",
    "reward_engage",
    "reward_success",
    "reward_force_limit",
)


class PolicyVideoOverlay:
    """Draw a bounded history of the exact normalized actor wrench input."""

    def __init__(self, *, frame_shape: tuple[int, int, int], clip_obs: float, fps: int):
        height, width, _ = frame_shape
        self._clip_obs = max(float(clip_obs), 1.0e-6)
        self._history = deque(maxlen=max(1, int(round(2.0 * fps))))
        self._panel_width = min(226, max(180, width - 24))
        self._panel_height = min(206, max(160, height - 24))
        self._left = width - self._panel_width - 12
        self._top = 12
        self._panel = self._make_panel()

    @property
    def wrench_history(self) -> np.ndarray:
        if not self._history:
            return np.zeros((0, 6), dtype=np.float32)
        return np.stack(self._history).astype(np.float32, copy=False)

    def reset(self) -> None:
        self._history.clear()

    def append_wrench(self, wrench: np.ndarray | None) -> None:
        if wrench is None:
            return
        values = np.asarray(wrench, dtype=np.float32).reshape(6)
        self._history.append(values.copy())

    def _make_panel(self) -> np.ndarray:
        image = Image.new("RGB", (self._panel_width, self._panel_height), (18, 18, 18))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, self._panel_width - 1, self._panel_height - 1), outline=(90, 90, 90))
        split = self._panel_height // 2
        draw.line((0, split, self._panel_width, split), fill=(90, 90, 90))
        draw.text((6, 4), "actor force (normalized)", fill=(225, 225, 225))
        draw.text((6, split + 4), "actor torque (normalized)", fill=(225, 225, 225))
        for index, (label, color) in enumerate(zip(("Fx", "Fy", "Fz"), _FORCE_COLORS)):
            draw.text((self._panel_width - 68 + index * 22, 4), label, fill=color)
        for index, (label, color) in enumerate(zip(("Tx", "Ty", "Tz"), _TORQUE_COLORS)):
            draw.text((self._panel_width - 68 + index * 22, split + 4), label, fill=color)
        draw.ellipse((6, 20, 12, 26), fill=TRUE_SOCKET_COLOR[:3])
        draw.text((15, 18), "true", fill=TRUE_SOCKET_COLOR[:3])
        draw.ellipse((48, 20, 54, 26), fill=OBSERVED_SOCKET_COLOR[:3])
        draw.text((57, 18), "observed", fill=OBSERVED_SOCKET_COLOR[:3])
        for top, bottom in self._plot_boxes():
            zero = (top + bottom) // 2
            draw.line((6, zero, self._panel_width - 7, zero), fill=(80, 80, 80))
        return np.asarray(image)

    def _plot_boxes(self) -> tuple[tuple[int, int], tuple[int, int]]:
        split = self._panel_height // 2
        return ((31, split - 7), (split + 22, self._panel_height - 7))

    def _draw_series(
        self,
        frame: np.ndarray,
        values: np.ndarray,
        colors: tuple[tuple[int, int, int], ...],
        top: int,
        bottom: int,
    ) -> None:
        if values.shape[0] == 0:
            return
        plot_left = self._left + 6
        plot_right = self._left + self._panel_width - 7
        xs = np.arange(plot_left, plot_right + 1, dtype=np.int32)
        sample_xs = np.linspace(plot_left, plot_right, values.shape[0])
        for index, color in enumerate(colors):
            normalized = np.clip(values[:, index], -self._clip_obs, self._clip_obs)
            sample_ys = bottom - (normalized + self._clip_obs) / (2.0 * self._clip_obs) * (bottom - top)
            ys = np.rint(np.interp(xs, sample_xs, sample_ys)).astype(np.int32)
            ys = np.clip(ys, top, bottom)
            frame[ys, xs] = color
            frame[np.clip(ys + 1, top, bottom), xs] = color

    def apply(self, frame: np.ndarray) -> np.ndarray:
        output = np.asarray(frame)
        if not output.flags.writeable:
            output = output.copy()
        bottom = self._top + self._panel_height
        right = self._left + self._panel_width
        output[self._top : bottom, self._left : right] = self._panel
        history = self.wrench_history
        force_box, torque_box = self._plot_boxes()
        self._draw_series(
            output,
            history[:, :3],
            _FORCE_COLORS,
            self._top + force_box[0],
            self._top + force_box[1],
        )
        self._draw_series(
            output,
            history[:, 3:],
            _TORQUE_COLORS,
            self._top + torque_box[0],
            self._top + torque_box[1],
        )
        return output


def socket_markers(
    *,
    true_position: np.ndarray,
    observed_position: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    size = np.full((3,), 0.0015, dtype=np.float64)
    return (
        {
            "type": mujoco.mjtGeom.mjGEOM_SPHERE,
            "size": size,
            "pos": true_position,
            "rgba": np.asarray(TRUE_SOCKET_COLOR, dtype=np.float32) / 255.0,
        },
        {
            "type": mujoco.mjtGeom.mjGEOM_SPHERE,
            "size": size,
            "pos": observed_position,
            "rgba": np.asarray(OBSERVED_SOCKET_COLOR, dtype=np.float32) / 255.0,
        },
    )


def add_socket_markers_to_scene(
    scene: mujoco.MjvScene,
    *,
    true_position: np.ndarray,
    observed_position: np.ndarray,
) -> None:
    """Append the shared socket marker descriptions to an MjvScene."""
    markers = socket_markers(
        true_position=true_position,
        observed_position=observed_position,
    )
    if scene.ngeom + len(markers) > scene.maxgeom:
        raise RuntimeError(f"Ran out of geoms. maxgeom: {scene.maxgeom}")
    for marker in markers:
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            marker["type"],
            marker["size"],
            np.asarray(marker["pos"], dtype=np.float64),
            np.eye(3, dtype=np.float64).reshape(9),
            marker["rgba"],
        )
        scene.ngeom += 1


def metric_row(
    policy: str,
    episode: int,
    step: int,
    reward: float,
    info: dict[str, Any],
) -> dict[str, Any]:
    return {
        "policy": policy,
        "episode": episode,
        "step": step,
        "reward": float(reward),
        "succeed": bool(info.get("succeed", False)),
        "is_success": bool(info.get("is_success", info.get("succeed", False))),
        "keypoint_dist": float(info.get("keypoint_dist", np.nan)),
        "tip_to_socket_xy": float(info.get("tip_to_socket_xy", np.nan)),
        "tip_to_socket_z": float(info.get("tip_to_socket_z", np.nan)),
        "root_to_socket_xy": float(info.get("root_to_socket_xy", np.nan)),
        "root_to_socket_z": float(info.get("root_to_socket_z", np.nan)),
        "peg_tilt_deg": float(info.get("peg_tilt_deg", np.nan)),
        "peg_angvel_norm": float(info.get("peg_angvel_norm", np.nan)),
        "peg_qacc_max": float(info.get("peg_qacc_max", np.nan)),
        "pinch_to_grasp_dist": float(info.get("pinch_to_grasp_dist", np.nan)),
        "finger_peg_max_penetration": float(info.get("finger_peg_max_penetration", np.nan)),
        "hand_socket_max_penetration": float(info.get("hand_socket_max_penetration", np.nan)),
        "peg_socket_max_penetration": float(info.get("peg_socket_max_penetration", np.nan)),
        "contact_count": int(info.get("contact_count", 0)),
        "arm_tau_norm": float(info.get("arm_tau_norm", np.nan)),
        "arm_tau_max_abs": float(info.get("arm_tau_max_abs", np.nan)),
        "arm_tau_saturation_frac": float(info.get("arm_tau_saturation_frac", np.nan)),
        "action_norm": float(info.get("action_norm", np.nan)),
        "action_delta_norm": float(info.get("action_delta_norm", np.nan)),
        "step_wall_time": float(info.get("step_wall_time", np.nan)),
        "mujoco_warning": bool(info.get("mujoco_warning", False)),
        "invalid_physics": bool(info.get("invalid_physics", False)),
        "invalid_physics_reason": info.get("invalid_physics_reason", ""),
        "controller_mode": info.get("controller_mode", ""),
        "controller_preset": info.get("controller_preset", ""),
        "safety_profile": info.get("safety_profile", ""),
        "held_peg_mass": float(info.get("held_peg_mass", np.nan)),
        "held_peg_mass_scale": float(info.get("held_peg_mass_scale", np.nan)),
        "gripper_hold_width": float(info.get("gripper_hold_width", np.nan)),
        "gripper_stiffness": float(info.get("gripper_stiffness", np.nan)),
        "gripper_damping": float(info.get("gripper_damping", np.nan)),
        "gripper_force_limit": float(info.get("gripper_force_limit", np.nan)),
        "physics_profile": info.get("physics_profile", ""),
        "wrist_force_norm": float(info.get("wrist_force_norm", np.nan)),
        "wrist_torque_norm": float(info.get("wrist_torque_norm", np.nan)),
        "reward_xy": float(info.get("reward_xy", np.nan)),
        "reward_z": float(info.get("reward_z", np.nan)),
        "reward_action": float(info.get("reward_action", np.nan)),
        "reward_action_gradient": float(info.get("reward_action_gradient", np.nan)),
        "reward_engage_half": float(info.get("reward_engage_half", np.nan)),
        "reward_engage": float(info.get("reward_engage", np.nan)),
        "reward_success": float(info.get("reward_success", np.nan)),
        "reward_force_limit": float(info.get("reward_force_limit", np.nan)),
    }


def write_metrics(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    with (output_dir / "eval_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EVAL_METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def plot_reward_curve(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 4.5))
    for policy in sorted({row["policy"] for row in rows}):
        policy_rows = [row for row in rows if row["policy"] == policy]
        rewards = np.asarray([row["reward"] for row in policy_rows], dtype=np.float64)
        if rewards.size == 0:
            continue
        plt.plot(np.arange(rewards.size), np.cumsum(rewards), label=policy)
    plt.xlabel("Step")
    plt.ylabel("Cumulative reward")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "reward_curve.png", dpi=150)
    plt.close()


def open_writers(
    output_dir: Path,
    policy_name: str,
    cameras: Sequence[str],
    fps: int,
) -> dict[str, Any]:
    writers: dict[str, Any] = {}
    try:
        for camera in cameras:
            writers[camera] = imageio.get_writer(
                output_dir / f"{policy_name}_{camera}.mp4",
                fps=fps,
            )
    except BaseException:
        try:
            close_writers(writers)
        except BaseException:
            pass
        raise
    return writers


def close_writers(writers: dict[str, Any]) -> None:
    first_error: BaseException | None = None
    for writer in writers.values():
        try:
            writer.close()
        except BaseException as exc:
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error
