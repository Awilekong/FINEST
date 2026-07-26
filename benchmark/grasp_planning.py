"""Deterministic table-grasp initialization for grasp-then-insert demos."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Any, Mapping

import numpy as np
from scipy.spatial.transform import Rotation as R


class PlanningFailure(RuntimeError):
    """A recoverable demonstration attempt failure."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(detail or reason)
        self.reason = str(reason)
        self.detail = str(detail or reason)


class DemonstrationPhase(IntEnum):
    APPROACH = 0
    DESCEND = 1
    CLOSE = 2
    LIFT = 3
    TRANSFER = 4
    HANDOFF = 5
    INSERT = 6


PHASE_NAMES = {int(phase): phase.name.lower() for phase in DemonstrationPhase}

DEFAULT_GRASP_PLANNING = {
    "table_anchor_xy": (-0.10, -0.16),
    "placement_xy_jitter_m": 0.01,
    "placement_yaw_jitter_deg": 5.0,
    "placement_clearance_m": 0.001,
    "placement_settle_steps": 25,
    "pregrasp_clearance_m": 0.08,
    "lift_clearance_m": 0.08,
    "max_translation_speed_m_s": 0.10,
    "max_yaw_speed_rad_s": 0.5,
    "close_duration_s": 0.6,
    "dwell_duration_s": 0.4,
    "grasp_alignment_steps": 60,
    "handoff_settle_steps": 250,
    "max_planning_steps": 800,
    "stability_window_steps": 10,
    "position_tolerance_m": 0.003,
    "hand_orientation_tolerance_deg": 15.0,
    "orientation_tolerance_deg": 2.0,
    "placement_tilt_tolerance_deg": 5.0,
    "minimum_lift_m": 0.02,
}


@dataclass(frozen=True)
class PlannedStep:
    action: np.ndarray
    phase: DemonstrationPhase
    target_position: np.ndarray | None = None
    target_yaw: float | None = None


@dataclass(frozen=True)
class HandoffTarget:
    hand_position: np.ndarray
    hand_quaternion_wxyz: np.ndarray
    hand_yaw: float
    peg_position: np.ndarray
    peg_quaternion_wxyz: np.ndarray
    hand_to_peg_position: np.ndarray
    hand_to_peg_rotation: R


def _wrap_angle(value: float) -> float:
    return float((value + np.pi) % (2.0 * np.pi) - np.pi)


def _yaw(rotation: R) -> float:
    matrix = rotation.as_matrix()
    return float(math.atan2(matrix[1, 0], matrix[0, 0]))


def _minimum_jerk(value: np.ndarray) -> np.ndarray:
    return 10.0 * value**3 - 15.0 * value**4 + 6.0 * value**5


class GraspThenInsertAdapter:
    """Own benchmark-only staging while leaving the RL environment unchanged."""

    _SAFETY_FIELDS = (
        "_invalid_physics_qacc_threshold",
        "_invalid_finger_peg_penetration",
        "_invalid_peg_socket_penetration",
        "_invalid_peg_tilt_deg",
        "_invalid_pinch_to_grasp",
    )

    def __init__(self, env: Any, config: Mapping[str, Any]) -> None:
        self.env = env
        self.config = {**DEFAULT_GRASP_PLANNING, **dict(config)}
        self.target: HandoffTarget | None = None
        self._saved_runtime: dict[str, Any] = {}
        self._table_top = 0.0
        self._table_peg_position = np.zeros((3,), dtype=np.float64)
        self._table_peg_quaternion = np.asarray(
            [1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
        self._handoff_ready_streak = 0
        self._validate_environment()

    def _validate_environment(self) -> None:
        required = (
            "_model",
            "_data",
            "_random",
            "_peg_body_id",
            "_peg_qpos_adr",
            "_peg_qvel_adr",
            "_table_geom_id",
            "_mocap_ids",
            "_gripper_hold_width",
            "_rl_pregrasp_width",
            "_pos_action_threshold",
            "_rot_action_threshold",
            "_solve_ik_to_site_pose",
            "_set_free_joint_pose",
            "_compute_observation",
        )
        missing = [name for name in required if not hasattr(self.env, name)]
        if missing:
            raise ValueError(
                "grasp_then_insert requires the regular single-arm MuJoCo "
                f"environment; missing capabilities: {missing}"
            )
        snapshot = self.env.rollout_snapshot()
        if snapshot.task_id != "regular_insert":
            raise ValueError(
                "grasp_then_insert currently supports task_id='regular_insert' only"
            )
        asset = getattr(self.env, "_asset", None)
        if asset is not None and str(asset.family) not in {
            "circular",
            "regular_polygon",
        }:
            raise ValueError(
                "grasp_then_insert supports only circular/regular_polygon assets"
            )

    def _capture_target(self) -> HandoffTarget:
        snapshot = self.env.rollout_snapshot()
        hand_position = np.asarray(snapshot.eef_pos, dtype=np.float64)
        hand_quaternion = np.asarray(snapshot.eef_quat_wxyz, dtype=np.float64)
        peg_position = np.asarray(snapshot.held_pose_wxyz[:3], dtype=np.float64)
        peg_quaternion = np.asarray(snapshot.held_pose_wxyz[3:], dtype=np.float64)
        hand_rotation = R.from_quat(hand_quaternion, scalar_first=True)
        peg_rotation = R.from_quat(peg_quaternion, scalar_first=True)
        return HandoffTarget(
            hand_position=hand_position.copy(),
            hand_quaternion_wxyz=hand_quaternion.copy(),
            hand_yaw=float(self.env._current_yaw),
            peg_position=peg_position.copy(),
            peg_quaternion_wxyz=peg_quaternion.copy(),
            hand_to_peg_position=hand_rotation.inv().apply(
                peg_position - hand_position
            ),
            hand_to_peg_rotation=hand_rotation.inv() * peg_rotation,
        )

    def _capture_runtime(self) -> None:
        self._saved_runtime = {
            "random_state": self.env._random.get_state(),
            "episode_bias": deepcopy(self.env._observation_episode_bias),
            "step_noise": deepcopy(self.env._observation_step_noise),
            "fixed_pos_obs_noise": self.env._fixed_pos_obs_noise.copy(),
            "gripper_hold_width": float(self.env._gripper_hold_width),
            "peg_gravcomp": float(
                self.env._model.body_gravcomp[self.env._peg_body_id]
            ),
            "max_episode_steps": int(self.env._max_episode_steps),
            "pos_action_bounds": self.env._pos_action_bounds.copy(),
            "safety": {
                name: float(getattr(self.env, name)) for name in self._SAFETY_FIELDS
            },
        }

    def _table_surface_height(self) -> float:
        geom_id = int(self.env._table_geom_id)
        geom_type = int(self.env._model.geom_type[geom_id])
        # MuJoCo plane=0 and box=6. The standard scene uses a box table visual.
        half_height = (
            float(self.env._model.geom_size[geom_id, 2]) if geom_type == 6 else 0.0
        )
        return float(self.env._data.geom_xpos[geom_id, 2] + half_height)

    def _stage_table_state(self, seed: int) -> tuple[np.ndarray, float]:
        import mujoco

        if self.target is None:
            raise RuntimeError("handoff target was not captured")
        rng = np.random.default_rng(np.random.SeedSequence((int(seed), 0x47524153)))
        anchor = np.asarray(self.config["table_anchor_xy"], dtype=np.float64)
        jitter = float(self.config["placement_xy_jitter_m"])
        xy = anchor + rng.uniform(-jitter, jitter, size=2)
        yaw_jitter = np.deg2rad(float(self.config["placement_yaw_jitter_deg"]))
        peg_yaw = _wrap_angle(_yaw(R.from_quat(
            self.target.peg_quaternion_wxyz, scalar_first=True
        )) + float(rng.uniform(-yaw_jitter, yaw_jitter)))
        peg_rotation = R.from_euler("z", peg_yaw)
        peg_quaternion = peg_rotation.as_quat(scalar_first=True)
        self._table_top = self._table_surface_height()
        tip_local_z = float(self.env._model.site_pos[self.env.peg_tip_site_id, 2])
        peg_position = np.asarray(
            [
                xy[0],
                xy[1],
                self._table_top
                + float(self.config["placement_clearance_m"])
                - tip_local_z,
            ],
            dtype=np.float64,
        )
        self.env._model.body_gravcomp[self.env._peg_body_id] = 0.0
        self.env._set_free_joint_pose(
            self.env._peg_qpos_adr,
            self.env._peg_qvel_adr,
            peg_position,
            peg_quaternion,
        )
        self.env._peg_ori_pose = np.concatenate((peg_position, peg_quaternion))
        mujoco.mj_forward(self.env._model, self.env._data)

        hand_rotation = peg_rotation * self.target.hand_to_peg_rotation.inv()
        grasp_position = peg_position - hand_rotation.apply(
            self.target.hand_to_peg_position
        )
        grasp_quaternion = hand_rotation.as_quat(scalar_first=True)
        pregrasp_position = grasp_position + np.asarray(
            [0.0, 0.0, float(self.config["pregrasp_clearance_m"])],
            dtype=np.float64,
        )
        self.env._reset_single_robot_pregrasp()
        if not self.env._solve_ik_to_site_pose(pregrasp_position, grasp_quaternion):
            raise PlanningFailure("ik_failed", "table pregrasp IK did not converge")
        self.env._current_yaw = _yaw(hand_rotation)
        self.env._gripper_hold_width = float(self.env._rl_pregrasp_width)

        for name in self._SAFETY_FIELDS:
            setattr(self.env, name, np.inf)
        self.env._pos_action_bounds[:] = np.inf
        self.env._max_episode_steps = int(self.config["max_planning_steps"])
        self.env.env_step = 0
        self.env._actions[:] = 0.0
        self.env._prev_actions[:] = 0.0
        self.env._success_started = False
        self.env._success_counter = 0
        self.env._reset_velocity_buffers()
        self.env._reset_wrist_wrench()

        settle_steps = int(self.config["placement_settle_steps"])
        positions: list[np.ndarray] = []
        for _ in range(settle_steps):
            tau = self.env._compute_arm_torque(reset_controller=True)
            self.env._data.ctrl[self.env._panda_ctrl_ids["single"]] = tau
            self.env._set_gripper_width("single", self.env._rl_pregrasp_width)
            mujoco.mj_step(self.env._model, self.env._data)
            positions.append(self.env._data.xpos[self.env._peg_body_id].copy())
        mujoco.mj_forward(self.env._model, self.env._data)
        if len(positions) >= 2:
            drift = float(np.linalg.norm(positions[-1] - positions[-min(10, len(positions))]))
            if drift > float(self.config["position_tolerance_m"]):
                raise PlanningFailure(
                    "placement_unstable", f"table placement drifted {drift:.6f} m"
                )
        peg_up = self.env._data.xmat[self.env._peg_body_id].reshape(3, 3)[:, 2]
        tilt = float(np.rad2deg(np.arccos(np.clip(peg_up[2], -1.0, 1.0))))
        if tilt > float(self.config["placement_tilt_tolerance_deg"]):
            raise PlanningFailure(
                "placement_unstable", f"table placement tilt is {tilt:.3f} deg"
            )
        self._table_peg_position = self.env._data.xpos[self.env._peg_body_id].copy()
        self._table_peg_quaternion = self.env._data.xquat[
            self.env._peg_body_id
        ].copy()
        self.env.env_step = 0
        self.env._actions[:] = 0.0
        self.env._prev_actions[:] = 0.0
        self.env._reset_velocity_buffers()
        self.env._reset_wrist_wrench()
        return grasp_position, self.env._current_yaw

    def _segment(
        self,
        start_position: np.ndarray,
        end_position: np.ndarray,
        start_yaw: float,
        end_yaw: float,
        gripper_start: float,
        gripper_end: float,
        phase: DemonstrationPhase,
        applied: np.ndarray,
        *,
        minimum_steps: int = 1,
    ) -> tuple[list[PlannedStep], np.ndarray]:
        dt = float(self.env.control_dt)
        distance = float(np.linalg.norm(end_position - start_position))
        yaw_distance = abs(_wrap_angle(end_yaw - start_yaw))
        count = max(
            int(minimum_steps),
            int(math.ceil(distance / (float(self.config["max_translation_speed_m_s"]) * dt))),
            int(math.ceil(yaw_distance / (float(self.config["max_yaw_speed_rad_s"]) * dt))),
        )
        progress = _minimum_jerk(np.linspace(0.0, 1.0, count + 1)[1:])
        result: list[PlannedStep] = []
        previous_position = np.asarray(start_position, dtype=np.float64)
        previous_yaw = float(start_yaw)
        alpha = float(self.env._ema_factor)
        pos_scale = np.asarray(self.env._pos_action_threshold, dtype=np.float64)
        yaw_scale = float(self.env._rot_action_threshold[2])
        for value in progress:
            position = start_position + value * (end_position - start_position)
            yaw = _wrap_angle(start_yaw + value * _wrap_angle(end_yaw - start_yaw))
            desired = np.zeros((6,), dtype=np.float64)
            desired[:3] = (position - previous_position) / pos_scale
            desired[5] = _wrap_angle(yaw - previous_yaw) / yaw_scale
            command = (
                (desired - (1.0 - alpha) * applied) / alpha
                if self.env._action_ema_enabled
                else desired
            )
            command = np.clip(command, -1.0, 1.0)
            applied = (
                alpha * command + (1.0 - alpha) * applied
                if self.env._action_ema_enabled
                else command.copy()
            )
            gripper = gripper_start + float(value) * (gripper_end - gripper_start)
            result.append(
                PlannedStep(
                    action=np.asarray([*command, gripper], dtype=np.float32),
                    phase=phase,
                    target_position=np.asarray(position, dtype=np.float64),
                    target_yaw=float(yaw),
                )
            )
            previous_position = position
            previous_yaw = yaw
        return result, applied

    def prepare(self, seed: int) -> list[PlannedStep]:
        grasp_position, grasp_yaw = self.stage_for_policy(seed)
        return self._planned_steps(grasp_position, grasp_yaw)

    def stage_for_policy(self, seed: int) -> tuple[np.ndarray, float]:
        """Create a table-start episode without generating expert actions."""

        self.target = self._capture_target()
        self._capture_runtime()
        return self._stage_table_state(seed)

    def _planned_steps(
        self, grasp_position: np.ndarray, grasp_yaw: float
    ) -> list[PlannedStep]:
        start = self.env._data.site_xpos[self.env.pinch_site_id].copy()
        start_yaw = float(self.env._current_yaw)
        open_width = float(self.env._rl_pregrasp_width)
        closed_width = float(self._saved_runtime["gripper_hold_width"])
        applied = np.zeros((6,), dtype=np.float64)
        steps: list[PlannedStep] = []

        approach = grasp_position + np.asarray(
            [0.0, 0.0, float(self.config["pregrasp_clearance_m"])]
        )
        segment, applied = self._segment(
            start, approach, start_yaw, grasp_yaw, open_width, open_width,
            DemonstrationPhase.APPROACH, applied,
        )
        steps.extend(segment)
        segment, applied = self._segment(
            approach, grasp_position, grasp_yaw, grasp_yaw, open_width, open_width,
            DemonstrationPhase.DESCEND, applied,
        )
        steps.extend(segment)
        segment, applied = self._segment(
            grasp_position, grasp_position, grasp_yaw, grasp_yaw,
            open_width, open_width, DemonstrationPhase.DESCEND, applied,
            minimum_steps=int(self.config["grasp_alignment_steps"]),
        )
        steps.extend(segment)
        close_steps = max(1, int(round(float(self.config["close_duration_s"]) / self.env.control_dt)))
        segment, applied = self._segment(
            grasp_position, grasp_position, grasp_yaw, grasp_yaw,
            open_width, closed_width, DemonstrationPhase.CLOSE, applied,
            minimum_steps=close_steps,
        )
        steps.extend(segment)
        dwell_steps = max(1, int(round(float(self.config["dwell_duration_s"]) / self.env.control_dt)))
        segment, applied = self._segment(
            grasp_position, grasp_position, grasp_yaw, grasp_yaw,
            closed_width, closed_width, DemonstrationPhase.CLOSE, applied,
            minimum_steps=dwell_steps,
        )
        steps.extend(segment)

        lift = grasp_position + np.asarray(
            [0.0, 0.0, float(self.config["lift_clearance_m"])]
        )
        segment, applied = self._segment(
            grasp_position, lift, grasp_yaw, grasp_yaw,
            closed_width, closed_width, DemonstrationPhase.LIFT, applied,
        )
        steps.extend(segment)
        safe_target = self.target.hand_position.copy()
        safe_target[2] = max(safe_target[2], lift[2])
        segment, applied = self._segment(
            lift, safe_target, grasp_yaw, self.target.hand_yaw,
            closed_width, closed_width, DemonstrationPhase.TRANSFER, applied,
        )
        steps.extend(segment)
        segment, applied = self._segment(
            safe_target, self.target.hand_position, self.target.hand_yaw,
            self.target.hand_yaw, closed_width, closed_width,
            DemonstrationPhase.HANDOFF, applied,
        )
        steps.extend(segment)
        settle = int(self.config["handoff_settle_steps"])
        segment, _ = self._segment(
            self.target.hand_position, self.target.hand_position,
            self.target.hand_yaw, self.target.hand_yaw,
            closed_width, closed_width, DemonstrationPhase.HANDOFF, applied,
            minimum_steps=settle,
        )
        steps.extend(segment)
        if len(steps) > int(self.config["max_planning_steps"]):
            raise PlanningFailure(
                "planning_horizon",
                f"planned {len(steps)} steps, limit is {self.config['max_planning_steps']}",
            )
        return steps

    def apply_policy_gripper(self, gripper_width: float) -> None:
        if not np.isfinite(gripper_width):
            raise ValueError("gripper width contains NaN or Inf")
        if not 0.0 <= float(gripper_width) <= 0.08:
            raise ValueError("gripper width must be in [0.0, 0.08] meters")
        self.env._gripper_hold_width = float(gripper_width)
        peg_height = float(
            self.env._data.xpos[self.env._peg_body_id, 2] - self._table_top
        )
        if peg_height >= 0.5 * float(self.config["minimum_lift_m"]):
            self.env._model.body_gravcomp[self.env._peg_body_id] = float(
                self._saved_runtime["peg_gravcomp"]
            )

    def grasp_established(self) -> bool:
        peg_height = float(
            self.env._data.xpos[self.env._peg_body_id, 2] - self._table_top
        )
        return bool(
            peg_height >= float(self.config["minimum_lift_m"])
            and len(self._finger_contacts()) >= 2
        )

    def try_activate_insertion(self) -> bool:
        if not self._handoff_is_ready():
            self._handoff_ready_streak = 0
            return False
        self._handoff_ready_streak += 1
        if self._handoff_ready_streak < int(
            self.config["stability_window_steps"]
        ):
            return False
        try:
            self.validate_and_restore_handoff()
        except PlanningFailure:
            self._handoff_ready_streak = 0
            return False
        return True

    def _handoff_is_ready(self) -> bool:
        if self.target is None or not self.grasp_established():
            return False
        snapshot = self.env.rollout_snapshot()
        hand_position = np.asarray(snapshot.eef_pos, dtype=np.float64)
        hand_rotation = R.from_quat(
            snapshot.eef_quat_wxyz, scalar_first=True
        )
        peg_position = np.asarray(snapshot.held_pose_wxyz[:3], dtype=np.float64)
        peg_rotation = R.from_quat(
            snapshot.held_pose_wxyz[3:], scalar_first=True
        )
        hand_error = float(np.linalg.norm(hand_position - self.target.hand_position))
        hand_angle = float(
            np.rad2deg(
                (
                    R.from_quat(
                        self.target.hand_quaternion_wxyz, scalar_first=True
                    )
                    * hand_rotation.inv()
                ).magnitude()
            )
        )
        relative_position = hand_rotation.inv().apply(peg_position - hand_position)
        relative_rotation = hand_rotation.inv() * peg_rotation
        relative_error = float(
            np.linalg.norm(relative_position - self.target.hand_to_peg_position)
        )
        relative_angle = float(
            np.rad2deg(
                (
                    self.target.hand_to_peg_rotation * relative_rotation.inv()
                ).magnitude()
            )
        )
        return bool(
            max(hand_error, relative_error)
            <= float(self.config["position_tolerance_m"])
            and hand_angle
            <= float(self.config["hand_orientation_tolerance_deg"])
            and relative_angle <= float(self.config["orientation_tolerance_deg"])
        )

    def before_step(self, step: PlannedStep) -> np.ndarray:
        self.env._gripper_hold_width = float(step.action[6])
        if step.phase >= DemonstrationPhase.LIFT:
            self.env._model.body_gravcomp[self.env._peg_body_id] = float(
                self._saved_runtime["peg_gravcomp"]
            )
        if step.target_position is None or step.target_yaw is None:
            return np.asarray(step.action, dtype=np.float32)
        desired = np.zeros((6,), dtype=np.float64)
        current_position = self.env._data.site_xpos[self.env.pinch_site_id]
        desired[:3] = (
            np.asarray(step.target_position) - current_position
        ) / np.asarray(self.env._pos_action_threshold)
        desired[5] = _wrap_angle(
            float(step.target_yaw) - float(self.env._current_yaw)
        ) / float(self.env._rot_action_threshold[2])
        alpha = float(self.env._ema_factor)
        command = (
            (desired - (1.0 - alpha) * self.env._actions) / alpha
            if self.env._action_ema_enabled
            else desired
        )
        command = np.clip(command, -1.0, 1.0)
        return np.asarray([*command, float(step.action[6])], dtype=np.float32)

    def _finger_contacts(self) -> set[int]:
        contacts: set[int] = set()
        peg_body = int(self.env._peg_body_id)
        finger_bodies = set(int(value) for value in self.env._finger_body_ids)
        for index in range(int(self.env._data.ncon)):
            contact = self.env._data.contact[index]
            body1 = int(self.env._model.geom_bodyid[int(contact.geom1)])
            body2 = int(self.env._model.geom_bodyid[int(contact.geom2)])
            if body1 == peg_body and body2 in finger_bodies:
                contacts.add(body2)
            elif body2 == peg_body and body1 in finger_bodies:
                contacts.add(body1)
        return contacts

    def validate_and_restore_handoff(self) -> None:
        if self.target is None:
            raise RuntimeError("handoff target was not prepared")
        snapshot = self.env.rollout_snapshot()
        hand_position = np.asarray(snapshot.eef_pos, dtype=np.float64)
        hand_rotation = R.from_quat(snapshot.eef_quat_wxyz, scalar_first=True)
        peg_position = np.asarray(snapshot.held_pose_wxyz[:3], dtype=np.float64)
        peg_rotation = R.from_quat(snapshot.held_pose_wxyz[3:], scalar_first=True)
        hand_error = float(np.linalg.norm(hand_position - self.target.hand_position))
        hand_angle = float(
            np.rad2deg(
                (R.from_quat(self.target.hand_quaternion_wxyz, scalar_first=True)
                 * hand_rotation.inv()).magnitude()
            )
        )
        relative_position = hand_rotation.inv().apply(peg_position - hand_position)
        relative_rotation = hand_rotation.inv() * peg_rotation
        relative_error = float(
            np.linalg.norm(relative_position - self.target.hand_to_peg_position)
        )
        relative_angle = float(
            np.rad2deg(
                (self.target.hand_to_peg_rotation * relative_rotation.inv()).magnitude()
            )
        )
        tolerance = float(self.config["position_tolerance_m"])
        hand_angle_tolerance = float(
            self.config["hand_orientation_tolerance_deg"]
        )
        relative_angle_tolerance = float(
            self.config["orientation_tolerance_deg"]
        )
        lifted = float(peg_position[2] - self._table_top)
        if lifted < float(self.config["minimum_lift_m"]):
            raise PlanningFailure("grasp_slip", f"peg lift is only {lifted:.6f} m")
        if len(self._finger_contacts()) < 2:
            raise PlanningFailure(
                "grasp_contact_failed", "peg is not in contact with both fingers"
            )
        if (
            max(hand_error, relative_error) > tolerance
            or hand_angle > hand_angle_tolerance
            or relative_angle > relative_angle_tolerance
        ):
            raise PlanningFailure(
                "handoff_pose_mismatch",
                "handoff errors: "
                f"hand={hand_error:.6f}m/{hand_angle:.3f}deg, "
                f"relative={relative_error:.6f}m/{relative_angle:.3f}deg",
            )

        self.env._random.set_state(self._saved_runtime["random_state"])
        self.env._observation_episode_bias = deepcopy(
            self._saved_runtime["episode_bias"]
        )
        self.env._observation_step_noise = deepcopy(self._saved_runtime["step_noise"])
        self.env._fixed_pos_obs_noise = self._saved_runtime[
            "fixed_pos_obs_noise"
        ].copy()
        self.env._gripper_hold_width = float(
            self._saved_runtime["gripper_hold_width"]
        )
        self.env._model.body_gravcomp[self.env._peg_body_id] = float(
            self._saved_runtime["peg_gravcomp"]
        )
        self.env._max_episode_steps = int(self._saved_runtime["max_episode_steps"])
        self.env._pos_action_bounds[:] = self._saved_runtime["pos_action_bounds"]
        for name, value in self._saved_runtime["safety"].items():
            setattr(self.env, name, float(value))
        self.env.env_step = 0
        self.env._actions[:] = 0.0
        self.env._prev_actions[:] = 0.0
        self.env._success_started = False
        self.env._success_counter = 0
        self.env._reset_velocity_buffers()
        self.env._reset_wrist_wrench()
        self.env._last_reward_components = {}
        self.env._after_task_reset()

    def raw_observation(self) -> Any:
        return self.env._compute_observation()


def batch_observation(observation: Any) -> Any:
    if isinstance(observation, Mapping):
        return {
            key: np.asarray(value)[None, ...] for key, value in observation.items()
        }
    return np.asarray(observation)[None, ...]


def planning_phase_metadata() -> dict[str, Any]:
    return {
        "phase_ids": {str(key): value for key, value in PHASE_NAMES.items()},
        "control_sources": {"0": "planning", "1": "rl"},
    }


__all__ = [
    "DemonstrationPhase",
    "DEFAULT_GRASP_PLANNING",
    "GraspThenInsertAdapter",
    "HandoffTarget",
    "PHASE_NAMES",
    "PlannedStep",
    "PlanningFailure",
    "batch_observation",
    "planning_phase_metadata",
]
