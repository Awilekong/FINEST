"""Deterministic table-grasp initialization for grasp-then-insert demos."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Mapping

import numpy as np
from scipy.spatial.transform import Rotation as R

from .common import canonical_hash
from .config import (
    apply_asset_grasp_planning_calibration,
    resolve_grasp_planning_config,
)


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

DEFAULT_GRASP_PLANNING = resolve_grasp_planning_config(None)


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


def lift_transfer_waypoints(
    grasp_position: np.ndarray,
    handoff_position: np.ndarray,
    lift_clearance_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a vertical lift point and an equal-height XY transfer point."""
    lift = np.asarray(grasp_position, dtype=np.float64).copy()
    lift[2] += float(lift_clearance_m)
    transfer = np.asarray(handoff_position, dtype=np.float64).copy()
    transfer[2] = lift[2]
    return lift, transfer


class GraspThenInsertAdapter:
    """Own benchmark-only staging while leaving the RL environment unchanged."""

    _REQUIRED_ENVIRONMENT_CAPABILITIES = (
        "_action_ema_enabled",
        "_actions",
        "_after_task_reset",
        "_compute_arm_torque",
        "_compute_observation",
        "_current_yaw",
        "_data",
        "_down_quat",
        "_ema_factor",
        "_finger_body_ids",
        "_finger_qpos_ids",
        "_fixed_pos_obs_noise",
        "_gripper_hold_width",
        "_hand_yaw_offset",
        "_last_reward_components",
        "_max_episode_steps",
        "_model",
        "_observation_episode_bias",
        "_observation_step_noise",
        "_panda_ctrl_ids",
        "_panda_dof_ids",
        "_panda_qpos_ids",
        "_peg_body_id",
        "_peg_profile_geom_ids",
        "_peg_qpos_adr",
        "_peg_qvel_adr",
        "_pos_action_bounds",
        "_pos_action_threshold",
        "_prev_actions",
        "_random",
        "_reset_single_robot_pregrasp",
        "_reset_velocity_buffers",
        "_reset_wrist_wrench",
        "_rl_peg_grasp_local",
        "_rl_pregrasp_width",
        "_rot_action_threshold",
        "_set_free_joint_pose",
        "_set_gripper_qpos",
        "_set_gripper_width",
        "_socket_body_id",
        "_solve_ik_to_site_pose",
        "_success_counter",
        "_success_started",
        "_table_geom_id",
        "control_dt",
        "env_step",
        "peg_tip_site_id",
        "pinch_site_id",
        "rollout_snapshot",
        "step",
    )

    _SAFETY_FIELDS = (
        "_invalid_physics_qacc_threshold",
        "_invalid_finger_peg_penetration",
        "_invalid_peg_socket_penetration",
        "_invalid_peg_tilt_deg",
        "_invalid_pinch_to_grasp",
    )

    def __init__(self, env: Any, config: Mapping[str, Any]) -> None:
        self.env = env
        self.config = resolve_grasp_planning_config(dict(config))
        asset = getattr(self.env, "_asset", None)
        self.config = apply_asset_grasp_planning_calibration(
            self.config,
            None if asset is None else asset.task_parameters,
        )
        self.target: HandoffTarget | None = None
        self._saved_runtime: dict[str, Any] = {}
        self._table_top = 0.0
        self._table_peg_position = np.zeros((3,), dtype=np.float64)
        self._table_peg_quaternion = np.asarray(
            [1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
        self._fixed_start_position = np.zeros((3,), dtype=np.float64)
        self._fixed_start_quaternion = np.asarray(
            [1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
        self._canonical_start_arm_qpos = np.zeros((7,), dtype=np.float64)
        self._fixed_start_arm_qpos = np.zeros((7,), dtype=np.float64)
        self._grasp_position = np.zeros((3,), dtype=np.float64)
        self._grasp_yaw = 0.0
        self._phase_ready_streak: dict[DemonstrationPhase, int] = {}
        self._validate_environment()
        self._fixture = getattr(self.env, "_grasp_fixture", None)
        declared_fixture = (
            self.env._asset.grasp_fixture
            if getattr(self.env, "_asset", None) is not None
            else None
        )
        if declared_fixture is not None and self._fixture is None:
            raise ValueError(
                "grasp_then_insert asset declares a grasp fixture, but the "
                "environment was built without include_grasp_fixture=True"
            )
        self._fixture_body_id: int | None = None
        self._fixture_mocap_id: int | None = None
        if self._fixture is not None:
            import mujoco

            self._fixture_body_id = int(
                mujoco.mj_name2id(
                    self.env._model,
                    mujoco.mjtObj.mjOBJ_BODY,
                    self._fixture.body,
                )
            )
            if self._fixture_body_id < 0:
                raise ValueError(
                    f"Grasp fixture body {self._fixture.body!r} is absent"
                )
            self._fixture_mocap_id = int(
                self.env._model.body_mocapid[self._fixture_body_id]
            )
            if self._fixture_mocap_id < 0:
                raise ValueError("Grasp fixture body must be a mocap body")

    def _validate_environment(self) -> None:
        required = (
            *self._REQUIRED_ENVIRONMENT_CAPABILITIES,
            *self._SAFETY_FIELDS,
        )
        missing = sorted(name for name in required if not hasattr(self.env, name))
        if missing:
            raise ValueError(
                "grasp_then_insert requires the shared single-arm insertion "
                f"capability contract; missing: {missing}"
            )
        snapshot = self.env.rollout_snapshot()
        if not str(snapshot.task_id):
            raise ValueError("grasp_then_insert requires a registered task_id")
        if tuple(snapshot.effective_action_indices) != (0, 1, 2, 5):
            raise ValueError(
                "grasp_then_insert requires the shared xyz+yaw action contract"
            )
        grasp_local = np.asarray(self.env._rl_peg_grasp_local, dtype=np.float64)
        position_scale = np.asarray(
            self.env._pos_action_threshold, dtype=np.float64
        )
        rotation_scale = np.asarray(
            self.env._rot_action_threshold, dtype=np.float64
        )
        if grasp_local.shape != (3,) or not np.isfinite(grasp_local).all():
            raise ValueError(
                "grasp_then_insert requires a finite 3D RL grasp calibration"
            )
        if (
            position_scale.shape != (3,)
            or rotation_scale.shape != (3,)
            or not np.isfinite(position_scale).all()
            or not np.isfinite(rotation_scale).all()
            or np.any(position_scale <= 0.0)
            or float(rotation_scale[2]) <= 0.0
        ):
            raise ValueError(
                "grasp_then_insert requires positive finite action scales"
            )
        scalar_calibration = (
            float(self.env._hand_yaw_offset),
            float(self.env._rl_pregrasp_width),
            float(self.env._gripper_hold_width),
        )
        if not np.isfinite(scalar_calibration).all():
            raise ValueError(
                "grasp_then_insert requires finite hand and gripper calibration"
            )
        if any(
            width < 0.0 or width > 0.08
            for width in scalar_calibration[1:]
        ):
            raise ValueError(
                "grasp_then_insert requires gripper widths in [0.0, 0.08]"
            )
        if len(self.env._peg_profile_geom_ids) == 0:
            raise ValueError(
                "grasp_then_insert requires peg profile collision geometry"
            )

    def _capture_target(self) -> HandoffTarget:
        snapshot = self.env.rollout_snapshot()
        hand_position = np.asarray(snapshot.eef_pos, dtype=np.float64)
        peg_position = np.asarray(snapshot.held_pose_wxyz[:3], dtype=np.float64)
        sampled_hand_rotation = R.from_quat(
            snapshot.eef_quat_wxyz, scalar_first=True
        )
        sampled_relative_position = sampled_hand_rotation.inv().apply(
            peg_position - hand_position
        )

        # Collection owns one canonical direct-grasp orientation. RL reset yaw
        # randomization must not make the planning demonstration rotate. Keep
        # only the sampled XYZ handoff and in-hand position offset.
        hand_yaw = float(self.env._hand_yaw_offset)
        hand_quaternion = np.asarray(
            self.env._down_quat(hand_yaw), dtype=np.float64
        )
        hand_rotation = R.from_quat(hand_quaternion, scalar_first=True)
        peg_rotation = R.identity()
        peg_quaternion = peg_rotation.as_quat(scalar_first=True)
        peg_position = hand_position + hand_rotation.apply(
            sampled_relative_position
        )
        return HandoffTarget(
            hand_position=hand_position.copy(),
            hand_quaternion_wxyz=hand_quaternion.copy(),
            hand_yaw=hand_yaw,
            peg_position=peg_position.copy(),
            peg_quaternion_wxyz=peg_quaternion.copy(),
            hand_to_peg_position=sampled_relative_position.copy(),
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
        peg_yaw = _yaw(
            R.from_quat(self.target.peg_quaternion_wxyz, scalar_first=True)
        )
        peg_rotation = R.from_euler("z", peg_yaw)
        peg_quaternion = peg_rotation.as_quat(scalar_first=True)
        self._table_top = self._table_surface_height()
        if self._fixture_mocap_id is not None:
            self.env._data.mocap_pos[self._fixture_mocap_id] = np.asarray(
                [xy[0], xy[1], self._table_top], dtype=np.float64
            )
            self.env._data.mocap_quat[self._fixture_mocap_id] = np.asarray(
                [1.0, 0.0, 0.0, 0.0], dtype=np.float64
            )
            mujoco.mj_forward(self.env._model, self.env._data)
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
        # Preserve the exact RL gravity setting for both collection and policy
        # rollouts. Table placement changes only the initial free-joint pose.
        self.env._model.body_gravcomp[self.env._peg_body_id] = float(
            self._saved_runtime["peg_gravcomp"]
        )
        self.env._set_free_joint_pose(
            self.env._peg_qpos_adr,
            self.env._peg_qvel_adr,
            peg_position,
            peg_quaternion,
        )
        mujoco.mj_forward(self.env._model, self.env._data)
        collision_bottom = min(
            float(
                self.env._data.geom_xpos[int(geom_id), 2]
                - np.abs(
                    self.env._data.geom_xmat[int(geom_id)].reshape(3, 3)[2]
                )
                @ self.env._model.geom_aabb[int(geom_id), 3:]
            )
            for geom_id in self.env._peg_profile_geom_ids
        )
        peg_position[2] += (
            self._table_top
            + float(self.config["placement_clearance_m"])
            - collision_bottom
        )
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
        self.env._reset_single_robot_pregrasp()
        self.env._set_gripper_qpos(
            "single", float(self.config["initial_gripper_width_m"])
        )
        nominal_peg_rotation = R.from_euler("z", 0.0)
        fixed_start_yaw = float(self.env._hand_yaw_offset)
        fixed_start_quaternion = self.env._down_quat(fixed_start_yaw)
        nominal_peg_position = peg_position.copy()
        nominal_peg_position[:2] = anchor
        fixed_start_position = (
            nominal_peg_position
            + nominal_peg_rotation.apply(
                np.asarray(self.env._rl_peg_grasp_local, dtype=np.float64)
            )
        )
        fixed_start_position[2] += float(self.config["pregrasp_clearance_m"])
        canonical_start_quaternion = self.env._down_quat(0.0)
        if not self.env._solve_ik_to_site_pose(
            fixed_start_position, canonical_start_quaternion
        ):
            raise PlanningFailure(
                "ik_failed", "fixed table-start IK did not converge"
            )
        arm_qpos_ids = self.env._panda_qpos_ids["single"]
        self._canonical_start_arm_qpos = self.env._data.qpos[
            arm_qpos_ids
        ].copy()
        if abs(fixed_start_yaw) > 1.0e-12:
            # Preserve the common shoulder/elbow IK branch. Joint 7 is coaxial
            # with the downward tool axis, so task grasp yaw does not change
            # the whole-arm start posture or add rotation to the trajectory.
            self.env._data.qpos[int(arm_qpos_ids[-1])] -= fixed_start_yaw
            mujoco.mj_forward(self.env._model, self.env._data)
            if not self.env._solve_ik_to_site_pose(
                fixed_start_position, fixed_start_quaternion
            ):
                raise PlanningFailure(
                    "ik_failed", "fixed table-start grasp yaw did not converge"
                )
        self._fixed_start_arm_qpos = self.env._data.qpos[
            arm_qpos_ids
        ].copy()
        self.env._current_yaw = fixed_start_yaw
        self.env._gripper_hold_width = float(
            self.config["initial_gripper_width_m"]
        )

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
        max_settle_steps = max(
            settle_steps, int(self.config["placement_max_settle_steps"])
        )
        window_steps = max(
            2,
            int(round(
                int(self.config["stability_window_steps"])
                * float(self.env.control_dt)
                / float(self.env._model.opt.timestep)
            )),
        )
        positions: list[np.ndarray] = []
        ready = False
        for _ in range(max_settle_steps):
            tau = self.env._compute_arm_torque(reset_controller=True)
            self.env._data.ctrl[self.env._panda_ctrl_ids["single"]] = tau
            self.env._set_gripper_width(
                "single", self.env._gripper_hold_width
            )
            mujoco.mj_step(self.env._model, self.env._data)
            positions.append(self.env._data.xpos[self.env._peg_body_id].copy())
            velocity = self.env._data.qvel[
                self.env._peg_qvel_adr : self.env._peg_qvel_adr + 6
            ]
            ready = (
                np.linalg.norm(velocity[:3])
                <= float(self.config["linear_velocity_tolerance_m_s"])
                and np.linalg.norm(velocity[3:])
                <= float(self.config["angular_velocity_tolerance_rad_s"])
                and abs(sum(float(self.env._data.qpos[index])
                            for index in self.env._finger_qpos_ids["single"])
                        - self.env._gripper_hold_width) <= 5.0e-4
            )
            if (
                len(positions) >= max(settle_steps, window_steps)
                and ready
                and np.linalg.norm(positions[-1] - positions[-window_steps])
                <= float(self.config["position_tolerance_m"])
            ):
                break
        mujoco.mj_forward(self.env._model, self.env._data)
        if not ready or len(positions) < window_steps:
            raise PlanningFailure(
                "placement_unstable",
                "table object and open gripper did not remain stable within "
                f"{max_settle_steps} physics steps",
            )
        if len(positions) >= 2:
            physics_dt = float(self.env._model.opt.timestep)
            stability_window = min(
                len(positions),
                max(
                    2,
                    int(
                        round(
                            int(self.config["stability_window_steps"])
                            * float(self.env.control_dt)
                            / physics_dt
                        )
                    ),
                ),
            )
            drift = float(
                np.linalg.norm(positions[-1] - positions[-stability_window])
            )
            if drift > float(self.config["position_tolerance_m"]):
                raise PlanningFailure(
                    "placement_unstable", f"table placement drifted {drift:.6f} m"
                )
        peg_qvel = np.asarray(
            self.env._data.qvel[
                self.env._peg_qvel_adr : self.env._peg_qvel_adr + 6
            ],
            dtype=np.float64,
        )
        linear_speed = float(np.linalg.norm(peg_qvel[:3]))
        angular_speed = float(np.linalg.norm(peg_qvel[3:]))
        if (
            linear_speed > float(self.config["linear_velocity_tolerance_m_s"])
            or angular_speed
            > float(self.config["angular_velocity_tolerance_rad_s"])
        ):
            raise PlanningFailure(
                "placement_unstable",
                "object is still moving after settling "
                f"(linear={linear_speed:.6f} m/s, "
                f"angular={angular_speed:.6f} rad/s)",
            )
        peg_up = self.env._data.xmat[self.env._peg_body_id].reshape(3, 3)[:, 2]
        tilt = float(np.rad2deg(np.arccos(np.clip(peg_up[2], -1.0, 1.0))))
        if tilt > float(self.config["placement_tilt_tolerance_deg"]):
            raise PlanningFailure(
                "placement_unstable", f"table placement tilt is {tilt:.3f} deg"
            )
        self._table_peg_position = self.env._data.xpos[
            self.env._peg_body_id
        ].copy()
        self._table_peg_quaternion = self.env._data.xquat[
            self.env._peg_body_id
        ].copy()
        self.env._peg_ori_pose = np.concatenate(
            (self._table_peg_position, self._table_peg_quaternion)
        )
        settled_peg_rotation = R.from_quat(
            self._table_peg_quaternion, scalar_first=True
        )
        hand_rotation = (
            settled_peg_rotation * self.target.hand_to_peg_rotation.inv()
        )
        grasp_position = self._table_peg_position - hand_rotation.apply(
            self.target.hand_to_peg_position
        )
        grasp_yaw = _yaw(hand_rotation)
        asset = getattr(self.env, "_asset", None)
        yaw_is_constrained = asset is None or asset.yaw_symmetry_order > 0
        if (
            yaw_is_constrained
            and abs(_wrap_angle(grasp_yaw - self.target.hand_yaw))
            > np.deg2rad(float(self.config["orientation_tolerance_deg"]))
        ):
            raise PlanningFailure(
                "placement_unstable",
                "table placement yaw no longer matches the RL handoff yaw",
            )
        self._grasp_yaw = float(self.target.hand_yaw)
        self._fixed_start_position = fixed_start_position.copy()
        self._fixed_start_quaternion = fixed_start_quaternion.copy()
        self._grasp_position = grasp_position.copy()
        self._phase_ready_streak.clear()
        self.env.env_step = 0
        self.env._actions[:] = 0.0
        self.env._prev_actions[:] = 0.0
        self.env._reset_velocity_buffers()
        self.env._reset_wrist_wrench()
        return self._grasp_position.copy(), self._grasp_yaw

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
        # A quintic minimum-jerk curve has a peak normalized speed of 1.875.
        # Treat the configured speeds as true peak limits, not average speeds.
        peak_scale = 1.875
        count = max(
            int(minimum_steps),
            int(math.ceil(
                peak_scale
                * distance
                / (float(self.config["max_translation_speed_m_s"]) * dt)
            )),
            int(math.ceil(
                peak_scale
                * yaw_distance
                / (float(self.config["max_yaw_speed_rad_s"]) * dt)
            )),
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
        grasp_position, grasp_yaw = self.stage_for_collection(seed)
        steps = self._planned_steps(grasp_position, grasp_yaw)
        self._preflight_plan(steps)
        return steps

    def stage_for_collection(self, seed: int) -> tuple[np.ndarray, float]:
        """Create the fixed-start table episode used only by demonstration capture."""

        self.target = self._capture_target()
        self._capture_runtime()
        return self._stage_table_state(seed)

    def stage_for_policy(self, seed: int) -> tuple[np.ndarray, float]:
        """Create a table-start episode without generating expert actions."""

        self.target = self._capture_target()
        self._capture_runtime()
        return self._stage_table_state(seed)

    def configure_end_to_end_evaluation(self, *, max_steps: int) -> None:
        """Enable task safety without requiring the collection handoff gate."""

        if max_steps <= 0:
            raise ValueError("End-to-end evaluation max_steps must be positive")
        self.env._max_episode_steps = int(max_steps)
        self.env._pos_action_bounds[:] = self._saved_runtime["pos_action_bounds"]
        for name, value in self._saved_runtime["safety"].items():
            setattr(
                self.env,
                name,
                np.inf if name == "_invalid_pinch_to_grasp" else float(value),
            )
        self._end_to_end_grasp_observed = False
        self.env.env_step = 0
        self.env._success_started = False
        self.env._success_counter = 0
        metrics = self.env.compute_task_metrics()
        self.env._previous_root_xy = float(metrics.root_xy)
        self.env._previous_root_z = float(metrics.root_z)

    def update_end_to_end_safety(self, *, grasp_established: bool) -> None:
        """Arm grasp-relative safety once the policy has acquired the object."""

        if grasp_established and not self._end_to_end_grasp_observed:
            self._end_to_end_grasp_observed = True
            self.env._invalid_pinch_to_grasp = float(
                self._saved_runtime["safety"]["_invalid_pinch_to_grasp"]
            )

    def _planned_steps(
        self, grasp_position: np.ndarray, grasp_yaw: float
    ) -> list[PlannedStep]:
        start = self.env._data.site_xpos[self.env.pinch_site_id].copy()
        start_yaw = float(self.env._current_yaw)
        open_width = float(self.config["initial_gripper_width_m"])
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
        alignment_steps = max(
            1,
            int(round(
                float(self.config["alignment_timeout_s"]) / self.env.control_dt
            )),
        )
        segment, applied = self._segment(
            grasp_position, grasp_position, grasp_yaw, grasp_yaw,
            open_width, open_width, DemonstrationPhase.DESCEND, applied,
            minimum_steps=alignment_steps,
        )
        steps.extend(segment)
        close_ramp_steps = max(
            1,
            int(round(float(self.config["close_ramp_s"]) / self.env.control_dt)),
        )
        segment, applied = self._segment(
            grasp_position, grasp_position, grasp_yaw, grasp_yaw,
            open_width, closed_width, DemonstrationPhase.CLOSE, applied,
            minimum_steps=close_ramp_steps,
        )
        steps.extend(segment)
        close_timeout_steps = max(
            close_ramp_steps,
            int(round(float(self.config["close_timeout_s"]) / self.env.control_dt)),
        )
        close_hold_steps = close_timeout_steps - close_ramp_steps
        if close_hold_steps:
            segment, applied = self._segment(
                grasp_position, grasp_position, grasp_yaw, grasp_yaw,
                closed_width, closed_width, DemonstrationPhase.CLOSE, applied,
                minimum_steps=close_hold_steps,
            )
            steps.extend(segment)

        lift, transfer_target = lift_transfer_waypoints(
            grasp_position,
            self.target.hand_position,
            float(self.config["lift_clearance_m"]),
        )
        segment, applied = self._segment(
            grasp_position, lift, grasp_yaw, grasp_yaw,
            closed_width, closed_width, DemonstrationPhase.LIFT, applied,
        )
        steps.extend(segment)
        segment, applied = self._segment(
            lift, lift, grasp_yaw, grasp_yaw,
            closed_width, closed_width, DemonstrationPhase.LIFT, applied,
            minimum_steps=alignment_steps,
        )
        steps.extend(segment)
        segment, applied = self._segment(
            lift, transfer_target, grasp_yaw, grasp_yaw,
            closed_width, closed_width, DemonstrationPhase.TRANSFER, applied,
        )
        steps.extend(segment)
        segment, applied = self._segment(
            transfer_target, self.target.hand_position, grasp_yaw,
            grasp_yaw, closed_width, closed_width,
            DemonstrationPhase.HANDOFF, applied,
        )
        steps.extend(segment)
        settle = max(
            1,
            int(round(
                float(self.config["handoff_timeout_s"]) / self.env.control_dt
            )),
        )
        segment, _ = self._segment(
            self.target.hand_position, self.target.hand_position,
            grasp_yaw, grasp_yaw,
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

    def _preflight_plan(self, steps: list[PlannedStep]) -> None:
        """Check the complete plan on scratch MuJoCo data before recording."""

        import mujoco

        scratch = mujoco.MjData(self.env._model)
        scratch.qpos[:] = self.env._data.qpos
        scratch.qvel[:] = 0.0
        scratch.mocap_pos[:] = self.env._data.mocap_pos
        scratch.mocap_quat[:] = self.env._data.mocap_quat
        mujoco.mj_forward(self.env._model, scratch)
        previous_key: tuple[Any, ...] | None = None
        for index, step in enumerate(steps):
            if step.target_position is None or step.target_yaw is None:
                continue
            target_position = np.asarray(step.target_position, dtype=np.float64)
            key = (
                step.phase,
                *target_position.tolist(),
                float(step.target_yaw),
                float(step.action[6]),
            )
            if key == previous_key:
                continue
            previous_key = key
            if not self._solve_scratch_ik(
                scratch, target_position, float(step.target_yaw)
            ):
                raise PlanningFailure(
                    "ik_failed",
                    f"preflight IK failed at step {index} ({step.phase.name.lower()})",
                )
            width = float(np.clip(step.action[6], 0.0, 0.08)) * 0.5
            finger_qpos = self.env._finger_qpos_ids["single"]
            scratch.qpos[int(finger_qpos[0])] = width
            scratch.qpos[int(finger_qpos[1])] = width
            if step.phase >= DemonstrationPhase.LIFT:
                self._attach_peg_in_scratch(
                    scratch, target_position, float(step.target_yaw)
                )
            mujoco.mj_forward(self.env._model, scratch)
            collision = self._illegal_scratch_collision(scratch, step.phase)
            if collision is not None:
                raise PlanningFailure(
                    "collision_preflight",
                    f"step {index} ({step.phase.name.lower()}): {collision}",
                )

    def _solve_scratch_ik(
        self, data: Any, target_position: np.ndarray, target_yaw: float
    ) -> bool:
        import mujoco

        model = self.env._model
        dof_ids = self.env._panda_dof_ids["single"]
        qpos_ids = self.env._panda_qpos_ids["single"]
        target_rotation = R.from_quat(
            self.env._down_quat(target_yaw), scalar_first=True
        )
        for _ in range(80):
            mujoco.mj_forward(model, data)
            current_position = data.site_xpos[self.env.pinch_site_id].copy()
            current_rotation = R.from_matrix(
                data.site_xmat[self.env.pinch_site_id].reshape((3, 3))
            )
            position_error = target_position - current_position
            rotation_error = (target_rotation * current_rotation.inv()).as_rotvec()
            if (
                np.linalg.norm(position_error) < 1.0e-3
                and np.linalg.norm(rotation_error) < 1.0e-3
            ):
                return True
            jac_position = np.zeros((3, model.nv), dtype=np.float64)
            jac_rotation = np.zeros((3, model.nv), dtype=np.float64)
            mujoco.mj_jacSite(
                model,
                data,
                jac_position,
                jac_rotation,
                self.env.pinch_site_id,
            )
            jacobian = np.concatenate(
                (jac_position[:, dof_ids], jac_rotation[:, dof_ids]), axis=0
            )
            delta_pose = np.concatenate((position_error, rotation_error))
            lhs = jacobian @ jacobian.T + 0.01 * np.eye(6)
            delta_q = jacobian.T @ np.linalg.solve(lhs, delta_pose)
            data.qpos[qpos_ids] += np.clip(delta_q, -0.05, 0.05)
            for joint_index, qpos_id in enumerate(qpos_ids, 1):
                joint_id = model.joint(f"joint{joint_index}").id
                if model.jnt_limited[joint_id]:
                    low, high = model.jnt_range[joint_id]
                    data.qpos[qpos_id] = np.clip(data.qpos[qpos_id], low, high)
            data.qvel[dof_ids] = 0.0
        mujoco.mj_forward(model, data)
        current_rotation = R.from_matrix(
            data.site_xmat[self.env.pinch_site_id].reshape((3, 3))
        )
        return bool(
            np.linalg.norm(
                target_position - data.site_xpos[self.env.pinch_site_id]
            )
            < 2.0e-3
            and np.linalg.norm(
                (target_rotation * current_rotation.inv()).as_rotvec()
            )
            < 2.0e-3
        )

    def _attach_peg_in_scratch(
        self, data: Any, hand_position: np.ndarray, hand_yaw: float
    ) -> None:
        if self.target is None:
            raise RuntimeError("handoff target was not captured")
        hand_rotation = R.from_quat(
            self.env._down_quat(hand_yaw), scalar_first=True
        )
        peg_position = hand_position + hand_rotation.apply(
            self.target.hand_to_peg_position
        )
        peg_rotation = hand_rotation * self.target.hand_to_peg_rotation
        qpos_address = int(self.env._peg_qpos_adr)
        qvel_address = int(self.env._peg_qvel_adr)
        data.qpos[qpos_address : qpos_address + 3] = peg_position
        data.qpos[qpos_address + 3 : qpos_address + 7] = peg_rotation.as_quat(
            scalar_first=True
        )
        data.qvel[qvel_address : qvel_address + 6] = 0.0

    def _illegal_scratch_collision(
        self, data: Any, phase: DemonstrationPhase
    ) -> str | None:
        model = self.env._model
        peg_body = int(self.env._peg_body_id)
        socket_body = int(self.env._socket_body_id)
        table_body = int(model.geom_bodyid[int(self.env._table_geom_id)])
        finger_bodies = set(int(value) for value in self.env._finger_body_ids)
        robot_bodies = {
            body_id
            for body_id in range(model.nbody)
            if (model.body(body_id).name or "").startswith(("link", "panda_"))
            or (model.body(body_id).name or "")
            in {"attachment", "left_finger", "right_finger"}
        }
        relevant_bodies = robot_bodies | {peg_body}
        for contact_index in range(int(data.ncon)):
            contact = data.contact[contact_index]
            if float(contact.dist) >= -1.0e-6:
                continue
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)
            body1 = int(model.geom_bodyid[geom1])
            body2 = int(model.geom_bodyid[geom2])
            bodies = {body1, body2}
            if not bodies & relevant_bodies:
                continue
            if body1 in robot_bodies and body2 in robot_bodies:
                continue
            if peg_body in bodies and bodies & finger_bodies:
                continue
            if peg_body in bodies and table_body in bodies:
                peg_height = float(data.xpos[peg_body, 2] - self._table_top)
                if (
                    phase < DemonstrationPhase.LIFT
                    or peg_height < float(self.config["minimum_lift_m"])
                ):
                    continue
            if (
                self._fixture_body_id is not None
                and peg_body in bodies
                and self._fixture_body_id in bodies
            ):
                peg_height = float(data.xpos[peg_body, 2] - self._table_top)
                if (
                    phase < DemonstrationPhase.LIFT
                    or peg_height < float(self.config["minimum_lift_m"])
                ):
                    continue
            if (
                phase == DemonstrationPhase.HANDOFF
                and peg_body in bodies
                and socket_body in bodies
            ):
                continue
            name1 = model.body(body1).name or f"body_{body1}"
            name2 = model.body(body2).name or f"body_{body2}"
            return f"illegal contact {name1}<->{name2}"
        return None

    def validate_runtime_collision(self, phase: DemonstrationPhase) -> None:
        collision = self._illegal_scratch_collision(self.env._data, phase)
        if collision is not None:
            raise PlanningFailure("illegal_collision", collision)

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
        model = self.env._model
        peg_body = int(self.env._peg_body_id)
        support_bodies = {
            int(model.geom_bodyid[int(self.env._table_geom_id)]),
        }
        if self._fixture_body_id is not None:
            support_bodies.add(self._fixture_body_id)
        supported = False
        for contact_index in range(int(self.env._data.ncon)):
            contact = self.env._data.contact[contact_index]
            if float(contact.dist) > 1.0e-5:
                continue
            bodies = {
                int(model.geom_bodyid[int(contact.geom1)]),
                int(model.geom_bodyid[int(contact.geom2)]),
            }
            if peg_body in bodies and bodies & support_bodies:
                supported = True
                break
        return bool(len(self._finger_contacts()) >= 2 and not supported)

    def phase_requires_completion(self, phase: DemonstrationPhase) -> bool:
        return phase in {
            DemonstrationPhase.DESCEND,
            DemonstrationPhase.CLOSE,
            DemonstrationPhase.HANDOFF,
        } or (
            phase == DemonstrationPhase.LIFT
            and getattr(self, "_fixture_body_id", None) is not None
        )

    def phase_complete(self, phase: DemonstrationPhase) -> bool:
        """Return true once the phase-specific safe switch condition is satisfied."""

        if phase == DemonstrationPhase.DESCEND:
            ready = self._alignment_is_ready()
        elif phase == DemonstrationPhase.CLOSE:
            ready = self._grasp_contact_is_ready()
        elif phase == DemonstrationPhase.LIFT:
            lift = self._grasp_position + np.asarray(
                [0.0, 0.0, float(self.config["lift_clearance_m"])]
            )
            position = self.env._data.site_xpos[self.env.pinch_site_id]
            ready = bool(
                np.linalg.norm(position - lift)
                <= float(self.config["position_tolerance_m"])
                and self.grasp_established()
                and self._motion_is_stable()
            )
        elif phase == DemonstrationPhase.HANDOFF:
            ready = self._handoff_is_ready()
        else:
            return False
        if not ready:
            self._phase_ready_streak[phase] = 0
            return False
        streak = self._phase_ready_streak.get(phase, 0) + 1
        self._phase_ready_streak[phase] = streak
        return streak >= int(self.config["stability_window_steps"])

    def require_phase_complete(self, phase: DemonstrationPhase) -> None:
        reasons = {
            DemonstrationPhase.DESCEND: "grasp_alignment_timeout",
            DemonstrationPhase.CLOSE: "grasp_contact_failed",
            DemonstrationPhase.LIFT: "lift_clearance_timeout",
            DemonstrationPhase.HANDOFF: "handoff_timeout",
        }
        reason = reasons.get(phase, "planning_phase_timeout")
        raise PlanningFailure(
            reason,
            f"{phase.name.lower()} did not satisfy its stable switch condition",
        )

    def _motion_is_stable(self) -> bool:
        snapshot = self.env.rollout_snapshot()
        return bool(
            np.linalg.norm(snapshot.eef_linvel)
            <= float(self.config["linear_velocity_tolerance_m_s"])
            and np.linalg.norm(snapshot.eef_angvel)
            <= float(self.config["angular_velocity_tolerance_rad_s"])
        )

    def _alignment_is_ready(self) -> bool:
        position = self.env._data.site_xpos[self.env.pinch_site_id]
        position_error = float(np.linalg.norm(position - self._grasp_position))
        yaw_error = abs(_wrap_angle(float(self.env._current_yaw) - self._grasp_yaw))
        return bool(
            position_error <= float(self.config["position_tolerance_m"])
            and yaw_error
            <= np.deg2rad(float(self.config["orientation_tolerance_deg"]))
            and self._motion_is_stable()
        )

    def _relative_grasp_is_ready(self) -> bool:
        if self.target is None:
            return False
        snapshot = self.env.rollout_snapshot()
        hand_position = np.asarray(snapshot.eef_pos, dtype=np.float64)
        hand_rotation = R.from_quat(snapshot.eef_quat_wxyz, scalar_first=True)
        peg_position = np.asarray(snapshot.held_pose_wxyz[:3], dtype=np.float64)
        peg_rotation = R.from_quat(snapshot.held_pose_wxyz[3:], scalar_first=True)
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
            relative_error <= float(self.config["position_tolerance_m"])
            and relative_angle
            <= float(self.config["close_orientation_tolerance_deg"])
        )

    def _grasp_contact_is_ready(self) -> bool:
        return bool(
            len(self._finger_contacts()) >= 2
            and self._relative_grasp_is_ready()
            and self._motion_is_stable()
        )

    def try_activate_insertion(self) -> bool:
        if not self._handoff_is_ready():
            return False
        try:
            self.validate_and_restore_handoff()
        except PlanningFailure:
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
            hand_error <= float(self.config["position_tolerance_m"])
            and relative_error
            <= float(self.config["handoff_position_tolerance_m"])
            and hand_angle
            <= float(self.config["hand_orientation_tolerance_deg"])
            and relative_angle
            <= float(self.config["handoff_orientation_tolerance_deg"])
            and self._motion_is_stable()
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
        hand_position_tolerance = float(self.config["position_tolerance_m"])
        relative_position_tolerance = float(
            self.config["handoff_position_tolerance_m"]
        )
        hand_angle_tolerance = float(
            self.config["hand_orientation_tolerance_deg"]
        )
        relative_angle_tolerance = float(
            self.config["handoff_orientation_tolerance_deg"]
        )
        if len(self._finger_contacts()) < 2:
            raise PlanningFailure(
                "grasp_contact_failed", "peg is not in contact with both fingers"
            )
        if not self.grasp_established():
            raise PlanningFailure(
                "grasp_slip",
                "peg remains supported by the table or grasp fixture",
            )
        if (
            hand_error > hand_position_tolerance
            or relative_error > relative_position_tolerance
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


def planning_phase_metadata(
    *, handoff_target_contract: str = "canonical_pose_v1"
) -> dict[str, Any]:
    return {
        "phase_ids": {str(key): value for key, value in PHASE_NAMES.items()},
        "control_sources": {"0": "planning", "1": "rl"},
        "handoff_target_contract": str(handoff_target_contract),
    }


def grasp_planning_metadata(
    value: Mapping[str, Any] | None,
    *,
    handoff_target_contract: str = "canonical_pose_v1",
) -> dict[str, Any]:
    config = resolve_grasp_planning_config(dict(value or {}))
    return {
        "grasp_planning": config,
        "grasp_planning_sha256": canonical_hash(config),
        "phase_contract": planning_phase_metadata(
            handoff_target_contract=handoff_target_contract
        ),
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
    "grasp_planning_metadata",
    "lift_transfer_waypoints",
    "planning_phase_metadata",
]
