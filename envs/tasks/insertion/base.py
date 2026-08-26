"""Template-method base classes for single-arm insertion tasks."""

from __future__ import annotations

import random
import time
from copy import deepcopy
from typing import Any, Dict, Tuple, final

import mujoco
import numpy as np
from gymnasium import spaces
from scipy.spatial.transform import Rotation as R

from envs import assets as insert_assets
from envs.bimanual_assembly import (
    _DEFAULT_PEG_GRASP_SITE,
    _DEFAULT_PEG_TIP_SITE,
    _DEFAULT_SOCKET_SITE,
    _GRIPPER_HOME_WIDTH,
    _PANDA_HOME,
    _PandaAssemblyBase,
)
from envs.controllers import opspace

from .cpu_contract import (
    SingleArmInsertRolloutSnapshot,
    _RL_ACTION_DIM,
    _RL_CONTROLLER_MODES,
    _RL_CONTROLLER_PRESETS,
    _RL_CRITIC_STATE_DIMS,
    _RL_DEFAULT_OBSERVATION_NOISE,
    _RL_DEFAULT_RESET_RANDOMIZATION,
    _RL_DEFAULT_PHASE_OBSERVATION,
    _RL_DEFAULT_TACINSERT_REWARD,
    _RL_DEFAULT_WRIST_WRENCH,
    _RL_EFFECTIVE_ACTION_INDICES,
    _RL_EMA_FACTOR,
    _RL_ENGAGE_HEIGHT_FRACTION,
    _RL_GRIPPER_CLOSED_WIDTH,
    _RL_GRIPPER_DAMPING,
    _RL_GRIPPER_FORCE_LIMIT,
    _RL_GRIPPER_PREGRASP_WIDTH,
    _RL_GRIPPER_STIFFNESS,
    _RL_HAND_INIT_POS,
    _RL_ISAACLAB_DEFAULT_DOF_POS,
    _RL_ISAACLAB_NULLSPACE_DAMPING,
    _RL_ISAACLAB_NULLSPACE_STIFFNESS,
    _RL_ISAACLAB_RESET_PROP_GAINS,
    _RL_ISAACLAB_TORQUE_LIMIT,
    _RL_INVALID_PEG_TABLE_PENETRATION,
    _RL_KEYPOINT_COEF_BASELINE,
    _RL_KEYPOINT_COEF_COARSE,
    _RL_KEYPOINT_COEF_FINE,
    _RL_KEYPOINT_SCALE,
    _RL_NUM_KEYPOINTS,
    _RL_OBSERVATION_NOISE_DIMS,
    _RL_OPSPACE_DAMPING_RATIO,
    _RL_PEG_DIAMETER,
    _RL_PEG_GRASP_TO_TIP,
    _RL_PHYSICS_PROFILES,
    _RL_POS_ACTION_BOUNDS,
    _RL_POS_ACTION_THRESHOLD,
    _RL_RESET_ORI_GAINS,
    _RL_RESET_POS_GAINS,
    _RL_ROT_ACTION_THRESHOLD,
    _RL_SAFETY_PROFILES,
    _RL_SOCKET_HEIGHT,
    _RL_SOFT_CONTACT_SOLIMP,
    _RL_SOFT_CONTACT_SOLREF,
    _RL_SUCCESS_HEIGHT_FRACTION,
    _RL_SUCCESS_XY_THRESHOLD,
    _RL_TAIL_SAFE_EMA_FACTOR,
    _RL_TAIL_SAFE_INVALID_FINGER_PEG_PENETRATION,
    _RL_TAIL_SAFE_INVALID_PEG_SOCKET_PENETRATION,
    _RL_TAIL_SAFE_INVALID_PEG_TILT_DEG,
    _RL_TAIL_SAFE_INVALID_PINCH_TO_GRASP,
    _RL_TAIL_SAFE_INVALID_QACC_THRESHOLD,
    _RL_TAIL_SAFE_POS_ACTION_BOUNDS,
    _RL_TAIL_SAFE_POS_ACTION_THRESHOLD,
    _RL_TAIL_SAFE_ROT_ACTION_THRESHOLD,
    _RL_WRIST_WRENCH_DIM,
)
from .metrics import GearMetrics, InsertionMetrics
from .contract import INSERT_ONLY_BENCHMARK_RESET_V1


class _SingleArmInsertionCore(_PandaAssemblyBase):
    """Low-dimensional single-arm peg insertion environment for RL."""

    TASK_ID = "regular_insert"
    TASK_VARIANT = "regular_insert_v1"

    def __init__(self, *args, **kwargs):
        task_mode = kwargs.pop("task_mode", None)
        if task_mode not in {None, "insert_only", "grasp_then_insert"}:
            raise ValueError(
                "task_mode must be 'insert_only', 'grasp_then_insert', or None"
            )
        self._task_mode = task_mode
        self._use_insert_only_benchmark_reset = task_mode == "insert_only"
        randomization_config = kwargs.pop("randomization_config", None)
        observation_noise_config = kwargs.pop("observation_noise_config", None)
        phase_observation_config = kwargs.pop("phase_observation_config", None)
        wrist_wrench_config = kwargs.pop("wrist_wrench_config", None)
        reward_config = kwargs.pop("reward_config", None)
        asymmetric_enabled = bool(kwargs.pop("asymmetric_enabled", False))
        critic_state_order = kwargs.pop("critic_state_order", None)
        controller_mode = kwargs.pop("controller_mode", "mujoco_opspace")
        controller_preset = kwargs.pop("controller_preset", "current")
        gripper_hold_width = kwargs.pop("gripper_hold_width", None)
        gripper_stiffness = kwargs.pop("gripper_stiffness", _RL_GRIPPER_STIFFNESS)
        gripper_damping = kwargs.pop("gripper_damping", _RL_GRIPPER_DAMPING)
        gripper_force_limit = kwargs.pop("gripper_force_limit", _RL_GRIPPER_FORCE_LIMIT)
        physics_profile = kwargs.pop("physics_profile", "current")
        safety_profile = kwargs.pop("safety_profile", "current")
        held_peg_mass = kwargs.pop("held_peg_mass", None)
        self._action_ema_enabled = bool(kwargs.pop("action_ema_enabled", True))
        if randomization_config is None:
            self._reset_randomization_config = deepcopy(_RL_DEFAULT_RESET_RANDOMIZATION)
            self._dynamics_mass_scale_range = (0.75, 1.25)
        else:
            randomization_config = dict(randomization_config)
            self._reset_randomization_config = deepcopy(
                randomization_config.get("reset", _RL_DEFAULT_RESET_RANDOMIZATION)
            )
            visual_config = dict(randomization_config.get("visual", {}))
            dynamics_config = dict(randomization_config.get("dynamics", {}))
            kwargs["randomize"] = bool(visual_config.get("enabled", False))
            kwargs["randomize_dynamics"] = bool(dynamics_config.get("enabled", False))
            mass_range = dynamics_config.get("mass_scale_range", (0.75, 1.25))
            self._dynamics_mass_scale_range = (float(mass_range[0]), float(mass_range[1]))
        self._observation_noise_config = deepcopy(
            _RL_DEFAULT_OBSERVATION_NOISE if observation_noise_config is None else observation_noise_config
        )
        self._wrist_wrench_config = deepcopy(
            _RL_DEFAULT_WRIST_WRENCH if wrist_wrench_config is None else wrist_wrench_config
        )
        self._phase_observation_config = deepcopy(
            _RL_DEFAULT_PHASE_OBSERVATION
            if phase_observation_config is None
            else phase_observation_config
        )
        phase_source = str(
            self._phase_observation_config.get("phase_source", "peg")
        )
        if phase_source not in {"peg", "fingertip"}:
            raise ValueError(
                "phase_observation.phase_source must be 'peg' or 'fingertip'"
            )
        self._phase_observation_source = phase_source
        reward_config = {} if reward_config is None else dict(reward_config)
        self._reward_config = {
            "tacinsert": deepcopy(reward_config.get("tacinsert", _RL_DEFAULT_TACINSERT_REWARD))
        }
        self._asymmetric_enabled = asymmetric_enabled
        requested_critic_state_order = list(critic_state_order or _RL_CRITIC_STATE_DIMS)
        self._critic_state_order = [
            name
            for name in requested_critic_state_order
            if name != "wrist_wrench" or bool(self._wrist_wrench_config.get("critic_state_enabled", False))
        ]
        if controller_mode not in _RL_CONTROLLER_MODES:
            valid = ", ".join(_RL_CONTROLLER_MODES)
            raise ValueError(f"Unknown controller_mode={controller_mode!r}; expected one of: {valid}.")
        if controller_preset not in _RL_CONTROLLER_PRESETS:
            valid = ", ".join(sorted(_RL_CONTROLLER_PRESETS))
            raise ValueError(f"Unknown controller_preset={controller_preset!r}; expected one of: {valid}.")
        if physics_profile not in _RL_PHYSICS_PROFILES:
            valid = ", ".join(_RL_PHYSICS_PROFILES)
            raise ValueError(f"Unknown physics_profile={physics_profile!r}; expected one of: {valid}.")
        if safety_profile not in _RL_SAFETY_PROFILES:
            valid = ", ".join(_RL_SAFETY_PROFILES)
            raise ValueError(f"Unknown safety_profile={safety_profile!r}; expected one of: {valid}.")
        if held_peg_mass is not None and float(held_peg_mass) <= 0.0:
            raise ValueError(f"held_peg_mass must be positive when provided, got {held_peg_mass!r}.")

        kwargs.setdefault("image_obs", False)
        kwargs.setdefault("camera_keys", ("front",))
        kwargs.setdefault("render_mode", None)
        super().__init__(*args, bimanual=False, **kwargs)

        calibration = self._asset.rl_calibration if self._asset else {}
        calibrated_mass = calibration.get("held_mass_kg")
        if held_peg_mass is None and calibrated_mass is not None:
            held_peg_mass = float(calibrated_mass)
        self._held_peg_xml_mass = float(self._peg_mass0)
        self._held_peg_xml_inertia = self._peg_inertia0.copy()
        self._held_peg_mass_override = None if held_peg_mass is None else float(held_peg_mass)
        if self._held_peg_mass_override is not None:
            self._set_held_peg_nominal_mass(self._held_peg_mass_override)

        rollout_pos_gains, rollout_ori_gains = _RL_CONTROLLER_PRESETS[controller_preset]
        self._controller_mode = str(controller_mode)
        self._controller_preset = str(controller_preset)
        self._rollout_pos_gains = tuple(float(v) for v in rollout_pos_gains)
        self._rollout_ori_gains = tuple(float(v) for v in rollout_ori_gains)
        self._gripper_hold_width = (
            _RL_GRIPPER_CLOSED_WIDTH
            if gripper_hold_width is None
            else float(np.clip(gripper_hold_width, 0.0, _GRIPPER_HOME_WIDTH))
        )
        self._gripper_stiffness = float(gripper_stiffness)
        self._gripper_damping = float(gripper_damping)
        self._gripper_force_limit = float(gripper_force_limit)
        self._physics_profile = str(physics_profile)
        self._safety_profile = str(safety_profile)
        self._pos_action_threshold = _RL_POS_ACTION_THRESHOLD.copy()
        self._rot_action_threshold = _RL_ROT_ACTION_THRESHOLD.copy()
        self._pos_action_bounds = _RL_POS_ACTION_BOUNDS.copy()
        self._ema_factor = float(_RL_EMA_FACTOR)
        self._invalid_physics_qacc_threshold = np.inf
        self._invalid_finger_peg_penetration = np.inf
        self._invalid_peg_socket_penetration = np.inf
        self._invalid_peg_table_penetration = float(
            _RL_INVALID_PEG_TABLE_PENETRATION
        )
        self._invalid_peg_tilt_deg = np.inf
        self._invalid_pinch_to_grasp = np.inf
        if self._safety_profile == "tail_safe":
            self._pos_action_threshold = _RL_TAIL_SAFE_POS_ACTION_THRESHOLD.copy()
            self._rot_action_threshold = _RL_TAIL_SAFE_ROT_ACTION_THRESHOLD.copy()
            self._pos_action_bounds = _RL_TAIL_SAFE_POS_ACTION_BOUNDS.copy()
            self._ema_factor = float(_RL_TAIL_SAFE_EMA_FACTOR)
            self._invalid_physics_qacc_threshold = float(_RL_TAIL_SAFE_INVALID_QACC_THRESHOLD)
            self._invalid_finger_peg_penetration = float(_RL_TAIL_SAFE_INVALID_FINGER_PEG_PENETRATION)
            self._invalid_peg_socket_penetration = float(_RL_TAIL_SAFE_INVALID_PEG_SOCKET_PENETRATION)
            self._invalid_peg_tilt_deg = float(_RL_TAIL_SAFE_INVALID_PEG_TILT_DEG)
            self._invalid_pinch_to_grasp = float(_RL_TAIL_SAFE_INVALID_PINCH_TO_GRASP)

        self.action_space = spaces.Box(
            low=-np.ones((_RL_ACTION_DIM,), dtype=np.float32),
            high=np.ones((_RL_ACTION_DIM,), dtype=np.float32),
            dtype=np.float32,
        )
        self._policy_observation_slices = self._build_policy_observation_slices()
        policy_obs_dim = max(
            field_slice.stop for field_slice in self._policy_observation_slices.values()
        )
        policy_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(policy_obs_dim,),
            dtype=np.float32,
        )
        if self._asymmetric_enabled:
            critic_obs_dim = sum(_RL_CRITIC_STATE_DIMS[name] for name in self._critic_state_order)
            self.observation_space = spaces.Dict(
                {
                    "policy": policy_space,
                    "critic": spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(critic_obs_dim,),
                        dtype=np.float32,
                    ),
                }
            )
        else:
            self.observation_space = policy_space

        self.pinch_site_id = self._site_ids["single"]
        self.peg_grasp_site_id = self._model.site(
            self._asset_names.get("grasp_site", _DEFAULT_PEG_GRASP_SITE)
        ).id
        self.peg_tip_site_id = self._model.site(
            self._asset_names.get("tip_site", _DEFAULT_PEG_TIP_SITE)
        ).id
        self.socket_site_id = self._model.site(
            self._asset_names.get("socket_bottom_site", _DEFAULT_SOCKET_SITE)
        ).id
        socket_entry_site_name = self._asset_names.get("socket_entry_site")
        self.socket_entry_site_id = (
            self._model.site(socket_entry_site_name).id
            if socket_entry_site_name
            else None
        )
        self._socket_entry_local = (
            self._model.site_pos[self.socket_entry_site_id].copy()
            if self.socket_entry_site_id is not None
            else np.asarray(
                [0.0, 0.0, self._socket_top_local_z], dtype=np.float64
            )
        )
        self._rl_peg_grasp_local = self._model.site_pos[self.peg_grasp_site_id].copy()
        self._rl_peg_tip_local = self._model.site_pos[self.peg_tip_site_id].copy()
        table_top_site_id = self._model.site("table_top").id
        table_top_z0 = float(
            self._table_z + self._model.site_pos[table_top_site_id, 2]
        )
        self._socket_root_above_tabletop_z = self._socket_body_z0 - table_top_z0
        self._rl_peg_grasp_to_tip = float(
            np.linalg.norm(self._rl_peg_tip_local - self._rl_peg_grasp_local)
        )
        self._rl_socket_height = insert_assets.insertion_depth_m(
            self._model,
            self._asset,
            self.socket_entry_site_id,
            self.socket_site_id,
            legacy_depth_m=_RL_SOCKET_HEIGHT,
        )
        calibrated_hand_offset = calibration.get("hand_initial_offset")
        if calibrated_hand_offset is not None:
            self._rl_initial_hand_pos = np.asarray(
                calibrated_hand_offset, dtype=np.float64
            ).copy()
        else:
            self._rl_initial_hand_pos = _RL_HAND_INIT_POS.copy()
        if self.asset_id and calibrated_hand_offset is None:
            self._rl_initial_hand_pos[2] = self._rl_peg_grasp_to_tip + (
                _RL_HAND_INIT_POS[2] - _RL_PEG_GRASP_TO_TIP
            )
        self._rl_peg_grip_width = (
            insert_assets.infer_peg_grip_width(
                self._model,
                self._asset,
                self._peg_body_id,
                default_width_m=_RL_PEG_DIAMETER,
            )
            if self._asset
            else float(_RL_PEG_DIAMETER)
        )
        explicit_grip_width = (self._asset_metadata or {}).get("peg_grip_width_m")
        calibrated_pregrasp = calibration.get("pregrasp_width_m")
        if calibrated_pregrasp is not None:
            pregrasp_width = float(calibrated_pregrasp)
        else:
            pregrasp_width = self._rl_peg_grip_width * 1.25
            if explicit_grip_width is None:
                pregrasp_width = max(_RL_GRIPPER_PREGRASP_WIDTH, pregrasp_width)
        self._rl_pregrasp_width = float(
            np.clip(
                pregrasp_width,
                0.0,
                _GRIPPER_HOME_WIDTH,
            )
        )
        self._hand_yaw_offset = float(calibration.get("hand_yaw_offset_rad", 0.0))
        self._held_gravcomp = float(calibration.get("held_gravcomp", 1.0))
        self._gripper_settle_time = float(calibration.get("settle_time_s", 0.25))
        self._hand_body_ids = {
            self._model.body("panda_hand").id,
            self._model.body("left_finger").id,
            self._model.body("right_finger").id,
        }
        self._finger_body_ids = {
            self._model.body("left_finger").id,
            self._model.body("right_finger").id,
        }
        profile_geom_ids = {
            *[int(gid) for gid in self._peg_profile_geom_ids],
            int(self._socket_bottom_geom_id),
            *[int(gid) for gid in self._socket_profile_geom_ids],
            *self._geom_ids_for_bodies(self._finger_body_ids),
        }
        self._physics_profile_geom_ids = np.asarray(sorted(profile_geom_ids), dtype=int)
        self._profile_default_noslip_iterations = int(self._model.opt.noslip_iterations)
        self._profile_default_geom_solref = self._model.geom_solref[self._physics_profile_geom_ids].copy()
        self._profile_default_geom_solimp = self._model.geom_solimp[self._physics_profile_geom_ids].copy()
        self._max_episode_steps = int(np.ceil(self._time_limit / self.control_dt))
        if not np.isfinite(self._max_episode_steps) or self._max_episode_steps <= 0:
            self._max_episode_steps = 500

        self._actions = np.zeros((_RL_ACTION_DIM,), dtype=np.float64)
        self._prev_actions = np.zeros((_RL_ACTION_DIM,), dtype=np.float64)
        self._last_arm_tau = np.zeros((len(self._panda_dof_ids["single"]),), dtype=np.float64)
        self._last_step_wall_time = 0.0
        self._last_mujoco_warning = False
        self._ee_linvel = np.zeros((3,), dtype=np.float64)
        self._ee_angvel = np.zeros((3,), dtype=np.float64)
        self._prev_fingertip_pos = np.zeros((3,), dtype=np.float64)
        self._prev_fingertip_quat = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._current_yaw = 0.0
        self._fixed_pos_obs_frame = np.zeros((3,), dtype=np.float64)
        self._fixed_pos_obs_noise = np.zeros((3,), dtype=np.float64)
        self._wrist_wrench_tare = np.zeros((_RL_WRIST_WRENCH_DIM,), dtype=np.float64)
        self._processed_wrist_wrench = np.zeros((_RL_WRIST_WRENCH_DIM,), dtype=np.float64)
        self._last_reward_components: dict[str, float] = {}
        self._previous_root_xy = 0.0
        self._previous_root_z = 0.0
        self._observation_episode_bias = {
            name: np.zeros((size,), dtype=np.float64) for name, size in _RL_OBSERVATION_NOISE_DIMS.items()
        }
        self._observation_step_noise = {
            name: np.zeros((size,), dtype=np.float64) for name, size in _RL_OBSERVATION_NOISE_DIMS.items()
        }
        self._configure_single_rl_physics()

    @staticmethod
    def _quat_to_rot(quat_wxyz: np.ndarray) -> R:
        return R.from_quat(np.asarray(quat_wxyz, dtype=np.float64), scalar_first=True)

    @staticmethod
    def _rot_to_quat(rot: R) -> np.ndarray:
        return rot.as_quat(scalar_first=True)

    @staticmethod
    def _down_quat(yaw: float) -> np.ndarray:
        rot = R.from_euler("z", yaw) * R.from_euler("x", np.pi)
        return rot.as_quat(scalar_first=True)

    @staticmethod
    def _squashing_fn(x: float, a: float, b: float) -> float:
        x = float(np.clip(x, 0.0, 1.0))
        ax = float(np.clip(a * x, -60.0, 60.0))
        return float(1.0 / (np.exp(ax) + b + np.exp(-ax)))

    @staticmethod
    def _tacinsert_squashing_fn(x: float, a: float, b: float) -> float:
        ax = float(a) * float(x)
        with np.errstate(over="ignore"):
            denominator = np.exp(ax) + float(b) + np.exp(-ax)
        return float(1.0 / denominator)

    def _site_quat(self, site_id: int) -> np.ndarray:
        rot = R.from_matrix(self._data.site_xmat[site_id].reshape((3, 3)))
        return rot.as_quat(scalar_first=True)

    def _set_seed(self, seed) -> None:
        if seed is None:
            return
        self._random = np.random.RandomState(seed)
        random.seed(seed)
        np.random.seed(seed)

    def _geom_ids_for_bodies(self, body_ids: set[int]) -> tuple[int, ...]:
        return tuple(
            int(gid)
            for gid in range(self._model.ngeom)
            if int(self._model.geom_bodyid[gid]) in body_ids
        )

    def _apply_physics_profile(self) -> None:
        self._model.opt.noslip_iterations = self._profile_default_noslip_iterations
        self._model.geom_solref[self._physics_profile_geom_ids] = self._profile_default_geom_solref
        self._model.geom_solimp[self._physics_profile_geom_ids] = self._profile_default_geom_solimp

        if self._physics_profile == "current":
            return
        if self._physics_profile == "noslip10":
            self._model.opt.noslip_iterations = 10
            return
        if self._physics_profile == "soft_contact":
            self._model.opt.noslip_iterations = 10
            self._model.geom_solref[self._physics_profile_geom_ids] = _RL_SOFT_CONTACT_SOLREF
            self._model.geom_solimp[self._physics_profile_geom_ids] = _RL_SOFT_CONTACT_SOLIMP
            return
        raise RuntimeError(f"Unsupported physics_profile={self._physics_profile!r}.")

    def _set_held_peg_nominal_mass(self, held_peg_mass: float) -> None:
        mass = float(held_peg_mass)
        scale = mass / self._held_peg_xml_mass
        self._peg_mass0 = mass
        self._peg_inertia0 = self._held_peg_xml_inertia * scale
        self._set_body_mass_and_inertia(self._peg_body_id, self._peg_mass0, self._peg_inertia0)

    def _apply_held_peg_nominal_dynamics(self) -> None:
        self._set_body_mass_and_inertia(self._peg_body_id, self._peg_mass0, self._peg_inertia0)

    def _configure_single_rl_physics(self) -> None:
        self._apply_held_peg_nominal_dynamics()
        self._apply_physics_profile()
        self._model.body_gravcomp[self._peg_body_id] = self._held_gravcomp
        gripper_id = self._gripper_ctrl_ids["single"]
        self._model.actuator_gainprm[gripper_id, 0] = self._gripper_stiffness
        self._model.actuator_biasprm[gripper_id, 1] = -self._gripper_stiffness
        self._model.actuator_biasprm[gripper_id, 2] = -self._gripper_damping
        self._model.actuator_forcerange[gripper_id] = np.asarray(
            [-self._gripper_force_limit, self._gripper_force_limit],
            dtype=np.float64,
        )

    def _randomize_table_height(self) -> None:
        config = self._reset_randomization_config["table_height"]
        delta_h = np.float64(
            self._random.uniform(float(config["low"]), float(config["high"])) if config["enabled"] else 0.0
        )
        self._set_table_delta_height(delta_h)

    def _set_table_delta_height(self, delta_h: float) -> None:
        self.delta_h = np.float64(delta_h)
        self._model.body_pos[self._table_body_id, 2] = self._table_z + self.delta_h
        for gid in self._table_leg_geom_ids:
            self._model.geom_size[gid, 1] = self._table_leg_half_len0[gid] + self.delta_h

    def _fixed_tip_pos(self) -> np.ndarray:
        return self._data.xpos[self._socket_body_id] + self._data.xmat[self._socket_body_id].reshape(3, 3) @ np.asarray(
            [0.0, 0.0, self._socket_top_local_z], dtype=np.float64
        )

    def _randomize_socket_pose(self) -> float:
        socket_pos = self._socket_init_pos.copy()
        position_config = self._reset_randomization_config["socket_position"]
        socket_z_offset = 0.0
        if position_config["enabled"]:
            low = np.asarray(position_config["low"], dtype=np.float64)
            high = np.asarray(position_config["high"], dtype=np.float64)
            socket_pos[:2] += self._random.uniform(low[:2], high[:2])
            socket_z_offset = (
                float(low[2]) if low[2] == high[2] else float(self._random.uniform(low[2], high[2]))
            )
        socket_pos[2] = self._socket_body_z0 + self.delta_h + socket_z_offset

        yaw_config = self._reset_randomization_config["socket_yaw"]
        socket_yaw = (
            float(self._random.uniform(float(yaw_config["low"]), float(yaw_config["high"])))
            if yaw_config["enabled"]
            else 0.0
        )
        socket_yaw_quat = np.asarray(
            [np.cos(socket_yaw / 2.0), 0.0, 0.0, np.sin(socket_yaw / 2.0)],
            dtype=np.float64,
        )
        socket_quat = self._quat_mul(socket_yaw_quat, self._socket_init_quat)
        self._set_socket_pose(socket_pos, socket_quat)
        self._socket_ori_pose = np.concatenate([socket_pos, socket_quat]).astype(np.float64)
        mujoco.mj_forward(self._model, self._data)
        self._fixed_pos_obs_frame = self._fixed_tip_pos()
        return socket_yaw + self._hand_yaw_offset

    @staticmethod
    def _yaw_from_quat(quat_wxyz: np.ndarray) -> float:
        x_axis = R.from_quat(
            np.asarray(quat_wxyz, dtype=np.float64), scalar_first=True
        ).apply([1.0, 0.0, 0.0])
        return float(np.arctan2(x_axis[1], x_axis[0]))

    def _insert_only_benchmark_reset_layout(self) -> tuple[np.ndarray, float]:
        """Place a fixed held peg and randomize only the socket around it."""

        contract = INSERT_ONLY_BENCHMARK_RESET_V1
        self._set_table_delta_height(contract.table_delta_height_m)

        peg_yaw = self._yaw_from_quat(self._peg_init_quat)
        peg_rot = R.from_euler("z", peg_yaw)
        nominal_socket_rot = self._quat_to_rot(self._socket_init_quat)
        nominal_socket_root = self._socket_init_pos.copy()
        nominal_socket_root[2] = (
            contract.tabletop_and_socket_root_height_m
            + self._socket_root_above_tabletop_z
        )
        nominal_entry = nominal_socket_root + nominal_socket_rot.apply(
            self._socket_entry_local
        )
        fixed_peg_tip = nominal_entry + np.asarray(
            [0.0, 0.0, contract.peg_tip_to_socket_entry_m],
            dtype=np.float64,
        )
        grasp_target = fixed_peg_tip - peg_rot.apply(
            self._rl_peg_tip_local - self._rl_peg_grasp_local
        )

        xy_offset = self._random.uniform(
            -contract.socket_relative_xy_limit_m,
            contract.socket_relative_xy_limit_m,
            size=2,
        )
        relative_yaw = float(
            self._random.uniform(
                -contract.socket_relative_yaw_limit_rad,
                contract.socket_relative_yaw_limit_rad,
            )
        )
        yaw_quat = R.from_euler("z", relative_yaw).as_quat(scalar_first=True)
        socket_quat = self._quat_mul(yaw_quat, self._socket_init_quat)
        socket_rot = self._quat_to_rot(socket_quat)
        desired_entry_xy = fixed_peg_tip[:2] + xy_offset
        socket_pos = nominal_socket_root.copy()
        socket_pos[:2] = desired_entry_xy - socket_rot.apply(
            self._socket_entry_local
        )[:2]
        self._set_socket_pose(socket_pos, socket_quat)
        self._socket_ori_pose = np.concatenate([socket_pos, socket_quat]).astype(
            np.float64
        )
        mujoco.mj_forward(self._model, self._data)
        self._fixed_pos_obs_frame = self._data.site_xpos[
            self.socket_entry_site_id
        ].copy() if self.socket_entry_site_id is not None else self._fixed_tip_pos()
        return grasp_target, peg_yaw + self._hand_yaw_offset

    def _noisy_fixed_pos_obs_frame(self) -> np.ndarray:
        return self._fixed_pos_obs_frame + self._fixed_pos_obs_noise

    @property
    def diagnostic_socket_positions(self) -> dict[str, np.ndarray]:
        return {
            "true": self._fixed_pos_obs_frame.copy(),
            "observed": self._noisy_fixed_pos_obs_frame().copy(),
        }

    def _build_policy_observation_slices(self) -> dict[str, slice]:
        fields = [
            ("fingertip_position", 3),
            ("fingertip_orientation", 4),
            ("relative_yaw_phase", 2),
        ]
        fields.extend((("linear_velocity", 3), ("angular_velocity", 3)))
        if bool(self._wrist_wrench_config.get("actor_observation_enabled", False)):
            fields.append(("wrist_wrench", _RL_WRIST_WRENCH_DIM))
        fields.append(("previous_action", _RL_ACTION_DIM))

        slices = {}
        start = 0
        for name, size in fields:
            slices[name] = slice(start, start + size)
            start += size
        return slices

    @property
    def policy_observation_slices(self) -> dict[str, slice]:
        return dict(self._policy_observation_slices)

    def rollout_snapshot(self) -> SingleArmInsertRolloutSnapshot:
        """Return the public state contract used by offline-policy workflows.

        Every array is copied so callers cannot mutate MuJoCo or controller
        state. Camera entries follow ``camera_keys`` and therefore describe
        exactly the images returned by :meth:`render`.
        """

        critic = self._critic_state_fields()
        camera_positions: dict[str, np.ndarray] = {}
        camera_rotmats: dict[str, np.ndarray] = {}
        camera_fovy_degrees: dict[str, float] = {}
        for key in self.camera_keys:
            camera_id = int(self._camera_key_to_id[key])
            camera_positions[key] = self._data.cam_xpos[camera_id].astype(
                np.float32, copy=True
            )
            camera_rotmats[key] = self._data.cam_xmat[camera_id].reshape(9).astype(
                np.float32, copy=True
            )
            camera_fovy_degrees[key] = float(self._model.cam_fovy[camera_id])

        finger_ids = self._finger_qpos_ids["single"]
        gripper_width = np.asarray(
            [sum(float(self._data.qpos[index]) for index in finger_ids)],
            dtype=np.float32,
        )
        held_pose = np.concatenate(
            (self._data.xpos[self._peg_body_id], self._data.xquat[self._peg_body_id])
        ).astype(np.float32, copy=True)
        fixed_pose = np.concatenate(
            (
                self._data.xpos[self._socket_body_id],
                self._data.xquat[self._socket_body_id],
            )
        ).astype(np.float32, copy=True)
        fixed_positions = self.diagnostic_socket_positions
        policy_slices = {
            name: (int(field_slice.start), int(field_slice.stop))
            for name, field_slice in self._policy_observation_slices.items()
        }
        return SingleArmInsertRolloutSnapshot(
            task_id=str(self.TASK_ID),
            task_variant=str(self.TASK_VARIANT),
            asset_id=None if self.asset_id is None else str(self.asset_id),
            control_dt=float(self.control_dt),
            render_fps=int(self.metadata.get("render_fps", round(1.0 / self.control_dt))),
            policy_observation_slices=policy_slices,
            effective_action_indices=_RL_EFFECTIVE_ACTION_INDICES,
            action_ema_factor=float(self._ema_factor),
            action_ema_enabled=bool(self._action_ema_enabled),
            applied_action=self._actions.astype(np.float32, copy=True),
            previous_applied_action=self._prev_actions.astype(np.float32, copy=True),
            joint_pos=self._data.qpos[self._panda_qpos_ids["single"]].astype(
                np.float32, copy=True
            ),
            joint_vel=self._data.qvel[self._panda_dof_ids["single"]].astype(
                np.float32, copy=True
            ),
            eef_pos=critic["fingertip_pos"].astype(np.float32, copy=True),
            eef_quat_wxyz=critic["fingertip_quat"].astype(np.float32, copy=True),
            eef_linvel=critic["ee_linvel"].astype(np.float32, copy=True),
            eef_angvel=critic["ee_angvel"].astype(np.float32, copy=True),
            wrist_wrench_raw=self._raw_wrist_wrench().astype(np.float32, copy=True),
            wrist_wrench_processed=self._processed_wrist_wrench.astype(
                np.float32, copy=True
            ),
            wrist_wrench_tare=self._wrist_wrench_tare.astype(np.float32, copy=True),
            gripper_width=gripper_width,
            held_pose_wxyz=held_pose,
            fixed_pose_wxyz=fixed_pose,
            fixed_position_true=fixed_positions["true"].astype(np.float32, copy=True),
            fixed_position_observed=fixed_positions["observed"].astype(
                np.float32, copy=True
            ),
            table_delta_height=np.asarray([self.delta_h], dtype=np.float32),
            camera_positions=camera_positions,
            camera_rotmats=camera_rotmats,
            camera_fovy_degrees=camera_fovy_degrees,
        )

    def _sample_observation_noise(self, key: str) -> None:
        target = self._observation_episode_bias if key == "episode_bias_std" else self._observation_step_noise
        global_enabled = bool(self._observation_noise_config.get("enabled", True))
        for name, size in _RL_OBSERVATION_NOISE_DIMS.items():
            field_config = self._observation_noise_config.get(name, {})
            if global_enabled and field_config.get("enabled", False):
                std = np.asarray(field_config.get(key, [0.0] * size), dtype=np.float64)
                target[name] = self._random.randn(size) * std if np.any(std) else np.zeros((size,), dtype=np.float64)
            else:
                target[name] = np.zeros((size,), dtype=np.float64)
        self._fixed_pos_obs_noise = self._observation_noise_value("socket_position")

    def _observation_noise_value(self, name: str) -> np.ndarray:
        return self._observation_episode_bias[name] + self._observation_step_noise[name]

    def _reset_robot_home(self) -> None:
        self._data.qpos[self._panda_qpos_ids["single"]] = _PANDA_HOME
        self._data.qvel[self._panda_dof_ids["single"]] = 0.0
        self._set_gripper_qpos("single", _GRIPPER_HOME_WIDTH)
        mujoco.mj_forward(self._model, self._data)
        self._data.mocap_pos[self._mocap_ids["single"]] = self._data.sensor("franka/flange_pos").data
        self._data.mocap_quat[self._mocap_ids["single"]] = self._data.sensor("franka/flange_quat").data

    def _reset_single_robot_pregrasp(self) -> None:
        self._reset_robot_home()
        self._set_gripper_qpos("single", self._rl_pregrasp_width)

    def _solve_ik_to_site_pose(self, target_pos: np.ndarray, target_quat: np.ndarray) -> bool:
        dof_ids = self._panda_dof_ids["single"]
        qpos_ids = self._panda_qpos_ids["single"]
        target_rot = self._quat_to_rot(target_quat)
        damping = 0.1

        for _ in range(250):
            mujoco.mj_forward(self._model, self._data)
            current_pos = self._data.site_xpos[self.pinch_site_id].copy()
            current_rot = R.from_matrix(self._data.site_xmat[self.pinch_site_id].reshape((3, 3)))
            pos_error = target_pos - current_pos
            rot_error = (target_rot * current_rot.inv()).as_rotvec()
            if np.linalg.norm(pos_error) < 1.0e-3 and np.linalg.norm(rot_error) < 1.0e-3:
                break

            jac_pos = np.zeros((3, self._model.nv), dtype=np.float64)
            jac_rot = np.zeros((3, self._model.nv), dtype=np.float64)
            mujoco.mj_jacSite(self._model, self._data, jac_pos, jac_rot, self.pinch_site_id)
            jac = np.concatenate([jac_pos[:, dof_ids], jac_rot[:, dof_ids]], axis=0)
            delta_pose = np.concatenate([pos_error, rot_error], axis=0)
            lhs = jac @ jac.T + (damping**2) * np.eye(6)
            delta_q = jac.T @ np.linalg.solve(lhs, delta_pose)
            self._data.qpos[qpos_ids] += np.clip(delta_q, -0.05, 0.05)

            for joint_name, qpos_id in zip((f"joint{i}" for i in range(1, 8)), qpos_ids):
                joint_id = self._model.joint(joint_name).id
                if self._model.jnt_limited[joint_id]:
                    lo, hi = self._model.jnt_range[joint_id]
                    self._data.qpos[qpos_id] = np.clip(self._data.qpos[qpos_id], lo, hi)
            self._data.qvel[dof_ids] = 0.0

        mujoco.mj_forward(self._model, self._data)
        self._data.mocap_pos[self._mocap_ids["single"]] = target_pos
        self._data.mocap_quat[self._mocap_ids["single"]] = target_quat / np.linalg.norm(target_quat)
        current_pos = self._data.site_xpos[self.pinch_site_id].copy()
        current_rot = R.from_matrix(self._data.site_xmat[self.pinch_site_id].reshape((3, 3)))
        pos_error = np.linalg.norm(target_pos - current_pos)
        rot_error = np.linalg.norm((target_rot * current_rot.inv()).as_rotvec())
        return bool(pos_error < 2.0e-3 and rot_error < 2.0e-3)

    def _set_peg_pose_from_grasp(self, grasp_pos: np.ndarray, yaw: float, pos_noise: np.ndarray | None = None) -> None:
        peg_rot = R.from_euler("z", float(yaw) - self._hand_yaw_offset)
        peg_quat = peg_rot.as_quat(scalar_first=True)
        noise = np.zeros((3,), dtype=np.float64) if pos_noise is None else np.asarray(pos_noise, dtype=np.float64)
        peg_pos = np.asarray(grasp_pos, dtype=np.float64) + noise - peg_rot.apply(
            self._rl_peg_grasp_local
        )
        self._set_free_joint_pose(self._peg_qpos_adr, self._peg_qvel_adr, peg_pos, peg_quat)
        self._peg_ori_pose = np.concatenate([peg_pos, peg_quat]).astype(np.float64)
        mujoco.mj_forward(self._model, self._data)

    def _apply_peg_gravity_compensation(self) -> None:
        self._data.qfrc_applied[:] = 0.0

    def _arm_mass_matrix(self, dof_ids: np.ndarray) -> np.ndarray:
        full_mass = np.zeros((self._model.nv, self._model.nv), dtype=np.float64)
        try:
            mujoco.mj_fullM(self._model, self._data, full_mass)
        except TypeError:
            mujoco.mj_fullM(self._model, full_mass, self._data.qM)
        return full_mass[np.ix_(dof_ids, dof_ids)]

    def _site_jacobian(self, site_id: int, dof_ids: np.ndarray) -> np.ndarray:
        jac_pos = np.zeros((3, self._model.nv), dtype=np.float64)
        jac_rot = np.zeros((3, self._model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self._model, self._data, jac_pos, jac_rot, site_id)
        return np.concatenate([jac_pos[:, dof_ids], jac_rot[:, dof_ids]], axis=0)

    def _mujoco_opspace_torque(self, reset_controller: bool) -> np.ndarray:
        pos_gains = _RL_RESET_POS_GAINS if reset_controller else self._rollout_pos_gains
        ori_gains = _RL_RESET_ORI_GAINS if reset_controller else self._rollout_ori_gains
        return opspace(
            model=self._model,
            data=self._data,
            site_id=self._site_ids["single"],
            dof_ids=self._panda_dof_ids["single"],
            pos=self._data.mocap_pos[self._mocap_ids["single"]],
            ori=self._data.mocap_quat[self._mocap_ids["single"]],
            joint=_PANDA_HOME,
            gravity_comp=True,
            pos_gains=pos_gains,
            ori_gains=ori_gains,
            damping_ratio=_RL_OPSPACE_DAMPING_RATIO,
        )

    def _isaaclab_prop_gains(self, reset_controller: bool) -> np.ndarray:
        if reset_controller:
            return _RL_ISAACLAB_RESET_PROP_GAINS.copy()
        return np.asarray((*self._rollout_pos_gains, *self._rollout_ori_gains), dtype=np.float64)

    def _isaaclab_deriv_gains(self, reset_controller: bool) -> np.ndarray:
        gains = 2.0 * np.sqrt(self._isaaclab_prop_gains(reset_controller))
        if reset_controller:
            gains[3:] /= 10.0
        return gains

    def _isaaclab_jt_torque(self, reset_controller: bool) -> np.ndarray:
        dof_ids = self._panda_dof_ids["single"]
        qpos_ids = self._panda_qpos_ids["single"]
        site_id = self._site_ids["single"]
        jac = self._site_jacobian(site_id, dof_ids)

        target_pos = self._data.mocap_pos[self._mocap_ids["single"]]
        target_quat = self._data.mocap_quat[self._mocap_ids["single"]]
        target_rot = self._quat_to_rot(target_quat / max(np.linalg.norm(target_quat), 1.0e-8))
        current_pos = self._data.site_xpos[site_id].copy()
        current_rot = R.from_matrix(self._data.site_xmat[site_id].reshape((3, 3)))

        qvel = self._data.qvel[dof_ids].copy()
        site_vel = jac @ qvel
        pose_error = np.concatenate(
            [
                target_pos - current_pos,
                (target_rot * current_rot.inv()).as_rotvec(),
            ],
            axis=0,
        )
        prop_gains = self._isaaclab_prop_gains(reset_controller)
        deriv_gains = self._isaaclab_deriv_gains(reset_controller)
        task_wrench = prop_gains * pose_error - deriv_gains * site_vel
        tau = jac.T @ task_wrench

        mass = self._arm_mass_matrix(dof_ids)
        qpos = self._data.qpos[qpos_ids].copy()
        joint_dist = (_RL_ISAACLAB_DEFAULT_DOF_POS - qpos + np.pi) % (2.0 * np.pi) - np.pi
        u_null = _RL_ISAACLAB_NULLSPACE_STIFFNESS * joint_dist - _RL_ISAACLAB_NULLSPACE_DAMPING * qvel
        mass_inv = np.linalg.pinv(mass, rcond=1.0e-6)
        task_mass_inv = jac @ mass_inv @ jac.T
        task_mass = np.linalg.pinv(task_mass_inv, rcond=1.0e-4)
        jac_bar = mass_inv @ jac.T @ task_mass
        nullspace_filter = np.eye(len(dof_ids), dtype=np.float64) - jac.T @ jac_bar.T
        tau = tau + nullspace_filter @ (mass @ u_null)

        tau = tau + self._data.qfrc_bias[dof_ids]
        return np.clip(tau, -_RL_ISAACLAB_TORQUE_LIMIT, _RL_ISAACLAB_TORQUE_LIMIT)

    @final
    def _compute_arm_torque(self, reset_controller: bool = False) -> np.ndarray:
        if self._controller_mode == "mujoco_opspace":
            return self._mujoco_opspace_torque(reset_controller)
        if self._controller_mode == "isaaclab_jt":
            return self._isaaclab_jt_torque(reset_controller)
        raise RuntimeError(f"Unsupported controller_mode={self._controller_mode!r}.")

    def _close_gripper_and_settle(self) -> None:
        for _ in range(max(1, int(self._gripper_settle_time / self.physics_dt))):
            tau = self._compute_arm_torque(reset_controller=True)
            self._last_arm_tau = tau.copy()
            self._data.ctrl[self._panda_ctrl_ids["single"]] = tau
            self._set_gripper_width("single", self._gripper_hold_width)
            self._apply_peg_gravity_compensation()
            mujoco.mj_step(self._model, self._data)
        mujoco.mj_forward(self._model, self._data)

    def _reset_velocity_buffers(self) -> None:
        self._prev_fingertip_pos = self._data.site_xpos[self.pinch_site_id].copy()
        self._prev_fingertip_quat = self._site_quat(self.pinch_site_id)
        self._ee_linvel[:] = 0.0
        self._ee_angvel[:] = 0.0

    def _update_ee_velocity(self, dt: float) -> None:
        current_pos = self._data.site_xpos[self.pinch_site_id].copy()
        current_quat = self._site_quat(self.pinch_site_id)
        self._ee_linvel = (current_pos - self._prev_fingertip_pos) / dt
        rot_delta = self._quat_to_rot(current_quat) * self._quat_to_rot(self._prev_fingertip_quat).inv()
        self._ee_angvel = rot_delta.as_rotvec() / dt
        self._prev_fingertip_pos = current_pos
        self._prev_fingertip_quat = current_quat

    def _raw_wrist_wrench(self) -> np.ndarray:
        return self._arm_wrist_wrench("single").astype(np.float64, copy=True)

    def _reset_wrist_wrench(self) -> None:
        if bool(self._wrist_wrench_config.get("tare_enabled", True)):
            self._wrist_wrench_tare = self._raw_wrist_wrench()
        else:
            self._wrist_wrench_tare[:] = 0.0
        self._processed_wrist_wrench[:] = 0.0

    def _update_processed_wrist_wrench(self) -> None:
        corrected = self._raw_wrist_wrench() - self._wrist_wrench_tare
        alpha = float(self._wrist_wrench_config.get("ema_alpha", 0.25))
        self._processed_wrist_wrench = (
            alpha * corrected + (1.0 - alpha) * self._processed_wrist_wrench
        )

    def _after_task_reset(self) -> None:
        """Update task-specific state after the common reset has settled."""

    def _use_detailed_reset_info(self) -> bool:
        """Whether reset returns the same complete diagnostics as a step."""
        return False

    def _task_info_fields(self) -> Dict[str, Any]:
        """Return diagnostics owned by a concrete insertion task."""
        return {}

    def _adjust_task_reward_components(
        self,
        metrics: InsertionMetrics,
        components: dict[str, float],
    ) -> dict[str, float]:
        """Apply task-local shaping without changing the shared reward contract."""
        del metrics
        return components

    def _task_reward_total(self, components: dict[str, float]) -> float:
        """Combine reported components into the scalar task reward."""
        return float(sum(components.values()))

    def _benchmark_metric_fields(
        self,
        metrics: InsertionMetrics,
        *,
        task_geometry_success: bool,
        phase_success: bool,
    ) -> Dict[str, Any]:
        """Return canonical post-action metrics consumed by the IL evaluator."""

        config = self._reward_config["tacinsert"]
        xy_threshold = (
            float(config["milestone_xy_threshold_m"])
            if bool(config.get("enabled", False))
            else float(_RL_SUCCESS_XY_THRESHOLD)
        )
        success_fraction = (
            float(config["success_fraction"])
            if bool(config.get("enabled", False))
            else float(_RL_SUCCESS_HEIGHT_FRACTION)
        )
        insertion_depth = max(float(self._rl_socket_height), 1.0e-12)
        yaw_error_deg = (
            None
            if self._asset is None or self._asset.yaw_symmetry_order == 0
            else float(np.rad2deg(abs(metrics.signed_yaw_error_rad)))
        )
        return {
            "wrist_force_n": float(
                np.linalg.norm(self._processed_wrist_wrench[:3])
            ),
            "wrist_torque_nm": float(
                np.linalg.norm(self._processed_wrist_wrench[3:])
            ),
            "alignment_error_m": float(metrics.root_xy),
            "remaining_depth_m": float(metrics.root_z),
            "insertion_progress_fraction": float(
                np.clip(1.0 - metrics.root_z / insertion_depth, 0.0, 1.0)
            ),
            "yaw_error_deg": yaw_error_deg,
            "conditions": {
                "xy_aligned": bool(metrics.root_xy < xy_threshold),
                "depth_reached": bool(
                    metrics.root_z < insertion_depth * success_fraction
                ),
                "phase_aligned": bool(phase_success),
                "task_geometry_valid": bool(task_geometry_success),
            },
        }

    def benchmark_metrics(self) -> Dict[str, Any]:
        """Return current post-action metrics without changing the RL info contract."""

        metrics = self.compute_task_metrics()
        config = self._reward_config["tacinsert"]
        if bool(config.get("enabled", False)):
            root_success = self._success_mask_for_threshold(
                float(config["success_fraction"]),
                float(config["milestone_xy_threshold_m"]),
            )
        else:
            root_success = self._success_mask_for_threshold(
                _RL_SUCCESS_HEIGHT_FRACTION
            )
        connector_diagnostics_applicable = bool(
            self._asset and self._asset.connector_diagnostics_applicable
        )
        task_geometry_success = bool(root_success)
        if connector_diagnostics_applicable:
            task_geometry_success = bool(
                root_success
                and self._max_penetration_between_bodies(
                    {int(self._peg_body_id)},
                    {int(self._socket_body_id)},
                )
                <= insert_assets.CONNECTOR_STRICT_PENETRATION_TOLERANCE_M
            )
        return self._benchmark_metric_fields(
            metrics,
            task_geometry_success=task_geometry_success,
            phase_success=self._phase_success(),
        )

    @final
    def reset(self, seed=None, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        self._set_seed(seed)
        mujoco.mj_resetData(self._model, self._data)
        self._configure_single_rl_physics()
        if self._use_insert_only_benchmark_reset:
            grasp_target, fixed_hand_yaw = (
                self._insert_only_benchmark_reset_layout()
            )
        else:
            self._randomize_table_height()
            socket_yaw = self._randomize_socket_pose()
        self._sample_observation_noise("episode_bias_std")
        self._sample_observation_noise("step_noise_std")
        self._reset_single_robot_pregrasp()

        fixed_tip = self._fixed_pos_obs_frame.copy()
        ik_solved = False
        for ik_attempt in range(20):
            if self._use_insert_only_benchmark_reset:
                self._current_yaw = fixed_hand_yaw
            else:
                hand_config = self._reset_randomization_config["hand_position"]
                hand_noise = (
                    self._random.uniform(hand_config["low"], hand_config["high"])
                    if hand_config["enabled"]
                    else np.zeros((3,), dtype=np.float64)
                )
                if ik_attempt == 19:
                    hand_noise[:] = 0.0
                grasp_target = fixed_tip + self._rl_initial_hand_pos + hand_noise
                yaw_config = self._reset_randomization_config["hand_yaw"]
                yaw_noise = (
                    float(
                        self._random.uniform(
                            float(yaw_config["low"]),
                            float(yaw_config["high"]),
                        )
                    )
                    if yaw_config["enabled"]
                    else 0.0
                )
                self._current_yaw = socket_yaw + yaw_noise
            target_quat = self._down_quat(self._current_yaw)
            ik_solved = self._solve_ik_to_site_pose(grasp_target, target_quat)
            if ik_solved:
                break
            if ik_attempt < 19:
                self._reset_single_robot_pregrasp()

        held_config = self._reset_randomization_config["held_peg_position"]
        held_noise = (
            np.zeros((3,), dtype=np.float64)
            if self._use_insert_only_benchmark_reset
            else self._random.uniform(held_config["low"], held_config["high"])
            if held_config["enabled"]
            else np.zeros((3,), dtype=np.float64)
        )
        self._set_peg_pose_from_grasp(self._data.site_xpos[self.pinch_site_id], self._current_yaw, held_noise)
        self._close_gripper_and_settle()
        if self._use_insert_only_benchmark_reset:
            # Settling can pull different assets down by different amounts.
            # Restore the one canonical grasp pose so the published reset
            # state keeps the tip-to-entry gap exactly at 28 mm.
            self._solve_ik_to_site_pose(grasp_target, target_quat)
            self._set_peg_pose_from_grasp(
                grasp_target,
                self._current_yaw,
                np.zeros((3,), dtype=np.float64),
            )

        if self.randomize:
            self.randomize_lighting()
            self.randomize_camera()
            self.randomize_desktop_texture()

        if self._randomize_dynamics:
            mass = float(self._random.uniform(*self._dynamics_mass_scale_range))
            self._apply_body_dynamics_scale(self._peg_body_id, self._peg_mass0, self._peg_inertia0, mass)
            mass = float(self._random.uniform(*self._dynamics_mass_scale_range))
            self._apply_body_dynamics_scale(
                self._socket_body_id,
                self._socket_mass0,
                self._socket_inertia0,
                mass,
            )

        self.env_step = 0
        self._actions[:] = 0.0
        self._prev_actions[:] = 0.0
        self._success_started = False
        self._success_counter = 0
        self._reset_velocity_buffers()
        self._reset_wrist_wrench()
        self._last_reward_components = {}
        self._after_task_reset()
        reset_metrics = self.compute_task_metrics()
        self._previous_root_xy = float(reset_metrics.root_xy)
        self._previous_root_z = float(reset_metrics.root_z)
        observation = self._compute_observation()
        if not self._use_detailed_reset_info():
            return observation, {"succeed": False}
        reward = self._compute_reward()
        return observation, self._compute_info(False, reward)

    def _clean_observation(self) -> np.ndarray:
        fingertip_pos = self._data.site_xpos[self.pinch_site_id]
        fingertip_quat = self._site_quat(self.pinch_site_id)
        fields = [
            fingertip_pos - self._fixed_pos_obs_frame,
            fingertip_quat,
            self._symmetry_phase_features(source=self._phase_observation_source),
        ]
        fields.extend((self._ee_linvel, self._ee_angvel))
        if bool(self._wrist_wrench_config.get("actor_observation_enabled", False)):
            fields.append(self._processed_wrist_wrench)
        fields.append(self._prev_actions)
        obs = np.concatenate(fields, axis=0)
        return obs.astype(np.float32, copy=False)

    @final
    def _compute_policy_observation(self) -> np.ndarray:
        clean = self._clean_observation().astype(np.float64)
        slices = self._policy_observation_slices
        socket_noise = self._observation_noise_value("socket_position")
        fingertip_noise = self._observation_noise_value("fingertip_position")
        clean[slices["fingertip_position"]] += fingertip_noise - socket_noise

        orientation_noise = self._observation_noise_value("fingertip_orientation")
        if np.any(orientation_noise):
            orientation_slice = slices["fingertip_orientation"]
            clean[orientation_slice] = (
                R.from_rotvec(orientation_noise) * self._quat_to_rot(clean[orientation_slice])
            ).as_quat(scalar_first=True)
        relative_yaw_noise = float(self._observation_noise_value("relative_yaw")[0])
        clean[slices["relative_yaw_phase"]] = self._symmetry_phase_features(
            source=self._phase_observation_source,
            yaw_noise_rad=relative_yaw_noise,
        )
        clean[slices["linear_velocity"]] += self._observation_noise_value("linear_velocity")
        clean[slices["angular_velocity"]] += self._observation_noise_value("angular_velocity")
        if "wrist_wrench" in slices:
            clean[slices["wrist_wrench"]] += self._observation_noise_value("wrist_wrench")
        previous_action_slice = slices["previous_action"]
        clean[previous_action_slice] = np.clip(
            clean[previous_action_slice] + self._observation_noise_value("previous_action"),
            -1.0,
            1.0,
        )
        return clean.astype(np.float32, copy=False)

    def _critic_state_fields(self) -> dict[str, np.ndarray]:
        fingertip_pos = self._data.site_xpos[self.pinch_site_id].copy()
        fingertip_rot = self._quat_to_rot(self._site_quat(self.pinch_site_id))
        fixed_pos = self._target_root_pos().copy()
        fixed_rot = self._body_rot(self._socket_body_id)
        held_pos = self._data.xpos[self._peg_body_id].copy()
        return {
            "fingertip_pos": fingertip_pos,
            "fingertip_pos_rel_fixed": fingertip_pos - fixed_pos,
            "fingertip_quat": self._rot_to_quat(fingertip_rot),
            "fingertip_quat_rel_fixed": self._rot_to_quat(fixed_rot.inv() * fingertip_rot),
            "ee_linvel": self._ee_linvel.copy(),
            "ee_angvel": self._ee_angvel.copy(),
            "wrist_wrench": self._processed_wrist_wrench.copy(),
            "joint_pos": self._data.qpos[self._panda_qpos_ids["single"]].copy(),
            "held_pos": held_pos,
            "held_pos_rel_fixed": held_pos - fixed_pos,
            "held_quat": self._rot_to_quat(self._body_rot(self._peg_body_id)),
            "fixed_pos": fixed_pos,
            "fixed_quat": self._rot_to_quat(fixed_rot),
            "task_prop_gains": np.asarray(
                (*self._rollout_pos_gains, *self._rollout_ori_gains), dtype=np.float64
            ),
            "ema_factor": np.asarray([self._ema_factor], dtype=np.float64),
            "pos_threshold": self._pos_action_threshold.copy(),
            "rot_threshold": self._rot_action_threshold.copy(),
            "held_peg_mass": np.asarray([self._model.body_mass[self._peg_body_id]], dtype=np.float64),
            "socket_mass": np.asarray([self._model.body_mass[self._socket_body_id]], dtype=np.float64),
            "previous_action": self._prev_actions.copy(),
        }

    @final
    def _compute_critic_state(self) -> np.ndarray:
        fields = self._critic_state_fields()
        return np.concatenate([fields[name] for name in self._critic_state_order]).astype(
            np.float32, copy=False
        )

    @final
    def _compute_observation(self) -> np.ndarray | dict[str, np.ndarray]:
        policy_obs = self._compute_policy_observation()
        if not self._asymmetric_enabled:
            return policy_obs
        return {"policy": policy_obs, "critic": self._compute_critic_state()}

    def _peg_axis(self) -> np.ndarray:
        axis = self._data.site_xpos[self.peg_tip_site_id] - self._data.site_xpos[self.peg_grasp_site_id]
        return axis / max(np.linalg.norm(axis), 1.0e-8)

    def _body_rot(self, body_id: int) -> R:
        return R.from_matrix(self._data.xmat[body_id].reshape((3, 3)))

    def _keypoint_distance(self) -> float:
        peg_pos = self._data.xpos[self._peg_body_id]
        peg_rot = self._body_rot(self._peg_body_id)
        socket_pos = self._data.xpos[self._socket_body_id]
        socket_rot = self._body_rot(self._socket_body_id)
        offsets = (np.linspace(0.0, 1.0, _RL_NUM_KEYPOINTS) - 0.5) * _RL_KEYPOINT_SCALE
        held_keypoints = np.asarray([peg_pos + peg_rot.apply([0.0, 0.0, offset]) for offset in offsets])
        target_keypoints = np.asarray([socket_pos + socket_rot.apply([0.0, 0.0, offset]) for offset in offsets])
        return float(np.linalg.norm(held_keypoints - target_keypoints, axis=1).mean())

    def _target_root_pos(self) -> np.ndarray:
        """Return the original baseline success target: the socket body root."""
        return self._data.xpos[self._socket_body_id]

    def _success_mask_for_threshold(
        self,
        height_fraction: float,
        xy_threshold: float = _RL_SUCCESS_XY_THRESHOLD,
    ) -> bool:
        peg_root = self._data.xpos[self._peg_body_id]
        socket_root = self._target_root_pos()
        xy_dist = float(np.linalg.norm(peg_root[:2] - socket_root[:2]))
        z_disp = float(peg_root[2] - socket_root[2])
        return xy_dist < xy_threshold and z_disp < self._rl_socket_height * height_fraction

    def _tip_target_pos(self) -> np.ndarray:
        socket_rot = self._data.xmat[self._socket_body_id].reshape((3, 3))
        return self._target_root_pos() + socket_rot @ self._rl_peg_tip_local

    def _tip_to_socket_metrics(self) -> tuple[float, float]:
        peg_tip = self._data.site_xpos[self.peg_tip_site_id]
        socket_tip = self._tip_target_pos()
        xy_dist = float(np.linalg.norm(peg_tip[:2] - socket_tip[:2]))
        z_disp = float(peg_tip[2] - socket_tip[2])
        return xy_dist, z_disp

    def _root_to_socket_metrics(self) -> tuple[float, float]:
        peg_root = self._data.xpos[self._peg_body_id]
        socket_root = self._target_root_pos()
        xy_dist = float(np.linalg.norm(peg_root[:2] - socket_root[:2]))
        z_disp = float(peg_root[2] - socket_root[2])
        return xy_dist, z_disp

    def _max_penetration_between_bodies(self, body_ids_a: set[int], body_ids_b: set[int]) -> float:
        max_penetration = 0.0
        for i in range(int(self._data.ncon)):
            contact = self._data.contact[i]
            body1 = int(self._model.geom_bodyid[int(contact.geom1)])
            body2 = int(self._model.geom_bodyid[int(contact.geom2)])
            if (body1 in body_ids_a and body2 in body_ids_b) or (
                body2 in body_ids_a and body1 in body_ids_b
            ):
                max_penetration = max(max_penetration, max(0.0, -float(contact.dist)))
        return float(max_penetration)

    def _peg_tilt_deg(self) -> float:
        alignment = float(np.clip(np.dot(self._peg_axis(), np.asarray([0.0, 0.0, -1.0])), -1.0, 1.0))
        return float(np.rad2deg(np.arccos(alignment)))

    def _peg_angvel_norm(self) -> float:
        angvel = self._data.qvel[self._peg_qvel_adr + 3 : self._peg_qvel_adr + 6]
        return float(np.linalg.norm(angvel))

    def _peg_qacc_max(self) -> float:
        peg_slice = slice(self._peg_qvel_adr, self._peg_qvel_adr + 6)
        return float(np.max(np.abs(self._data.qacc[peg_slice])))

    def _pinch_to_grasp_dist(self) -> float:
        return float(
            np.linalg.norm(
                self._data.site_xpos[self.pinch_site_id]
                - self._data.site_xpos[self.peg_grasp_site_id]
            )
        )

    def _arm_tau_saturation_frac(self) -> float:
        ctrl_ids = self._panda_ctrl_ids["single"]
        ctrl_range = self._model.actuator_ctrlrange[ctrl_ids]
        limits = np.maximum(np.abs(ctrl_range[:, 0]), np.abs(ctrl_range[:, 1]))
        finite = np.isfinite(limits) & (limits > 0.0)
        if not np.any(finite):
            return 0.0
        saturated = np.abs(self._last_arm_tau[finite]) >= 0.98 * limits[finite]
        return float(np.mean(saturated))

    def _detect_mujoco_warning(self) -> bool:
        warnings = getattr(self._data, "warning", None)
        if warnings is None:
            return False
        try:
            return any(int(warning.number) > 0 for warning in warnings)
        except TypeError:
            return bool(np.any(np.asarray(warnings) > 0))

    def _compute_success_metrics(self) -> bool:
        config = self._reward_config["tacinsert"]
        if bool(config.get("enabled", False)):
            geometry_success = self._success_mask_for_threshold(
                float(config["success_fraction"]),
                float(config["milestone_xy_threshold_m"]),
            )
        else:
            geometry_success = self._success_mask_for_threshold(
                _RL_SUCCESS_HEIGHT_FRACTION
            )
        return bool(geometry_success and self._phase_success())

    @final
    def _invalid_physics_reason(
        self,
        obs: np.ndarray | dict[str, np.ndarray] | None = None,
        reward: float | None = None,
    ) -> str:
        peg_body_ids = {int(self._peg_body_id)}
        peg_table_penetration = self._max_penetration_between_bodies(
            peg_body_ids,
            {int(self._table_body_id)},
        )
        if peg_table_penetration > self._invalid_peg_table_penetration:
            return "peg_table_penetration"
        if self._safety_profile == "current":
            return ""
        obs_values = obs.values() if isinstance(obs, dict) else (() if obs is None else (obs,))
        if any(not np.isfinite(value).all() for value in obs_values):
            return "nonfinite_obs"
        if reward is not None and not np.isfinite(reward):
            return "nonfinite_reward"
        if not np.isfinite(self._data.qpos).all() or not np.isfinite(self._data.qvel).all():
            return "nonfinite_state"
        peg_qacc = self._peg_qacc_max()
        if not np.isfinite(peg_qacc):
            return "nonfinite_peg_qacc"
        if peg_qacc > self._invalid_physics_qacc_threshold:
            return "peg_qacc"

        socket_body_ids = {int(self._socket_body_id)}
        finger_peg_pen = self._max_penetration_between_bodies(self._finger_body_ids, peg_body_ids)
        if finger_peg_pen > self._invalid_finger_peg_penetration:
            return "finger_peg_penetration"
        peg_socket_pen = self._max_penetration_between_bodies(peg_body_ids, socket_body_ids)
        if peg_socket_pen > self._invalid_peg_socket_penetration:
            return "peg_socket_penetration"
        if self._peg_tilt_deg() > self._invalid_peg_tilt_deg:
            return "peg_tilt"
        if self._pinch_to_grasp_dist() > self._invalid_pinch_to_grasp:
            return "pinch_to_grasp"
        return ""

    def _legacy_reward(self) -> float:
        keypoint_dist = self._keypoint_distance()
        reward = 0.0
        reward += self._squashing_fn(keypoint_dist, *_RL_KEYPOINT_COEF_BASELINE)
        reward += self._squashing_fn(keypoint_dist, *_RL_KEYPOINT_COEF_COARSE)
        reward += self._squashing_fn(keypoint_dist, *_RL_KEYPOINT_COEF_FINE)
        reward += 1.0 if self._success_mask_for_threshold(_RL_ENGAGE_HEIGHT_FRACTION) else 0.0
        reward += 1.0 if self._compute_success_metrics() else 0.0
        return float(reward)

    def _force_limit_reward(self, force_norm: float) -> float:
        config = self._reward_config["tacinsert"]["force_limit"]
        if not bool(config.get("enabled", True)):
            return 0.0
        excess = max(float(force_norm) - float(config["threshold_n"]), 0.0)
        return -float(config["excess_squared_scale"]) * excess**2

    def _yaw_symmetry_order(self) -> int:
        return self._asset.yaw_symmetry_order if self._asset else 0

    def _relative_signed_yaw_rad(self, *, source: str = "peg") -> float:
        if source == "peg":
            source_rot = self._body_rot(self._peg_body_id)
        elif source == "fingertip":
            source_rot = R.from_matrix(
                self._data.site_xmat[self.pinch_site_id].reshape((3, 3))
            )
        else:
            raise ValueError(f"Unknown relative yaw source: {source!r}")
        relative = self._body_rot(self._socket_body_id).inv() * source_rot
        matrix = relative.as_matrix()
        return float(np.arctan2(matrix[1, 0], matrix[0, 0]))

    def _symmetry_aware_signed_yaw_error_rad(
        self, *, source: str = "peg"
    ) -> float:
        symmetry_order = self._yaw_symmetry_order()
        if symmetry_order == 0:
            return 0.0
        yaw = self._relative_signed_yaw_rad(source=source)
        period = 2.0 * np.pi / symmetry_order
        return float((yaw + 0.5 * period) % period - 0.5 * period)

    def _symmetry_aware_yaw_error_rad(self) -> float:
        return abs(self._symmetry_aware_signed_yaw_error_rad())

    def _symmetry_phase_features(
        self,
        *,
        source: str = "peg",
        yaw_noise_rad: float = 0.0,
    ) -> np.ndarray:
        order = self._yaw_symmetry_order()
        phase = order * (
            self._symmetry_aware_signed_yaw_error_rad(source=source)
            + float(yaw_noise_rad)
        )
        return np.asarray([np.sin(phase), np.cos(phase)], dtype=np.float64)

    def _phase_success(self) -> bool:
        if self._yaw_symmetry_order() == 0:
            return True
        tolerance = self._asset.phase_tolerance_deg if self._asset else None
        if tolerance is None:
            return True
        return bool(
            self._symmetry_aware_yaw_error_rad()
            <= np.deg2rad(float(tolerance))
        )

    @final
    def _compute_reward(self) -> float:
        config = self._reward_config["tacinsert"]
        if not bool(config.get("enabled", False)):
            reward = self._legacy_reward()
            self._last_reward_components = {"reward_legacy": reward}
            return reward

        metrics = self.compute_task_metrics()
        xy_dist, z_disp = metrics.root_xy, metrics.root_z
        xy_progress = self._previous_root_xy - xy_dist
        z_progress = self._previous_root_z - z_disp
        self._previous_root_xy = xy_dist
        self._previous_root_z = z_disp
        xy_reward = float(config["xy_dist_scale"]) * self._tacinsert_squashing_fn(
            xy_dist, *config["xy_dist_coef"]
        )
        xy_reward += float(config.get("xy_progress_scale", 0.0)) * xy_progress
        xy_gate = float(np.exp(-float(config["z_gate_sharpness"]) * xy_dist))
        z_reward = (
            float(config["z_dist_scale"])
            * self._tacinsert_squashing_fn(abs(z_disp), *config["z_dist_coef"])
            * xy_gate
        )
        phase_config = config.get("phase_gating", {})
        strict_phase_gate = float(self._phase_success())
        symmetry_order = self._asset.yaw_symmetry_order if self._asset else 0
        phase_error = abs(float(metrics.signed_yaw_error_rad))
        if symmetry_order:
            normalized_phase = (
                float(symmetry_order) * metrics.signed_yaw_error_rad
            )
            coarse_phase_gate = float(
                np.clip(0.5 * (np.cos(normalized_phase) + 1.0), 0.0, 1.0)
            )
            phase_tolerance_deg = (
                self._asset.phase_tolerance_deg if self._asset else None
            )
            if phase_tolerance_deg is not None:
                tolerance_rad = np.deg2rad(float(phase_tolerance_deg))
                symmetry_error = abs(
                    (normalized_phase + np.pi) % (2.0 * np.pi) - np.pi
                ) / float(symmetry_order)
                fine_phase_gate = (
                    1.0
                    / (1.0 + (symmetry_error / tolerance_rad) ** 2)
                ) ** float(
                    phase_config.get("z_gate_periodic_sharpness", 1.0)
                )
            else:
                fine_phase_gate = coarse_phase_gate
            periodic_phase_gate = (
                0.8 * coarse_phase_gate + 0.2 * fine_phase_gate
            )
        else:
            periodic_phase_gate = 1.0
        phase_gate_mode = str(
            phase_config.get("mode", "periodic_smooth")
        )
        if phase_gate_mode == "periodic_smooth":
            z_phase_gate = periodic_phase_gate
            milestone_phase_gate = strict_phase_gate
        elif phase_gate_mode == "threshold":
            z_phase_gate = float(
                phase_error
                <= np.deg2rad(
                    float(phase_config.get("z_gate_threshold_deg", 5.0))
                )
            )
            milestone_phase_gate = float(
                phase_error
                <= np.deg2rad(
                    float(
                        phase_config.get("milestone_threshold_deg", 3.0)
                    )
                )
            )
        else:
            raise ValueError(
                f"Unknown phase_gating.mode={phase_gate_mode!r}"
            )
        if bool(phase_config.get("z_gate_enabled", True)):
            z_reward *= z_phase_gate
        z_reward += (
            float(config.get("z_progress_scale", 0.0))
            * z_progress
            * xy_gate
            * (
                z_phase_gate
                if bool(phase_config.get("z_gate_enabled", True))
                else 1.0
            )
        )
        orientation_config = config.get("orientation", {})
        orientation_reward = 0.0
        if bool(orientation_config.get("enabled", False)):
            orientation_mode = str(orientation_config.get("mode", "none"))
            if orientation_mode == "gear_local_phase":
                if not isinstance(metrics, GearMetrics):
                    raise ValueError(
                        "gear_local_phase orientation reward requires GearMetrics"
                    )
                axial_gate = float(
                    np.clip(
                        (
                            float(
                                orientation_config["axial_gate_start_m"]
                            )
                            - metrics.front_to_entry_z
                        )
                        / (
                            float(
                                orientation_config["axial_gate_start_m"]
                            )
                            + float(
                                orientation_config[
                                    "axial_gate_full_depth_m"
                                ]
                            )
                        ),
                        0.0,
                        1.0,
                    )
                )
                local_xy_gate = float(
                    np.exp(
                        -float(orientation_config["xy_gate_sharpness"])
                        * metrics.front_to_entry_xy
                    )
                )
                phase_alignment = 0.5 * (
                    1.0
                    + np.cos(
                        float(symmetry_order)
                        * metrics.signed_yaw_error_rad
                    )
                )
                orientation_reward = (
                    float(orientation_config["scale"])
                    * local_xy_gate
                    * axial_gate
                    * float(phase_alignment)
                )
            elif orientation_mode == "squashed_phase_error":
                orientation_reward = float(
                    float(orientation_config["scale"])
                    * self._tacinsert_squashing_fn(
                        phase_error,
                        *orientation_config["dist_coef"],
                    )
                )
            else:
                raise ValueError(
                    f"Unknown orientation reward mode={orientation_mode!r}"
                )
        action_reward = -float(config["action_penalty_scale"]) * float(
            np.linalg.norm(self._actions)
        )
        action_gradient_reward = -float(config["action_gradient_penalty_scale"]) * float(
            np.linalg.norm(self._actions - self._prev_actions)
        )
        xy_threshold = float(config["milestone_xy_threshold_m"])
        if not bool(phase_config.get("milestone_gate_enabled", True)):
            milestone_phase_gate = 1.0
        engage_half_reward = float(config["engage_half_scale"]) * float(
            self._success_mask_for_threshold(float(config["engage_half_fraction"]), xy_threshold)
        ) * milestone_phase_gate
        engage_reward = float(config["engage_scale"]) * float(
            self._success_mask_for_threshold(float(config["engage_fraction"]), xy_threshold)
        ) * milestone_phase_gate
        success_reward = float(config["success_scale"]) * float(
            self._success_mask_for_threshold(float(config["success_fraction"]), xy_threshold)
        ) * milestone_phase_gate
        force_limit_reward = self._force_limit_reward(
            float(np.linalg.norm(self._processed_wrist_wrench[:3]))
        )
        self._last_reward_components = {
            "reward_xy": xy_reward,
            "reward_z": z_reward,
            "reward_orientation": orientation_reward,
            "reward_action": action_reward,
            "reward_action_gradient": action_gradient_reward,
            "reward_engage_half": engage_half_reward,
            "reward_engage": engage_reward,
            "reward_success": success_reward,
            "reward_force_limit": force_limit_reward,
        }
        self._last_reward_components = self._adjust_task_reward_components(
            metrics,
            self._last_reward_components,
        )
        reward = self._task_reward_total(self._last_reward_components)
        return reward

    @final
    def _compute_info(self, success: bool, reward: float, invalid_physics_reason: str = "") -> Dict[str, Any]:
        metrics = self.compute_task_metrics()
        peg_body_ids = {int(self._peg_body_id)}
        socket_body_ids = {int(self._socket_body_id)}
        signed_yaw_error_rad = metrics.signed_yaw_error_rad
        peg_socket_penetration = self._max_penetration_between_bodies(
            peg_body_ids,
            socket_body_ids,
        )
        peg_table_penetration = self._max_penetration_between_bodies(
            peg_body_ids,
            {int(self._table_body_id)},
        )
        config = self._reward_config["tacinsert"]
        if bool(config.get("enabled", False)):
            root_success = self._success_mask_for_threshold(
                float(config["success_fraction"]),
                float(config["milestone_xy_threshold_m"]),
            )
        else:
            root_success = self._success_mask_for_threshold(_RL_SUCCESS_HEIGHT_FRACTION)
        connector_diagnostics_applicable = bool(
            self._asset and self._asset.connector_diagnostics_applicable
        )
        connector_penetration_success = bool(
            root_success
            and connector_diagnostics_applicable
            and peg_socket_penetration
            <= insert_assets.CONNECTOR_STRICT_PENETRATION_TOLERANCE_M
        )
        task_geometry_success = bool(
            root_success
            and (
                not connector_diagnostics_applicable
                or connector_penetration_success
            )
        )
        phase_success = self._phase_success()
        strict_success = bool(task_geometry_success and phase_success)
        info = {
            "succeed": strict_success,
            "is_success": strict_success,
            "position_success": bool(root_success),
            "task_geometry_success": task_geometry_success,
            "phase_success": phase_success,
            "strict_success": strict_success,
            "connector_diagnostics_applicable": connector_diagnostics_applicable,
            "asset_id": self.asset_id or "",
            "task_id": self.TASK_ID,
            "task_variant": self.TASK_VARIANT,
            "reward": float(reward),
            "keypoint_dist": metrics.keypoint_distance,
            "tip_to_socket_xy": metrics.tip_xy,
            "tip_to_socket_z": metrics.tip_z,
            "root_to_socket_xy": metrics.root_xy,
            "root_to_socket_z": metrics.root_z,
            "peg_tilt_deg": metrics.peg_tilt_deg,
            "signed_yaw_error_rad": signed_yaw_error_rad,
            "signed_yaw_error_deg": float(np.rad2deg(signed_yaw_error_rad)),
            "yaw_error_rad": abs(signed_yaw_error_rad),
            "yaw_error_deg": float(np.rad2deg(abs(signed_yaw_error_rad))),
            "peg_angvel_norm": self._peg_angvel_norm(),
            "peg_qacc_max": self._peg_qacc_max(),
            "pinch_to_grasp_dist": self._pinch_to_grasp_dist(),
            "finger_peg_max_penetration": self._max_penetration_between_bodies(
                self._finger_body_ids,
                peg_body_ids,
            ),
            "hand_socket_max_penetration": self._max_penetration_between_bodies(
                self._hand_body_ids,
                socket_body_ids,
            ),
            "peg_socket_max_penetration": peg_socket_penetration,
            "peg_table_max_penetration": peg_table_penetration,
            "contact_count": int(self._data.ncon),
            "arm_tau_norm": float(np.linalg.norm(self._last_arm_tau)),
            "arm_tau_max_abs": float(np.max(np.abs(self._last_arm_tau))),
            "arm_tau_saturation_frac": self._arm_tau_saturation_frac(),
            "action_norm": float(np.linalg.norm(self._actions)),
            "action_delta_norm": float(np.linalg.norm(self._actions - self._prev_actions)),
            "filtered_yaw_action": float(self._actions[5]),
            "step_wall_time": float(self._last_step_wall_time),
            "mujoco_warning": bool(self._last_mujoco_warning),
            "invalid_physics": bool(invalid_physics_reason),
            "invalid_physics_reason": str(invalid_physics_reason),
            "controller_mode": self._controller_mode,
            "controller_preset": self._controller_preset,
            "safety_profile": self._safety_profile,
            "held_peg_mass": float(self._model.body_mass[self._peg_body_id]),
            "held_peg_mass_scale": float(self._model.body_mass[self._peg_body_id] / self._held_peg_xml_mass),
            "gripper_hold_width": float(self._gripper_hold_width),
            "gripper_stiffness": float(self._gripper_stiffness),
            "gripper_damping": float(self._gripper_damping),
            "gripper_force_limit": float(self._gripper_force_limit),
            "physics_profile": self._physics_profile,
            "rl_peg_grip_width": float(self._rl_peg_grip_width),
            "rl_pregrasp_width": float(self._rl_pregrasp_width),
            "rl_initial_hand_z": float(self._rl_initial_hand_pos[2]),
            "wrist_force_norm": float(np.linalg.norm(self._processed_wrist_wrench[:3])),
            "wrist_torque_norm": float(np.linalg.norm(self._processed_wrist_wrench[3:])),
        }
        info.update(self._last_reward_components)
        info.update(self._task_info_fields())
        return info

    @final
    def _target_pose_from_action(
        self,
        action: np.ndarray,
        *,
        constrain_workspace: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        fingertip_pos = self._data.site_xpos[self.pinch_site_id].copy()
        pos_action = action[:3] * self._pos_action_threshold
        target_pos = fingertip_pos + pos_action
        if constrain_workspace:
            fixed_pos_action_frame = self._noisy_fixed_pos_obs_frame()
            delta_from_socket = np.clip(
                target_pos - fixed_pos_action_frame,
                -self._pos_action_bounds,
                self._pos_action_bounds,
            )
            target_pos = fixed_pos_action_frame + delta_from_socket

        yaw_delta = float(action[5] * self._rot_action_threshold[2])
        self._current_yaw += yaw_delta
        target_quat = self._down_quat(self._current_yaw)
        return target_pos, target_quat

    @final
    def _advance_single_arm_target(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray,
        *,
        step_start: float,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Advance control, physics, sensors, reward, and observations.

        Action validation, clipping, smoothing, and representation conversion
        deliberately happen before this boundary.
        """

        self._data.mocap_pos[self._mocap_ids["single"]] = target_pos
        self._data.mocap_quat[self._mocap_ids["single"]] = target_quat
        self._set_gripper_width("single", self._gripper_hold_width)

        for _ in range(self._n_substeps):
            tau = self._compute_arm_torque(reset_controller=False)
            self._last_arm_tau = tau.copy()
            self._data.ctrl[self._panda_ctrl_ids["single"]] = tau
            self._apply_peg_gravity_compensation()
            mujoco.mj_step(self._model, self._data)

        self.env_step += 1
        self._update_ee_velocity(self.control_dt)
        self._update_processed_wrist_wrench()
        self._last_step_wall_time = time.time() - step_start
        self._last_mujoco_warning = self._detect_mujoco_warning()
        success = self._compute_success_metrics()
        reward = self._compute_reward()
        self._sample_observation_noise("step_noise_std")
        obs = self._compute_observation()
        invalid_physics_reason = self._invalid_physics_reason(obs, reward)
        terminated = False
        truncated = bool(self.env_step >= self._max_episode_steps or invalid_physics_reason)

        if self.render_mode == "human":
            try:
                self._ensure_viewer().render("human")
            except Exception:
                pass

        return obs, reward, terminated, truncated, self._compute_info(success, reward, invalid_physics_reason)

    @final
    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute the unchanged RL action contract, including clipping and EMA."""

        step_start = time.time()
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (_RL_ACTION_DIM,):
            raise ValueError(f"Expected single-arm RL action shape ({_RL_ACTION_DIM},), got {action.shape}.")
        action = np.clip(action, -1.0, 1.0)
        self._prev_actions = self._actions.copy()
        self._actions = (
            self._ema_factor * action + (1.0 - self._ema_factor) * self._actions
            if self._action_ema_enabled
            else action.copy()
        )

        target_pos, target_quat = self._target_pose_from_action(
            self._actions,
            constrain_workspace=True,
        )
        return self._advance_single_arm_target(
            target_pos,
            target_quat,
            step_start=step_start,
        )

    @final
    def step_imitation_action(
        self,
        action,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute an imitation-policy action without clipping or EMA.

        The six values retain the task's delta-pose interpretation, but neither
        the values nor their resulting target position are clipped by the eval
        path.  Existing actuator/controller limits remain part of the physical
        environment.
        """

        step_start = time.time()
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (_RL_ACTION_DIM,):
            raise ValueError(
                f"Expected single-arm imitation action shape ({_RL_ACTION_DIM},), "
                f"got {action.shape}."
            )
        if not np.isfinite(action).all():
            raise ValueError("Single-arm imitation action contains NaN or Inf")
        self._prev_actions = self._actions.copy()
        self._actions = action.copy()
        target_pos, target_quat = self._target_pose_from_action(
            self._actions,
            constrain_workspace=False,
        )
        return self._advance_single_arm_target(
            target_pos,
            target_quat,
            step_start=step_start,
        )

    def _set_peg_to_success_pose(self) -> None:
        socket_root = self._data.xpos[self._socket_body_id].copy()
        socket_quat = self._body_rot(self._socket_body_id).as_quat(scalar_first=True)
        self._set_free_joint_pose(self._peg_qpos_adr, self._peg_qvel_adr, socket_root, socket_quat)
        self._peg_ori_pose = np.concatenate([socket_root, socket_quat]).astype(np.float64)
        mujoco.mj_forward(self._model, self._data)

class SingleArmInsertionEnv(_SingleArmInsertionCore):
    """Common lifecycle for every single-arm insertion task."""

    TASK_ID = "abstract_insert"
    TASK_VARIANT = "abstract_insert"
    _FINAL_LIFECYCLE_METHODS = frozenset(
        {
            "reset",
            "step",
            "step_imitation_action",
            "_advance_single_arm_target",
            "_compute_arm_torque",
            "_compute_critic_state",
            "_compute_observation",
            "_compute_policy_observation",
            "_compute_reward",
            "_compute_info",
            "_invalid_physics_reason",
            "_target_pose_from_action",
        }
    )

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        forbidden = sorted(cls._FINAL_LIFECYCLE_METHODS.intersection(cls.__dict__))
        if forbidden:
            names = ", ".join(forbidden)
            raise TypeError(
                f"{cls.__name__} overrides final insertion lifecycle methods: {names}"
            )

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._bind_task_model()

    def _bind_task_model(self) -> None:
        """Resolve task-owned MuJoCo IDs after the common model is loaded."""

    def compute_task_metrics(self) -> InsertionMetrics:
        """Compute the typed metrics shared by reward and diagnostics."""
        root_xy, root_z = self._root_to_socket_metrics()
        tip_xy, tip_z = self._tip_to_socket_metrics()
        return InsertionMetrics(
            root_xy=root_xy,
            root_z=root_z,
            tip_xy=tip_xy,
            tip_z=tip_z,
            keypoint_distance=float(self._keypoint_distance()),
            signed_yaw_error_rad=float(
                self._symmetry_aware_signed_yaw_error_rad()
            ),
            peg_tilt_deg=float(self._peg_tilt_deg()),
        )


class StandardInsertionEnv(SingleArmInsertionEnv):
    """Shared peg/socket geometry used by Regular and Connector tasks."""


__all__ = ["SingleArmInsertionEnv", "StandardInsertionEnv"]
