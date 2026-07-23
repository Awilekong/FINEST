import random
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Sequence, Tuple

import mujoco
import numpy as np
from gymnasium import spaces
from scipy.spatial.transform import Rotation as R

from . import assets as insert_assets
from .controllers import opspace
from ._base_env import GymRenderingSpec, MujocoGymEnv
from .utils.rendering import MujocoRenderer
from ._GLOBAL_CONFIGS import ASSETS_PATH


_HERE = Path(__file__).parent
_BIMANUAL_XML_PATH = insert_assets.BIMANUAL_XML_PATH
_SINGLE_XML_PATH = insert_assets.SINGLE_XML_PATH
_PANDA_HOME = insert_assets.PANDA_HOME
_GRIPPER_HOME_WIDTH = 0.08
_GRIPPER_CTRL_MAX = 0.04
_DEFAULT_PEG_BODY = insert_assets.DEFAULT_PEG_BODY
_DEFAULT_SOCKET_BODY = insert_assets.DEFAULT_SOCKET_BODY
_DEFAULT_PEG_JOINT = insert_assets.DEFAULT_PEG_JOINT
_DEFAULT_SOCKET_JOINT = insert_assets.DEFAULT_SOCKET_JOINT
_DEFAULT_PEG_GEOM = insert_assets.DEFAULT_PEG_GEOM
_DEFAULT_SOCKET_BOTTOM_GEOM = insert_assets.DEFAULT_SOCKET_BOTTOM_GEOM
_DEFAULT_PEG_GRASP_SITE = insert_assets.DEFAULT_PEG_GRASP_SITE
_DEFAULT_PEG_TIP_SITE = insert_assets.DEFAULT_PEG_TIP_SITE
_DEFAULT_SOCKET_SITE = insert_assets.DEFAULT_SOCKET_SITE
_GENERATED_PEG_INIT_POS = insert_assets.GENERATED_PEG_INIT_POS
_GENERATED_PEG_INIT_QUAT = insert_assets.GENERATED_PEG_INIT_QUAT
_GENERATED_SOCKET_INIT_POS = insert_assets.GENERATED_SOCKET_INIT_POS
_GENERATED_SOCKET_INIT_QUAT = insert_assets.GENERATED_SOCKET_INIT_QUAT

_PEG_SAMPLING_BOUNDS = np.asarray([[-0.30, -0.25], [-0.25, -0.20]], dtype=np.float64)
_SOCKET_SAMPLING_BOUNDS = np.asarray([[-0.30, 0.15], [-0.20, 0.25]], dtype=np.float64)
_PEG_YAW_BOUNDS_DEG = np.asarray([-10.0, 10.0], dtype=np.float64)
_SOCKET_YAW_BOUNDS_DEG = np.asarray([-20.0, 20.0], dtype=np.float64)
_BIMANUAL_DEFAULT_CAMERA_KEYS = ("ego", "wrist_left", "wrist_right")
_SINGLE_DEFAULT_CAMERA_KEYS = ("front", "left", "right", "top", "wrist")
_BIMANUAL_CAMERA_NAMES = {
    "ego": "back",
    "random_camera": "back",
    "wrist_left": "handcam_rgb_left",
    "wrist_right": "handcam_rgb_right",
}
_SINGLE_CAMERA_NAMES = {
    "front": "front",
    "random_camera": "front",
    "left": "left",
    "right": "right",
    "top": "top0",
    "top0": "top0",
    "back": "back",
    "ego": "front",
    "wrist": "handcam_rgb",
}

_RL_ACTION_DIM = 6
_RL_EFFECTIVE_ACTION_INDICES = (0, 1, 2, 5)
_RL_OBS_DIM = 19
_RL_WRIST_WRENCH_DIM = 6
_RL_SOCKET_POS_NOISE = np.asarray([0.05, 0.05, 0.0], dtype=np.float64)
_RL_FIXED_POS_OBS_NOISE = np.asarray([0.001, 0.001, 0.001], dtype=np.float64)
_RL_HAND_INIT_POS = np.asarray([0.0, 0.0, 0.081], dtype=np.float64)
_RL_HAND_INIT_POS_NOISE = np.asarray([0.02, 0.02, 0.01], dtype=np.float64)
_RL_HAND_YAW_NOISE = 0.785
_RL_HELD_POS_NOISE = np.asarray([0.003, 0.0, 0.003], dtype=np.float64)
_RL_POS_ACTION_THRESHOLD = np.asarray([0.02, 0.02, 0.02], dtype=np.float64)
_RL_ROT_ACTION_THRESHOLD = np.asarray([0.097, 0.097, 0.097], dtype=np.float64)
_RL_POS_ACTION_BOUNDS = np.asarray([0.05, 0.05, 0.12], dtype=np.float64)
_RL_EMA_FACTOR = 0.2
_RL_GRIPPER_CLOSED_WIDTH = 0.0
_RL_PEG_DIAMETER = 0.0119
_RL_GRIPPER_PREGRASP_WIDTH = _RL_PEG_DIAMETER * 1.25
_RL_GRIPPER_STIFFNESS = 7500.0
_RL_GRIPPER_DAMPING = 173.0
_RL_GRIPPER_FORCE_LIMIT = 40.0
_RL_ISAACLAB_HELD_PEG_MASS = 0.019
_RL_SCALE_1P5_HELD_PEG_MASS = _RL_ISAACLAB_HELD_PEG_MASS * 1.5**3
_RL_PHYSICS_PROFILES = ("current", "noslip10", "soft_contact")
_RL_SOFT_CONTACT_SOLREF = np.asarray([0.003, 1.0], dtype=np.float64)
_RL_SOFT_CONTACT_SOLIMP = np.asarray([0.95, 0.99, 0.001, 0.5, 2.0], dtype=np.float64)
_RL_SAFETY_PROFILES = ("current", "tail_safe")
_RL_TAIL_SAFE_POS_ACTION_THRESHOLD = np.asarray([0.010, 0.010, 0.007], dtype=np.float64)
_RL_TAIL_SAFE_ROT_ACTION_THRESHOLD = np.asarray([0.097, 0.097, 0.035], dtype=np.float64)
_RL_TAIL_SAFE_POS_ACTION_BOUNDS = np.asarray([0.045, 0.045, 0.095], dtype=np.float64)
_RL_TAIL_SAFE_EMA_FACTOR = 0.07
_RL_TAIL_SAFE_INVALID_QACC_THRESHOLD = 5000.0
_RL_TAIL_SAFE_INVALID_FINGER_PEG_PENETRATION = 0.018
_RL_TAIL_SAFE_INVALID_PEG_SOCKET_PENETRATION = 0.006
_RL_TAIL_SAFE_INVALID_PEG_TILT_DEG = 120.0
_RL_TAIL_SAFE_INVALID_PINCH_TO_GRASP = 0.08
_RL_RESET_POS_GAINS = (300.0, 300.0, 300.0)
_RL_RESET_ORI_GAINS = (20.0, 20.0, 20.0)
_RL_ROLLOUT_POS_GAINS = (200.0, 200.0, 200.0)
_RL_ROLLOUT_ORI_GAINS = (60.0, 60.0, 60.0)
_RL_OPSPACE_DAMPING_RATIO = 1.0
_RL_CONTROLLER_MODES = ("mujoco_opspace", "isaaclab_jt")
_RL_CONTROLLER_PRESETS = {
    "current": (_RL_ROLLOUT_POS_GAINS, _RL_ROLLOUT_ORI_GAINS),
    "isaaclab_default": ((100.0, 100.0, 100.0), (30.0, 30.0, 30.0)),
    "soft": ((75.0, 75.0, 75.0), (20.0, 20.0, 20.0)),
}
_RL_ISAACLAB_RESET_PROP_GAINS = np.asarray(
    [300.0, 300.0, 300.0, 20.0, 20.0, 20.0],
    dtype=np.float64,
)
_RL_ISAACLAB_DEFAULT_DOF_POS = np.asarray(
    [-1.3003, -0.4015, 1.1791, -2.1493, 0.4001, 1.9425, 0.4754],
    dtype=np.float64,
)
_RL_ISAACLAB_NULLSPACE_STIFFNESS = 10.0
_RL_ISAACLAB_NULLSPACE_DAMPING = 6.3246
_RL_ISAACLAB_TORQUE_LIMIT = 100.0
_RL_PEG_GRASP_LOCAL = np.asarray([0.0, 0.0, 0.0645], dtype=np.float64)
_RL_PEG_TIP_LOCAL = np.asarray([0.0, 0.0, 0.0045], dtype=np.float64)
_RL_PEG_GRASP_TO_TIP = float(np.linalg.norm(_RL_PEG_TIP_LOCAL - _RL_PEG_GRASP_LOCAL))


@dataclass(frozen=True)
class SingleArmInsertRolloutSnapshot:
    """Stable, copied state exposed to data collection and policy adapters."""

    task_id: str
    task_variant: str
    asset_id: str | None
    control_dt: float
    render_fps: int
    policy_observation_slices: dict[str, tuple[int, int]]
    effective_action_indices: tuple[int, ...]
    action_ema_factor: float
    action_ema_enabled: bool
    applied_action: np.ndarray
    previous_applied_action: np.ndarray
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    eef_pos: np.ndarray
    eef_quat_wxyz: np.ndarray
    eef_linvel: np.ndarray
    eef_angvel: np.ndarray
    wrist_wrench_raw: np.ndarray
    wrist_wrench_processed: np.ndarray
    wrist_wrench_tare: np.ndarray
    gripper_width: np.ndarray
    held_pose_wxyz: np.ndarray
    fixed_pose_wxyz: np.ndarray
    fixed_position_true: np.ndarray
    fixed_position_observed: np.ndarray
    table_delta_height: np.ndarray
    camera_positions: dict[str, np.ndarray]
    camera_rotmats: dict[str, np.ndarray]
    camera_fovy_degrees: dict[str, float]
_RL_SOCKET_HEIGHT = 0.0375
_RL_SUCCESS_XY_THRESHOLD = 0.0025
_RL_SUCCESS_HEIGHT_FRACTION = 0.04
_RL_ENGAGE_HEIGHT_FRACTION = 0.9
_RL_NUM_KEYPOINTS = 4
_RL_KEYPOINT_SCALE = 0.15
_RL_KEYPOINT_COEF_BASELINE = (5.0, 4.0)
_RL_KEYPOINT_COEF_COARSE = (50.0, 2.0)
_RL_KEYPOINT_COEF_FINE = (100.0, 0.0)


_RL_OBSERVATION_NOISE_DIMS = {
    "socket_position": 3,
    "fingertip_position": 3,
    "fingertip_orientation": 3,
    "linear_velocity": 3,
    "angular_velocity": 3,
    "previous_action": 6,
    "wrist_wrench": 6,
}
_RL_DEFAULT_RESET_RANDOMIZATION = {
    "table_height": {"enabled": True, "low": 0.0, "high": 0.05},
    "socket_position": {
        "enabled": True,
        "low": (-_RL_SOCKET_POS_NOISE).tolist(),
        "high": _RL_SOCKET_POS_NOISE.tolist(),
    },
    "socket_yaw": {"enabled": True, "low": 0.0, "high": 2.0 * np.pi},
    "hand_position": {
        "enabled": True,
        "low": (-_RL_HAND_INIT_POS_NOISE).tolist(),
        "high": _RL_HAND_INIT_POS_NOISE.tolist(),
    },
    "hand_yaw": {"enabled": True, "low": -_RL_HAND_YAW_NOISE, "high": _RL_HAND_YAW_NOISE},
    "held_peg_position": {
        "enabled": True,
        "low": (-_RL_HELD_POS_NOISE).tolist(),
        "high": _RL_HELD_POS_NOISE.tolist(),
    },
}
_RL_DEFAULT_OBSERVATION_NOISE = {
    "enabled": True,
    **{
        name: {
            "enabled": name == "socket_position",
            "episode_bias_std": (_RL_FIXED_POS_OBS_NOISE.tolist() if name == "socket_position" else [0.0] * size),
            "step_noise_std": [0.0] * size,
        }
        for name, size in _RL_OBSERVATION_NOISE_DIMS.items()
    },
}
_RL_DEFAULT_WRIST_WRENCH = {
    "actor_observation_enabled": False,
    "critic_state_enabled": False,
    "tare_enabled": True,
    "ema_alpha": 0.25,
}
_RL_DEFAULT_TACINSERT_OBSERVATION = {
    "relative_quaternion_enabled": False,
}
_RL_DEFAULT_TACINSERT_REWARD = {
    "enabled": False,
    "xy_dist_coef": [50.0, 2.0],
    "xy_dist_scale": 2.0,
    "z_dist_coef": [20.0, 4.0],
    "z_dist_scale": 2.5,
    "z_gate_sharpness": 100.0,
    "action_penalty_scale": 0.3,
    "action_gradient_penalty_scale": 0.6,
    "engage_half_fraction": 0.55,
    "engage_fraction": 0.90,
    "success_fraction": 0.04,
    "milestone_xy_threshold_m": 0.0025,
    "engage_half_scale": 1.0,
    "engage_scale": 1.0,
    "success_scale": 1.0,
    "force_limit": {
        "enabled": True,
        "threshold_n": 30.0,
        "excess_squared_scale": 0.01,
    },
    "yaw_alignment": {
        "enabled": False,
        "mode": "gaussian_local",
        "scale": 0.5,
        "sigma_deg": 10.0,
        "xy_gate_sigma_m": 0.005,
        "coef": [50.0, 2.0],
        "z_gate_enabled": False,
        "z_gate_threshold_deg": 5.0,
        "milestone_gate_enabled": False,
        "milestone_threshold_deg": 3.0,
    },
}
_RL_CRITIC_STATE_DIMS = {
    "fingertip_pos": 3,
    "fingertip_pos_rel_fixed": 3,
    "fingertip_quat": 4,
    "fingertip_quat_rel_fixed": 4,
    "ee_linvel": 3,
    "ee_angvel": 3,
    "wrist_wrench": 6,
    "joint_pos": 7,
    "held_pos": 3,
    "held_pos_rel_fixed": 3,
    "held_quat": 4,
    "fixed_pos": 3,
    "fixed_quat": 4,
    "task_prop_gains": 6,
    "ema_factor": 1,
    "pos_threshold": 3,
    "rot_threshold": 3,
    "held_peg_mass": 1,
    "socket_mass": 1,
    "previous_action": 6,
}


class _PandaAssemblyBase(MujocoGymEnv):
    metadata = {"render_modes": ["rgb_array", "human"]}

    def __init__(
        self,
        *,
        bimanual: bool,
        action_scale: np.ndarray = np.asarray([0.1, 1]),
        seed: int = 0,
        control_dt: float = 0.02,
        physics_dt: float = 0.002,
        time_limit: float = 10.0,
        render_spec: GymRenderingSpec = GymRenderingSpec(),
        render_mode: Literal["rgb_array", "human"] | None = "rgb_array",
        image_obs: bool = True,
        randomize: bool = False,
        randomize_dynamics: bool = False,
        config=None,
        hz=30,
        camera_keys: Tuple[str, ...] | None = None,
        asset_id: str | None = None,
    ):
        self.bimanual = bimanual
        self.asset_id = asset_id
        self._asset = insert_assets.load_insert_asset(asset_id) if asset_id else None
        self._asset_metadata = self._asset.metadata if self._asset else None
        self._asset_names = self._asset.names if self._asset else {}
        self.hz = hz
        self._action_scale = action_scale
        self.randomize = randomize
        self._randomize_dynamics = randomize_dynamics

        super().__init__(
            xml_path=(
                insert_assets.build_insert_arena_xml(self._asset, bimanual=bimanual)
                if self._asset
                else (_BIMANUAL_XML_PATH if bimanual else _SINGLE_XML_PATH)
            ),
            seed=seed,
            control_dt=control_dt,
            physics_dt=physics_dt,
            time_limit=time_limit,
            render_spec=render_spec,
        )

        random.seed(seed)
        np.random.seed(seed)

        self.metadata = {
            "render_modes": ["human", "rgb_array"],
            "render_fps": int(np.round(1.0 / self.control_dt)),
        }
        self.render_mode = render_mode
        self.image_obs = image_obs
        self.env_step = 0
        self.intervened = False

        self._arms = ("right", "left") if self.bimanual else ("single",)
        self._suffix = {"single": "", "right": "_right", "left": "_left"}
        self._mocap_body = {
            "single": "target",
            "right": "target_right",
            "left": "target_left",
        }

        self._panda_dof_ids = {}
        self._panda_qpos_ids = {}
        self._panda_ctrl_ids = {}
        self._site_ids = {}
        self._mocap_ids = {}
        self._gripper_ctrl_ids = {}
        self._finger_qpos_ids = {}
        for arm in self._arms:
            suffix = self._suffix[arm]
            self._panda_dof_ids[arm] = np.asarray(
                [
                    int(self._model.jnt_dofadr[self._model.joint(f"joint{i}{suffix}").id])
                    for i in range(1, 8)
                ],
                dtype=int,
            )
            self._panda_qpos_ids[arm] = np.asarray(
                [
                    int(self._model.jnt_qposadr[self._model.joint(f"joint{i}{suffix}").id])
                    for i in range(1, 8)
                ],
                dtype=int,
            )
            self._panda_ctrl_ids[arm] = np.asarray(
                [self._model.actuator(f"actuator{i}{suffix}").id for i in range(1, 8)],
                dtype=int,
            )
            self._site_ids[arm] = self._model.site(f"pinch{suffix}").id
            mocap_body_id = self._model.body(self._mocap_body[arm]).id
            self._mocap_ids[arm] = int(self._model.body_mocapid[mocap_body_id])
            self._gripper_ctrl_ids[arm] = self._model.actuator(f"gripper_actuator{suffix}").id
            self._finger_qpos_ids[arm] = (
                int(self._model.jnt_qposadr[self._model.joint(f"finger_joint1{suffix}").id]),
                int(self._model.jnt_qposadr[self._model.joint(f"finger_joint2{suffix}").id]),
            )

        peg_joint_name = self._asset.peg_joint if self._asset else _DEFAULT_PEG_JOINT
        socket_joint_name = (
            self._asset.socket_joint if self._asset else _DEFAULT_SOCKET_JOINT
        )
        peg_body_name = self._asset_names.get("peg_body", _DEFAULT_PEG_BODY)
        socket_body_name = self._asset_names.get("socket_body", _DEFAULT_SOCKET_BODY)
        peg_geom_name = self._asset_names.get("peg_collision_geom", _DEFAULT_PEG_GEOM)
        socket_bottom_geom_name = self._asset_names.get(
            "socket_bottom_contact_geom", _DEFAULT_SOCKET_BOTTOM_GEOM
        )

        self._peg_joint_id = self._model.joint(peg_joint_name).id
        self._peg_qpos_adr = int(self._model.jnt_qposadr[self._peg_joint_id])
        self._peg_qvel_adr = int(self._model.jnt_dofadr[self._peg_joint_id])

        try:
            if socket_joint_name is None:
                raise KeyError("fixed socket")
            self._socket_joint_id = self._model.joint(socket_joint_name).id
            self._socket_qpos_adr = int(self._model.jnt_qposadr[self._socket_joint_id])
            self._socket_qvel_adr = int(self._model.jnt_dofadr[self._socket_joint_id])
            self._socket_free = True
        except KeyError:
            self._socket_joint_id = None
            self._socket_qpos_adr = None
            self._socket_qvel_adr = None
            self._socket_free = False

        self._peg_body_id = self._model.body(peg_body_name).id
        self._socket_body_id = self._model.body(socket_body_name).id
        if self._asset:
            peg_initial_pose = self._asset.initial_pose("peg")
            socket_initial_pose = self._asset.initial_pose("socket")
            if peg_initial_pose is None:
                self._peg_init_pos = _GENERATED_PEG_INIT_POS.copy()
                self._peg_init_quat = _GENERATED_PEG_INIT_QUAT.copy()
            else:
                self._peg_init_pos = peg_initial_pose[0].copy()
                self._peg_init_quat = peg_initial_pose[1].copy()
            if socket_initial_pose is None:
                self._socket_init_pos = _GENERATED_SOCKET_INIT_POS.copy()
                self._socket_init_quat = _GENERATED_SOCKET_INIT_QUAT.copy()
            else:
                self._socket_init_pos = socket_initial_pose[0].copy()
                self._socket_init_quat = socket_initial_pose[1].copy()
        else:
            self._peg_init_pos = self._model.body_pos[self._peg_body_id].copy()
            self._peg_init_quat = self._model.body_quat[self._peg_body_id].copy()
            self._socket_init_pos = self._model.body_pos[self._socket_body_id].copy()
            self._socket_init_quat = self._model.body_quat[self._socket_body_id].copy()
        self._peg_body_z0 = float(self._peg_init_pos[2])
        self._socket_body_z0 = float(self._socket_init_pos[2])

        self._peg_geom_id = self._model.geom(peg_geom_name).id
        peg_geom_names = self._asset_names.get("peg_collision_geoms", [peg_geom_name])
        self._peg_geom_ids = tuple(self._model.geom(name).id for name in peg_geom_names)
        self._peg_profile_geom_ids = (
            tuple(self._model.geom(name).id for name in self._asset.peg_profile_geoms)
            if self._asset
            else self._peg_geom_ids
        )
        self._socket_bottom_geom_id = self._model.geom(socket_bottom_geom_name).id
        if self._asset:
            wall_ids = [self._model.geom(name).id for name in self._asset.socket_wall_geoms]
            socket_tongue_name = self._asset_names.get("socket_tongue_collision_geom")
            if socket_tongue_name:
                wall_ids.append(self._model.geom(socket_tongue_name).id)
            self._socket_wall_geom_ids = tuple(wall_ids)
        else:
            self._socket_wall_geom_ids = tuple(
                self._model.geom(name).id
                for name in (
                    "industreal_tray_insert_round_peg_8mm_wall_pos_y",
                    "industreal_tray_insert_round_peg_8mm_wall_neg_y",
                    "industreal_tray_insert_round_peg_8mm_wall_pos_x",
                    "industreal_tray_insert_round_peg_8mm_wall_neg_x",
                )
            )
        self._socket_profile_geom_ids = (
            tuple(self._model.geom(name).id for name in self._asset.socket_profile_geoms)
            if self._asset
            else self._socket_wall_geom_ids
        )
        socket_entry_site_name = self._asset_names.get("socket_entry_site")
        if socket_entry_site_name:
            self._socket_top_local_z = float(
                self._model.site_pos[self._model.site(socket_entry_site_name).id, 2]
            )
        else:
            self._socket_top_local_z = max(
                float(self._model.geom_pos[gid, 2] + self._model.geom_size[gid, 2])
                for gid in self._socket_wall_geom_ids
            )

        self._table_body_id = self._model.body("table").id
        self._table_z = float(self._model.body_pos[self._table_body_id, 2])
        self._table_leg_geom_ids = [
            gid
            for gid in range(self._model.ngeom)
            if self._model.geom_bodyid[gid] == self._table_body_id
            and self._model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_CYLINDER
        ]
        self._table_leg_half_len0 = {
            gid: float(self._model.geom_size[gid, 1]) for gid in self._table_leg_geom_ids
        }

        self._front_camera_id = self._get_cam_id_by_name("back" if self.bimanual else "front")
        if self.bimanual:
            self._wrist_left_camera_id = self._get_cam_id_by_name("handcam_rgb_left")
            self._wrist_right_camera_id = self._get_cam_id_by_name("handcam_rgb_right")
        else:
            self._wrist_camera_id = self._get_cam_id_by_name("handcam_rgb")

        camera_name_by_key = _BIMANUAL_CAMERA_NAMES if self.bimanual else _SINGLE_CAMERA_NAMES
        default_camera_keys = (
            _BIMANUAL_DEFAULT_CAMERA_KEYS if self.bimanual else _SINGLE_DEFAULT_CAMERA_KEYS
        )
        self.camera_keys = self._resolve_camera_keys(
            camera_keys or default_camera_keys, camera_name_by_key
        )
        self._camera_key_to_id = {
            key: self._get_cam_id_by_name(camera_name_by_key[key]) for key in self.camera_keys
        }
        self.camera_id = tuple(self._camera_key_to_id[key] for key in self.camera_keys)

        self._camera_params = np.load(ASSETS_PATH / "calibration" / "replay_cameras_2.npy")
        self._num_preset_cameras = int(self._camera_params.shape[0])
        self._scene_center = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self._orig_light_pos = self._model.light_pos.copy()
        self._orig_light_dir = self._model.light_dir.copy()
        self._table_geom_id = self._model.geom("table_visual").id
        self._texture_names = [
            "table_bamboo",
            "table_blue-wood",
            "table_brass-ambra",
            "table_ceramic",
            "table_cream-plaster",
            "table_dark_wood_planks_2",
            "table_dark-wood",
            "table_gray-plaster",
            "table_gray_wood_planks",
            "table_light-wood",
            "table_metal",
            "table_pink-plaster",
            "table_red-wood",
            "table_legs_metal",
            "table_steel-scratched",
            "table_walnut_wood_grain",
            "table_warm_wood_grain_2",
            "table_white-plaster",
            "table_wood_grain_1",
            "table_yellow-plaster",
        ]

        arm_count = 2 if self.bimanual else 1
        state_space = spaces.Dict(
            {
                "tcp_pose": spaces.Box(-np.inf, np.inf, shape=(7 * arm_count,)),
                "gripper_pose": spaces.Box(0.0, _GRIPPER_HOME_WIDTH, shape=(arm_count,)),
                "wrist_force": spaces.Box(-np.inf, np.inf, shape=(6 * arm_count,)),
                "socket_ori_pose": spaces.Box(-np.inf, np.inf, shape=(7,)),
                "peg_ori_pose": spaces.Box(-np.inf, np.inf, shape=(7,)),
                "table_delta_height": spaces.Box(-np.inf, np.inf, shape=(1,)),
            }
        )

        observation_space_dict = {"state": state_space}
        if self.image_obs:
            image_h = int(self._model.vis.global_.offheight)
            image_w = int(self._model.vis.global_.offwidth)
            image_space = {
                key: spaces.Box(0, 255, shape=(image_h, image_w, 3), dtype=np.uint8)
                for key in self.camera_keys
            }
            observation_space_dict["images"] = spaces.Dict(image_space)

        self.observation_space = spaces.Dict(observation_space_dict)
        if self.bimanual:
            per_arm = spaces.Box(
                low=np.asarray([-np.inf] * 7 + [0.0], dtype=np.float32),
                high=np.asarray([np.inf] * 7 + [_GRIPPER_HOME_WIDTH], dtype=np.float32),
                dtype=np.float32,
            )
            self.action_space = spaces.Dict({"right": per_arm, "left": per_arm})
        else:
            self.action_space = spaces.Box(
                low=np.asarray([-np.inf] * 7 + [0.0], dtype=np.float32),
                high=np.asarray([np.inf] * 7 + [_GRIPPER_HOME_WIDTH], dtype=np.float32),
                dtype=np.float32,
            )

        self._viewer = None
        self._peg_mass0 = float(self._model.body_mass[self._peg_body_id])
        self._peg_inertia0 = self._model.body_inertia[self._peg_body_id].copy()
        self._socket_mass0 = float(self._model.body_mass[self._socket_body_id])
        self._socket_inertia0 = self._model.body_inertia[self._socket_body_id].copy()
        self._mass_mul = (0.75, 1.25)

        if self.render_mode is not None:
            try:
                self._ensure_viewer().render(self.render_mode)
            except Exception:
                pass

    def _ensure_viewer(self) -> MujocoRenderer:
        if self._viewer is None:
            self._viewer = MujocoRenderer(self.model, self.data)
        return self._viewer

    def _get_cam_id_by_name(self, name: str) -> int:
        try:
            return int(self._model.camera(name).id)
        except Exception:
            return int(mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, name))

    def _resolve_camera_keys(
        self, camera_keys: Tuple[str, ...], camera_name_by_key: Dict[str, str]
    ) -> Tuple[str, ...]:
        resolved = []
        for key in tuple(camera_keys):
            resolved_key = key
            if self.randomize and (
                (self.bimanual and key == "ego") or (not self.bimanual and key == "front")
            ):
                resolved_key = "random_camera"
            if resolved_key not in camera_name_by_key:
                valid = ", ".join(sorted(camera_name_by_key))
                raise ValueError(f"Unknown camera key '{key}'. Valid camera keys: {valid}.")
            if resolved_key in resolved:
                raise ValueError(f"Duplicate camera key after randomization: '{resolved_key}'.")
            resolved.append(resolved_key)
        return tuple(resolved)

    @staticmethod
    def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        out = np.array(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ],
            dtype=np.float64,
        )
        out /= max(np.linalg.norm(out), 1e-8)
        return out

    def _set_free_joint_pose(
        self,
        qpos_adr: int,
        qvel_adr: int,
        pos: np.ndarray,
        quat: np.ndarray,
    ) -> None:
        self._data.qpos[qpos_adr : qpos_adr + 3] = np.asarray(pos, dtype=np.float64)
        self._data.qpos[qpos_adr + 3 : qpos_adr + 7] = np.asarray(quat, dtype=np.float64)
        self._data.qvel[qvel_adr : qvel_adr + 6] = 0.0

    def _set_body_mass_and_inertia(self, body_id: int, mass: float, inertia: np.ndarray) -> None:
        self._model.body_mass[body_id] = float(mass)
        self._model.body_inertia[body_id] = np.asarray(inertia, dtype=np.float64)

    def _apply_body_dynamics_scale(
        self,
        body_id: int,
        base_mass: float,
        base_inertia: np.ndarray,
        scale: float,
    ) -> None:
        scale = float(scale)
        self._set_body_mass_and_inertia(body_id, float(base_mass) * scale, np.asarray(base_inertia) * scale)

    def _set_socket_pose(self, pos: np.ndarray, quat: np.ndarray) -> None:
        if self._socket_free:
            self._set_free_joint_pose(self._socket_qpos_adr, self._socket_qvel_adr, pos, quat)
        else:
            self._model.body_pos[self._socket_body_id] = np.asarray(pos, dtype=np.float64)
            self._model.body_quat[self._socket_body_id] = np.asarray(quat, dtype=np.float64)

    def _set_gripper_width(self, arm: str, width: float) -> None:
        width = float(np.clip(width, 0.0, _GRIPPER_HOME_WIDTH))
        ctrl = width * 0.5
        self._data.ctrl[self._gripper_ctrl_ids[arm]] = np.clip(ctrl, 0.0, _GRIPPER_CTRL_MAX)

    def _set_gripper_qpos(self, arm: str, width: float) -> None:
        per_finger = float(np.clip(width * 0.5, 0.0, _GRIPPER_CTRL_MAX))
        q0, q1 = self._finger_qpos_ids[arm]
        self._data.qpos[q0] = per_finger
        self._data.qpos[q1] = per_finger
        self._set_gripper_width(arm, width)

    def randomize_lighting(self):
        self._model.light_pos[:] = self._orig_light_pos
        self._model.light_dir[:] = self._orig_light_dir
        for i in range(self._model.nlight):
            self._model.light_pos[i, 0] += random.uniform(-0.3, 0.3)
            self._model.light_pos[i, 1] += random.uniform(-0.3, 0.3)
            self._model.light_dir[i, 0] += random.uniform(-0.4, 0.4)
            self._model.light_dir[i, 1] += random.uniform(-0.4, 0.4)
            self._model.light_diffuse[i] = [random.uniform(0.3, 0.8) for _ in range(3)]
        self._model.vis.headlight.ambient[:] = [random.uniform(0.3, 0.7) for _ in range(3)]
        self._model.vis.headlight.diffuse[:] = [random.uniform(0.2, 0.6) for _ in range(3)]

    def randomize_desktop_texture(self):
        mat_id = self._model.material(random.choice(self._texture_names)).id
        self._model.geom_matid[self._table_geom_id] = mat_id

    def randomize_camera(self):
        self._apply_random_camera_to_front(random.randint(0, self._num_preset_cameras - 1))

    def _prime_rgb_array_renderer(self):
        if not (self.image_obs or self.render_mode == "rgb_array"):
            return
        viewer = self._ensure_viewer()
        for cam_id in self.camera_id:
            viewer.render(render_mode="rgb_array", camera_id=cam_id)

    def _apply_random_camera_to_front(self, camera_idx):
        camera = self._camera_params[camera_idx]
        azimuth = float(camera[0])
        elevation = float(-camera[1])
        distance = float(camera[2])
        azim_rad = np.deg2rad(azimuth)
        elev_rad = np.deg2rad(elevation)
        cam_offset = np.array(
            [
                -distance * np.cos(elev_rad) * np.cos(azim_rad),
                distance * np.cos(elev_rad) * np.sin(azim_rad),
                distance * np.sin(elev_rad),
            ],
            dtype=np.float64,
        )
        cam_pos = self._scene_center + cam_offset
        forward = -cam_offset
        forward /= np.linalg.norm(forward)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(forward, world_up)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        rot_matrix = np.column_stack([right, up, -forward])
        self._model.cam_pos[self._front_camera_id] = cam_pos
        self._model.cam_quat[self._front_camera_id] = R.from_matrix(rot_matrix).as_quat(
            scalar_first=True
        )

    def reset(self, seed=None, **kwargs) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        mujoco.mj_resetData(self._model, self._data)

        self.delta_h = np.float64(np.random.uniform(0.0, 0.05))
        self._model.body_pos[self._table_body_id, 2] = self._table_z + self.delta_h
        for gid in self._table_leg_geom_ids:
            self._model.geom_size[gid, 1] = self._table_leg_half_len0[gid] + self.delta_h

        peg_xy = np.random.uniform(_PEG_SAMPLING_BOUNDS[0], _PEG_SAMPLING_BOUNDS[1])
        peg_yaw = np.deg2rad(np.random.uniform(*_PEG_YAW_BOUNDS_DEG))
        peg_yaw_quat = np.array([np.cos(peg_yaw / 2.0), 0.0, 0.0, np.sin(peg_yaw / 2.0)])
        peg_quat = self._quat_mul(peg_yaw_quat, self._peg_init_quat)
        peg_pos = np.array([peg_xy[0], peg_xy[1], self._peg_body_z0 + self.delta_h])
        self._set_free_joint_pose(self._peg_qpos_adr, self._peg_qvel_adr, peg_pos, peg_quat)

        socket_xy = np.random.uniform(_SOCKET_SAMPLING_BOUNDS[0], _SOCKET_SAMPLING_BOUNDS[1])
        socket_yaw = np.deg2rad(np.random.uniform(*_SOCKET_YAW_BOUNDS_DEG))
        socket_yaw_quat = np.array([np.cos(socket_yaw / 2.0), 0.0, 0.0, np.sin(socket_yaw / 2.0)])
        socket_quat = self._quat_mul(socket_yaw_quat, self._socket_init_quat)
        socket_pos = np.array([socket_xy[0], socket_xy[1], self._socket_body_z0 + self.delta_h])
        self._set_socket_pose(socket_pos, socket_quat)

        self._peg_ori_pose = np.concatenate([peg_pos, peg_quat]).astype(np.float64)
        self._socket_ori_pose = np.concatenate([socket_pos, socket_quat]).astype(np.float64)

        for arm in self._arms:
            self._data.qpos[self._panda_qpos_ids[arm]] = _PANDA_HOME
            self._set_gripper_qpos(arm, _GRIPPER_HOME_WIDTH)
        mujoco.mj_forward(self._model, self._data)

        for arm in self._arms:
            suffix = self._suffix[arm]
            self._data.mocap_pos[self._mocap_ids[arm]] = self._data.sensor(
                f"franka/flange_pos{suffix}"
            ).data
            self._data.mocap_quat[self._mocap_ids[arm]] = self._data.sensor(
                f"franka/flange_quat{suffix}"
            ).data

        if self.randomize:
            self.randomize_lighting()
            self.randomize_camera()
            self.randomize_desktop_texture()

        if self._randomize_dynamics:
            mass = float(np.random.uniform(self._mass_mul[0], self._mass_mul[1]))
            self._apply_body_dynamics_scale(self._peg_body_id, self._peg_mass0, self._peg_inertia0, mass)
            mass = float(np.random.uniform(self._mass_mul[0], self._mass_mul[1]))
            self._apply_body_dynamics_scale(
                self._socket_body_id,
                self._socket_mass0,
                self._socket_inertia0,
                mass,
            )

        mujoco.mj_forward(self._model, self._data)
        self.env_step = 0
        self._success_started = False
        self._success_counter = 0
        self._prime_rgb_array_renderer()
        return self._compute_observation(), {
            "succeed": False,
            "bottom_contact": False,
            "contact_count": 0,
        }

    def _split_action(self, action):
        if action is None:
            return {}
        if self.bimanual:
            if isinstance(action, dict):
                return {
                    "right": np.asarray(action["right"], dtype=np.float64),
                    "left": np.asarray(action["left"], dtype=np.float64),
                }
            action = np.asarray(action, dtype=np.float64)
            if action.shape != (16,):
                raise ValueError(f"Expected bimanual action shape (16,), got {action.shape}.")
            return {"right": action[:8], "left": action[8:16]}

        action = np.asarray(action, dtype=np.float64)
        if action.shape != (8,):
            raise ValueError(f"Expected single-arm action shape (8,), got {action.shape}.")
        return {"single": action}

    def _apply_arm_target(self, arm: str, arm_action: np.ndarray) -> None:
        pos = np.asarray(arm_action[:3], dtype=np.float64)
        quat = np.asarray(arm_action[3:7], dtype=np.float64)
        if not np.allclose(pos, 0.0) and np.linalg.norm(quat) > 1e-8:
            self._data.mocap_pos[self._mocap_ids[arm]] = pos
            self._data.mocap_quat[self._mocap_ids[arm]] = quat / np.linalg.norm(quat)
        self._set_gripper_width(arm, float(arm_action[7]))

    def step(self, action) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        start_time = time.time()
        action_by_arm = self._split_action(action)
        for arm, arm_action in action_by_arm.items():
            self._apply_arm_target(arm, arm_action)

        for _ in range(self._n_substeps):
            for arm in self._arms:
                tau = opspace(
                    model=self._model,
                    data=self._data,
                    site_id=self._site_ids[arm],
                    dof_ids=self._panda_dof_ids[arm],
                    pos=self._data.mocap_pos[self._mocap_ids[arm]],
                    ori=self._data.mocap_quat[self._mocap_ids[arm]],
                    joint=_PANDA_HOME,
                    gravity_comp=True,
                    pos_gains=(400.0, 400.0, 400.0),
                    damping_ratio=4,
                )
                self._data.ctrl[self._panda_ctrl_ids[arm]] = tau
            mujoco.mj_step(self._model, self._data)

        success = self._compute_success_metrics()
        obs = self._compute_observation()
        self.env_step += 1
        terminated = self.env_step >= 1500 or success

        if self.render_mode == "human":
            try:
                self._ensure_viewer().render("human")
            except Exception:
                pass

        dt = time.time() - start_time
        time.sleep(max(0.0, (1.0 / self.hz) - dt))
        return obs, 1.0 if success else 0.0, terminated, False, {"succeed": success}

    def step_imitation_action(
        self,
        action,
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """Execute the benchmark policy layout without clipping or smoothing."""

        value = np.asarray(action, dtype=np.float64)
        if not np.isfinite(value).all():
            raise ValueError("Imitation action contains NaN or Inf")
        if self.bimanual:
            if value.shape != (16,):
                raise ValueError(f"Expected bimanual imitation action shape (16,), got {value.shape}.")
            action = {
                "right": np.concatenate((value[0:7], value[14:15])),
                "left": np.concatenate((value[7:14], value[15:16])),
            }
        elif value.shape != (8,):
            raise ValueError(f"Expected single-arm imitation action shape (8,), got {value.shape}.")
        else:
            action = value
        return self.step(action)

    def _compute_success_metrics(self) -> bool:
        contact_count = 0
        for i in range(int(self._data.ncon)):
            c = self._data.contact[i]
            g1 = int(c.geom1)
            g2 = int(c.geom2)
            if (
                (g1 in self._peg_geom_ids and g2 == self._socket_bottom_geom_id)
                or (g2 in self._peg_geom_ids and g1 == self._socket_bottom_geom_id)
            ):
                contact_count += 1

        if contact_count > 0:
            if not getattr(self, "_success_started", False):
                self._success_started = True
                self._success_counter = 1
            else:
                self._success_counter += 1
        else:
            self._success_started = False
            self._success_counter = 0
        return getattr(self, "_success_counter", 0) >= 30

    def _compute_success(self) -> bool:
        return bool(self._compute_success_metrics())

    def render(self, markers: Sequence[dict[str, Any]] | None = None):
        viewer = self._ensure_viewer()
        return [
            viewer.render(render_mode="rgb_array", camera_id=cam_id, markers=markers)
            for cam_id in self.camera_id
        ]

    def _arm_tcp_pose(self, arm: str) -> np.ndarray:
        suffix = self._suffix[arm]
        return np.concatenate(
            [
                self._data.sensor(f"franka/flange_pos{suffix}").data,
                self._data.sensor(f"franka/flange_quat{suffix}").data,
            ]
        )

    def _arm_gripper_width(self, arm: str) -> float:
        suffix = self._suffix[arm]
        f1 = float(self._data.sensor(f"panda/finger_joint1_pos{suffix}").data[0])
        f2 = float(self._data.sensor(f"panda/finger_joint2_pos{suffix}").data[0])
        return f1 + f2

    def _arm_wrist_wrench(self, arm: str) -> np.ndarray:
        suffix = self._suffix[arm]
        return np.concatenate(
            [
                self._data.sensor(f"panda/wrist_force{suffix}").data,
                self._data.sensor(f"panda/wrist_torque{suffix}").data,
            ]
        )

    def _compute_observation(self) -> dict:
        tcp_pose = np.concatenate([self._arm_tcp_pose(arm) for arm in self._arms])
        gripper_pose = np.asarray([self._arm_gripper_width(arm) for arm in self._arms], dtype=np.float64)
        wrist_force = np.concatenate([self._arm_wrist_wrench(arm) for arm in self._arms])

        obs = {
            "state": {
                "tcp_pose": tcp_pose,
                "gripper_pose": gripper_pose,
                "wrist_force": wrist_force,
                "socket_ori_pose": self._socket_ori_pose,
                "peg_ori_pose": self._peg_ori_pose,
                "table_delta_height": np.asarray([self.delta_h], dtype=np.float64),
            }
        }
        if self.image_obs:
            frames = self.render()
            obs["images"] = {
                key: frame for key, frame in zip(self.camera_keys, frames)
            }
        return obs

    def get_end_effector_pose_matrix(self):
        transforms = []
        for arm in self._arms:
            pos = self._data.mocap_pos[self._mocap_ids[arm]]
            quat = self._data.mocap_quat[self._mocap_ids[arm]]
            rot = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
            transform = np.eye(4)
            transform[:3, :3] = rot
            transform[:3, 3] = pos
            transforms.append(transform)
        return tuple(transforms) if self.bimanual else transforms[0]


class PandaBimanualAssemblyGymEnv(_PandaAssemblyBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, bimanual=True, **kwargs)


class PandaSingleAssemblyGymEnv(_PandaAssemblyBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, bimanual=False, **kwargs)


class PandaSingleAssemblyRLEnv(_PandaAssemblyBase):
    """Low-dimensional single-arm peg insertion environment for RL."""

    TASK_ID = "bimanual_assembly_single"
    TASK_VARIANT = "generic_insert"

    def __init__(self, *args, **kwargs):
        randomization_config = kwargs.pop("randomization_config", None)
        observation_noise_config = kwargs.pop("observation_noise_config", None)
        tacinsert_observation_config = kwargs.pop("tacinsert_observation_config", None)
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
        self._tacinsert_observation_config = deepcopy(
            _RL_DEFAULT_TACINSERT_OBSERVATION
            if tacinsert_observation_config is None
            else tacinsert_observation_config
        )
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
        self._rl_peg_grasp_local = self._model.site_pos[self.peg_grasp_site_id].copy()
        self._rl_peg_tip_local = self._model.site_pos[self.peg_tip_site_id].copy()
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
        self.delta_h = np.float64(
            self._random.uniform(float(config["low"]), float(config["high"])) if config["enabled"] else 0.0
        )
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
        ]
        if bool(self._tacinsert_observation_config.get("relative_quaternion_enabled", False)):
            fields.append(("relative_orientation", 4))
        fields.extend((("linear_velocity", 3), ("angular_velocity", 3)))
        if bool(self._wrist_wrench_config.get("actor_observation_enabled", False)):
            fields.append(("wrist_wrench", _RL_WRIST_WRENCH_DIM))
        extra_fields = self._policy_extra_observation_dims()
        if not self._policy_extra_observations_after_previous_action():
            fields.extend(extra_fields)
        fields.append(("previous_action", _RL_ACTION_DIM))
        if self._policy_extra_observations_after_previous_action():
            fields.extend(extra_fields)

        slices = {}
        start = 0
        for name, size in fields:
            slices[name] = slice(start, start + size)
            start += size
        return slices

    def _policy_extra_observation_dims(self) -> tuple[tuple[str, int], ...]:
        """Declare task-specific policy fields inserted before the previous action."""
        return ()

    def _policy_extra_observation_values(self) -> tuple[np.ndarray, ...]:
        """Return task-specific values in the order declared above."""
        return ()

    def _policy_extra_observations_after_previous_action(self) -> bool:
        """Keep source-task observation layouts compatible when required."""
        return False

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

    def reset(self, seed=None, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        self._set_seed(seed)
        mujoco.mj_resetData(self._model, self._data)
        self._configure_single_rl_physics()
        self._randomize_table_height()
        socket_yaw = self._randomize_socket_pose()
        self._sample_observation_noise("episode_bias_std")
        self._sample_observation_noise("step_noise_std")
        self._reset_single_robot_pregrasp()

        fixed_tip = self._fixed_pos_obs_frame.copy()
        ik_solved = False
        for ik_attempt in range(20):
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
                float(self._random.uniform(float(yaw_config["low"]), float(yaw_config["high"])))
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
            self._random.uniform(held_config["low"], held_config["high"])
            if held_config["enabled"]
            else np.zeros((3,), dtype=np.float64)
        )
        self._set_peg_pose_from_grasp(self._data.site_xpos[self.pinch_site_id], self._current_yaw, held_noise)
        self._close_gripper_and_settle()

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
        return self._compute_observation(), {"succeed": False}

    def _clean_observation(self) -> np.ndarray:
        fingertip_pos = self._data.site_xpos[self.pinch_site_id]
        fingertip_quat = self._site_quat(self.pinch_site_id)
        fields = [
            fingertip_pos - self._fixed_pos_obs_frame,
            fingertip_quat,
        ]
        if bool(self._tacinsert_observation_config.get("relative_quaternion_enabled", False)):
            fingertip_rot = self._quat_to_rot(fingertip_quat)
            fixed_rot = self._body_rot(self._socket_body_id)
            fields.append(self._rot_to_quat(fingertip_rot.inv() * fixed_rot))
        fields.extend((self._ee_linvel, self._ee_angvel))
        if bool(self._wrist_wrench_config.get("actor_observation_enabled", False)):
            fields.append(self._processed_wrist_wrench)
        extra_values = self._policy_extra_observation_values()
        if not self._policy_extra_observations_after_previous_action():
            fields.extend(extra_values)
        fields.append(self._prev_actions)
        if self._policy_extra_observations_after_previous_action():
            fields.extend(extra_values)
        obs = np.concatenate(fields, axis=0)
        return obs.astype(np.float32, copy=False)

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
        if "relative_orientation" in slices:
            noisy_fingertip_rot = self._quat_to_rot(clean[slices["fingertip_orientation"]])
            fixed_rot = self._body_rot(self._socket_body_id)
            clean[slices["relative_orientation"]] = self._rot_to_quat(
                noisy_fingertip_rot.inv() * fixed_rot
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
        fixed_pos = self._data.xpos[self._socket_body_id].copy()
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

    def _compute_critic_state(self) -> np.ndarray:
        fields = self._critic_state_fields()
        return np.concatenate([fields[name] for name in self._critic_state_order]).astype(
            np.float32, copy=False
        )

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
            position_success = self._success_mask_for_threshold(
                float(config["success_fraction"]),
                float(config["milestone_xy_threshold_m"]),
            )
            yaw_config = config.get("yaw_alignment", {})
            orientation_success = self._yaw_threshold_mask(
                threshold_deg=float(yaw_config.get("milestone_threshold_deg", 3.0)),
                enabled=bool(yaw_config.get("enabled", False))
                and bool(yaw_config.get("milestone_gate_enabled", False)),
            )
            return bool(position_success and orientation_success)
        return self._success_mask_for_threshold(_RL_SUCCESS_HEIGHT_FRACTION)

    def _invalid_physics_reason(
        self,
        obs: np.ndarray | dict[str, np.ndarray] | None = None,
        reward: float | None = None,
    ) -> str:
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

        peg_body_ids = {int(self._peg_body_id)}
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

    def _symmetry_aware_signed_yaw_error_rad(self) -> float:
        symmetry_order = self._yaw_symmetry_order()
        if symmetry_order == 0:
            return 0.0
        relative = self._body_rot(self._socket_body_id).inv() * self._body_rot(self._peg_body_id)
        matrix = relative.as_matrix()
        yaw = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
        period = 2.0 * np.pi / symmetry_order
        return float((yaw + 0.5 * period) % period - 0.5 * period)

    def _symmetry_aware_yaw_error_rad(self) -> float:
        return abs(self._symmetry_aware_signed_yaw_error_rad())

    def _symmetry_phase_features(self) -> np.ndarray:
        phase = self._yaw_symmetry_order() * self._symmetry_aware_signed_yaw_error_rad()
        return np.asarray([np.sin(phase), np.cos(phase)], dtype=np.float64)

    def _yaw_alignment_axial_error(self) -> float:
        if self.socket_entry_site_id is None:
            return self._tip_to_socket_metrics()[1]
        return float(
            self._data.site_xpos[self.peg_tip_site_id, 2]
            - self._data.site_xpos[self.socket_entry_site_id, 2]
        )

    def _yaw_alignment_reward(self, tip_xy_dist: float) -> float:
        config = self._reward_config["tacinsert"].get("yaw_alignment", {})
        if not bool(config.get("enabled", False)) or self._yaw_symmetry_order() == 0:
            return 0.0
        yaw_error = self._symmetry_aware_yaw_error_rad()
        mode = str(config.get("mode", "gaussian_local"))
        if mode == "tacinsert_squashing":
            return float(config["scale"]) * self._tacinsert_squashing_fn(
                yaw_error, *config["coef"]
            )
        if mode == "periodic_cosine_axial_gate":
            phase_alignment = 0.5 * (
                1.0
                + np.cos(
                    self._yaw_symmetry_order()
                    * self._symmetry_aware_signed_yaw_error_rad()
                )
            )
            xy_gate = np.exp(
                -float(self._reward_config["tacinsert"]["z_gate_sharpness"])
                * float(tip_xy_dist)
            )
            gate_start = float(config.get("axial_gate_start_m", 0.002))
            gate_depth = float(config.get("axial_gate_full_depth_m", 0.004))
            axial_gate = np.clip(
                (gate_start - self._yaw_alignment_axial_error())
                / max(gate_start + gate_depth, 1.0e-8),
                0.0,
                1.0,
            )
            return float(config["scale"]) * float(
                xy_gate * axial_gate * phase_alignment
            )
        yaw_sigma = np.deg2rad(float(config["sigma_deg"]))
        xy_sigma = float(config["xy_gate_sigma_m"])
        yaw_gate = np.exp(-0.5 * (yaw_error / yaw_sigma) ** 2)
        xy_gate = np.exp(-0.5 * (float(tip_xy_dist) / xy_sigma) ** 2)
        return float(config["scale"]) * float(yaw_gate * xy_gate)

    def _yaw_threshold_mask(self, *, threshold_deg: float, enabled: bool) -> bool:
        if not enabled or self._yaw_symmetry_order() == 0:
            return True
        return self._symmetry_aware_yaw_error_rad() < np.deg2rad(float(threshold_deg))

    def _compute_reward(self) -> float:
        config = self._reward_config["tacinsert"]
        if not bool(config.get("enabled", False)):
            reward = self._legacy_reward()
            self._last_reward_components = {"reward_legacy": reward}
            return reward

        xy_dist, z_disp = self._root_to_socket_metrics()
        xy_reward = float(config["xy_dist_scale"]) * self._tacinsert_squashing_fn(
            xy_dist, *config["xy_dist_coef"]
        )
        z_reward = (
            float(config["z_dist_scale"])
            * self._tacinsert_squashing_fn(abs(z_disp), *config["z_dist_coef"])
            * float(np.exp(-float(config["z_gate_sharpness"]) * xy_dist))
        )
        yaw_config = config.get("yaw_alignment", {})
        z_reward *= float(
            self._yaw_threshold_mask(
                threshold_deg=float(yaw_config.get("z_gate_threshold_deg", 5.0)),
                enabled=bool(yaw_config.get("enabled", False))
                and bool(yaw_config.get("z_gate_enabled", False)),
            )
        )
        action_reward = -float(config["action_penalty_scale"]) * float(
            np.linalg.norm(self._actions)
        )
        action_gradient_reward = -float(config["action_gradient_penalty_scale"]) * float(
            np.linalg.norm(self._actions - self._prev_actions)
        )
        xy_threshold = float(config["milestone_xy_threshold_m"])
        milestone_yaw_mask = float(
            self._yaw_threshold_mask(
                threshold_deg=float(yaw_config.get("milestone_threshold_deg", 3.0)),
                enabled=bool(yaw_config.get("enabled", False))
                and bool(yaw_config.get("milestone_gate_enabled", False)),
            )
        )
        engage_half_reward = float(config["engage_half_scale"]) * float(
            self._success_mask_for_threshold(float(config["engage_half_fraction"]), xy_threshold)
        ) * milestone_yaw_mask
        engage_reward = float(config["engage_scale"]) * float(
            self._success_mask_for_threshold(float(config["engage_fraction"]), xy_threshold)
        ) * milestone_yaw_mask
        success_reward = float(config["success_scale"]) * float(
            self._success_mask_for_threshold(float(config["success_fraction"]), xy_threshold)
        ) * milestone_yaw_mask
        force_limit_reward = self._force_limit_reward(
            float(np.linalg.norm(self._processed_wrist_wrench[:3]))
        )
        tip_xy_dist, _ = self._tip_to_socket_metrics()
        yaw_alignment_reward = self._yaw_alignment_reward(tip_xy_dist)
        self._last_reward_components = {
            "reward_xy": xy_reward,
            "reward_z": z_reward,
            "reward_action": action_reward,
            "reward_action_gradient": action_gradient_reward,
            "reward_engage_half": engage_half_reward,
            "reward_engage": engage_reward,
            "reward_success": success_reward,
            "reward_force_limit": force_limit_reward,
            "reward_yaw_alignment": yaw_alignment_reward,
        }
        return float(sum(self._last_reward_components.values()))

    def _compute_info(self, success: bool, reward: float, invalid_physics_reason: str = "") -> Dict[str, Any]:
        tip_to_socket_xy, tip_to_socket_z = self._tip_to_socket_metrics()
        root_to_socket_xy, root_to_socket_z = self._root_to_socket_metrics()
        peg_body_ids = {int(self._peg_body_id)}
        socket_body_ids = {int(self._socket_body_id)}
        signed_yaw_error_rad = self._symmetry_aware_signed_yaw_error_rad()
        peg_socket_penetration = self._max_penetration_between_bodies(
            peg_body_ids,
            socket_body_ids,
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
        strict_connector_success = bool(
            root_success
            and connector_diagnostics_applicable
            and abs(np.rad2deg(signed_yaw_error_rad))
            <= insert_assets.CONNECTOR_STRICT_YAW_TOLERANCE_DEG
            and peg_socket_penetration
            <= insert_assets.CONNECTOR_STRICT_PENETRATION_TOLERANCE_M
        )
        info = {
            "succeed": bool(success),
            "is_success": bool(success),
            "root_success": bool(root_success),
            "strict_connector_success": strict_connector_success,
            "connector_diagnostics_applicable": connector_diagnostics_applicable,
            "asset_id": self.asset_id or "",
            "task_id": self.TASK_ID,
            "task_variant": self.TASK_VARIANT,
            "reward": float(reward),
            "keypoint_dist": float(self._keypoint_distance()),
            "tip_to_socket_xy": tip_to_socket_xy,
            "tip_to_socket_z": tip_to_socket_z,
            "root_to_socket_xy": root_to_socket_xy,
            "root_to_socket_z": root_to_socket_z,
            "peg_tilt_deg": self._peg_tilt_deg(),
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
        return info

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


if __name__ == "__main__":
    env = PandaBimanualAssemblyGymEnv(render_mode="human")
    obs, info = env.reset()
    for _ in range(200):
        action = {
            "right": np.zeros(8, dtype=np.float32),
            "left": np.zeros(8, dtype=np.float32),
        }
        obs, rew, done, trunc, info = env.step(action)
        if done or trunc:
            break
    env.close()
