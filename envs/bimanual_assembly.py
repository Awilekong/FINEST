import random
import time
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
from .tasks.insertion.contract import INSERTION_CONTRACT_V1


_HERE = Path(__file__).parent
_BIMANUAL_XML_PATH = insert_assets.BIMANUAL_XML_PATH
_SINGLE_XML_PATH = insert_assets.SINGLE_XML_PATH
_PANDA_HOME = np.asarray(INSERTION_CONTRACT_V1.panda_home, dtype=np.float64)
_GRIPPER_HOME_WIDTH = INSERTION_CONTRACT_V1.gripper_home_width
_GRIPPER_CTRL_MAX = INSERTION_CONTRACT_V1.gripper_ctrl_max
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
        include_grasp_fixture: bool = False,
    ):
        self.bimanual = bimanual
        self.asset_id = asset_id
        self._asset = insert_assets.load_insert_asset(asset_id) if asset_id else None
        self._asset_metadata = self._asset.metadata if self._asset else None
        self._asset_names = self._asset.names if self._asset else {}
        self._grasp_fixture = (
            self._asset.grasp_fixture
            if self._asset is not None and include_grasp_fixture
            else None
        )
        self._grasp_fixture_metadata = (
            self._grasp_fixture.metadata if self._grasp_fixture else None
        )
        self.hz = hz
        self._action_scale = action_scale
        self.randomize = randomize
        self._randomize_dynamics = randomize_dynamics

        super().__init__(
            xml_path=(
                insert_assets.build_insert_arena_xml(
                    self._asset,
                    bimanual=bimanual,
                    include_grasp_fixture=include_grasp_fixture,
                )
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
                    int(
                        self._model.jnt_dofadr[
                            self._model.joint(f"joint{i}{suffix}").id
                        ]
                    )
                    for i in range(1, 8)
                ],
                dtype=int,
            )
            self._panda_qpos_ids[arm] = np.asarray(
                [
                    int(
                        self._model.jnt_qposadr[
                            self._model.joint(f"joint{i}{suffix}").id
                        ]
                    )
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
            self._gripper_ctrl_ids[arm] = self._model.actuator(
                f"gripper_actuator{suffix}"
            ).id
            self._finger_qpos_ids[arm] = (
                int(
                    self._model.jnt_qposadr[
                        self._model.joint(f"finger_joint1{suffix}").id
                    ]
                ),
                int(
                    self._model.jnt_qposadr[
                        self._model.joint(f"finger_joint2{suffix}").id
                    ]
                ),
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
            wall_ids = [
                self._model.geom(name).id for name in self._asset.socket_wall_geoms
            ]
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
            tuple(
                self._model.geom(name).id for name in self._asset.socket_profile_geoms
            )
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
            gid: float(self._model.geom_size[gid, 1])
            for gid in self._table_leg_geom_ids
        }

        self._front_camera_id = self._get_cam_id_by_name(
            "back" if self.bimanual else "front"
        )
        if self.bimanual:
            self._wrist_left_camera_id = self._get_cam_id_by_name("handcam_rgb_left")
            self._wrist_right_camera_id = self._get_cam_id_by_name("handcam_rgb_right")
        else:
            self._wrist_camera_id = self._get_cam_id_by_name("handcam_rgb")

        camera_name_by_key = (
            _BIMANUAL_CAMERA_NAMES if self.bimanual else _SINGLE_CAMERA_NAMES
        )
        default_camera_keys = (
            _BIMANUAL_DEFAULT_CAMERA_KEYS
            if self.bimanual
            else _SINGLE_DEFAULT_CAMERA_KEYS
        )
        self.camera_keys = self._resolve_camera_keys(
            camera_keys or default_camera_keys, camera_name_by_key
        )
        self._camera_key_to_id = {
            key: self._get_cam_id_by_name(camera_name_by_key[key])
            for key in self.camera_keys
        }
        self.camera_id = tuple(self._camera_key_to_id[key] for key in self.camera_keys)

        self._camera_params = np.load(
            ASSETS_PATH / "calibration" / "replay_cameras_2.npy"
        )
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
                "gripper_pose": spaces.Box(
                    0.0, _GRIPPER_HOME_WIDTH, shape=(arm_count,)
                ),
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
                (self.bimanual and key == "ego")
                or (not self.bimanual and key == "front")
            ):
                resolved_key = "random_camera"
            if resolved_key not in camera_name_by_key:
                valid = ", ".join(sorted(camera_name_by_key))
                raise ValueError(
                    f"Unknown camera key '{key}'. Valid camera keys: {valid}."
                )
            if resolved_key in resolved:
                raise ValueError(
                    f"Duplicate camera key after randomization: '{resolved_key}'."
                )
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
        self._data.qpos[qpos_adr + 3 : qpos_adr + 7] = np.asarray(
            quat, dtype=np.float64
        )
        self._data.qvel[qvel_adr : qvel_adr + 6] = 0.0

    def _set_body_mass_and_inertia(
        self, body_id: int, mass: float, inertia: np.ndarray
    ) -> None:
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
        self._set_body_mass_and_inertia(
            body_id, float(base_mass) * scale, np.asarray(base_inertia) * scale
        )

    def _set_socket_pose(self, pos: np.ndarray, quat: np.ndarray) -> None:
        if self._socket_free:
            self._set_free_joint_pose(
                self._socket_qpos_adr, self._socket_qvel_adr, pos, quat
            )
        else:
            self._model.body_pos[self._socket_body_id] = np.asarray(
                pos, dtype=np.float64
            )
            self._model.body_quat[self._socket_body_id] = np.asarray(
                quat, dtype=np.float64
            )

    def _set_gripper_width(self, arm: str, width: float) -> None:
        width = float(np.clip(width, 0.0, _GRIPPER_HOME_WIDTH))
        ctrl = width * 0.5
        self._data.ctrl[self._gripper_ctrl_ids[arm]] = np.clip(
            ctrl, 0.0, _GRIPPER_CTRL_MAX
        )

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
        self._model.vis.headlight.ambient[:] = [
            random.uniform(0.3, 0.7) for _ in range(3)
        ]
        self._model.vis.headlight.diffuse[:] = [
            random.uniform(0.2, 0.6) for _ in range(3)
        ]

    def randomize_desktop_texture(self):
        mat_id = self._model.material(random.choice(self._texture_names)).id
        self._model.geom_matid[self._table_geom_id] = mat_id

    def randomize_camera(self):
        self._apply_random_camera_to_front(
            random.randint(0, self._num_preset_cameras - 1)
        )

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

    def reset(
        self, seed=None, **kwargs
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        mujoco.mj_resetData(self._model, self._data)

        self.delta_h = np.float64(np.random.uniform(0.0, 0.05))
        self._model.body_pos[self._table_body_id, 2] = self._table_z + self.delta_h
        for gid in self._table_leg_geom_ids:
            self._model.geom_size[gid, 1] = (
                self._table_leg_half_len0[gid] + self.delta_h
            )

        peg_xy = np.random.uniform(_PEG_SAMPLING_BOUNDS[0], _PEG_SAMPLING_BOUNDS[1])
        peg_yaw = np.deg2rad(np.random.uniform(*_PEG_YAW_BOUNDS_DEG))
        peg_yaw_quat = np.array(
            [np.cos(peg_yaw / 2.0), 0.0, 0.0, np.sin(peg_yaw / 2.0)]
        )
        peg_quat = self._quat_mul(peg_yaw_quat, self._peg_init_quat)
        peg_pos = np.array([peg_xy[0], peg_xy[1], self._peg_body_z0 + self.delta_h])
        self._set_free_joint_pose(
            self._peg_qpos_adr, self._peg_qvel_adr, peg_pos, peg_quat
        )

        socket_xy = np.random.uniform(
            _SOCKET_SAMPLING_BOUNDS[0], _SOCKET_SAMPLING_BOUNDS[1]
        )
        socket_yaw = np.deg2rad(np.random.uniform(*_SOCKET_YAW_BOUNDS_DEG))
        socket_yaw_quat = np.array(
            [np.cos(socket_yaw / 2.0), 0.0, 0.0, np.sin(socket_yaw / 2.0)]
        )
        socket_quat = self._quat_mul(socket_yaw_quat, self._socket_init_quat)
        socket_pos = np.array(
            [socket_xy[0], socket_xy[1], self._socket_body_z0 + self.delta_h]
        )
        self._set_socket_pose(socket_pos, socket_quat)

        self._peg_ori_pose = np.concatenate([peg_pos, peg_quat]).astype(np.float64)
        self._socket_ori_pose = np.concatenate([socket_pos, socket_quat]).astype(
            np.float64
        )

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
            self._apply_body_dynamics_scale(
                self._peg_body_id, self._peg_mass0, self._peg_inertia0, mass
            )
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
                raise ValueError(
                    f"Expected bimanual action shape (16,), got {action.shape}."
                )
            return {"right": action[:8], "left": action[8:16]}

        action = np.asarray(action, dtype=np.float64)
        if action.shape != (8,):
            raise ValueError(
                f"Expected single-arm action shape (8,), got {action.shape}."
            )
        return {"single": action}

    def _apply_arm_target(self, arm: str, arm_action: np.ndarray) -> None:
        pos = np.asarray(arm_action[:3], dtype=np.float64)
        quat = np.asarray(arm_action[3:7], dtype=np.float64)
        if not np.allclose(pos, 0.0) and np.linalg.norm(quat) > 1e-8:
            self._data.mocap_pos[self._mocap_ids[arm]] = pos
            self._data.mocap_quat[self._mocap_ids[arm]] = quat / np.linalg.norm(quat)
        self._set_gripper_width(arm, float(arm_action[7]))

    def step(
        self, action
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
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
                raise ValueError(
                    f"Expected bimanual imitation action shape (16,), got {value.shape}."
                )
            action = {
                "right": np.concatenate((value[0:7], value[14:15])),
                "left": np.concatenate((value[7:14], value[15:16])),
            }
        elif value.shape != (8,):
            raise ValueError(
                f"Expected single-arm imitation action shape (8,), got {value.shape}."
            )
        else:
            action = value
        return self.step(action)

    def _compute_success_metrics(self) -> bool:
        contact_count = 0
        for i in range(int(self._data.ncon)):
            c = self._data.contact[i]
            g1 = int(c.geom1)
            g2 = int(c.geom2)
            if (g1 in self._peg_geom_ids and g2 == self._socket_bottom_geom_id) or (
                g2 in self._peg_geom_ids and g1 == self._socket_bottom_geom_id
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
        gripper_pose = np.asarray(
            [self._arm_gripper_width(arm) for arm in self._arms], dtype=np.float64
        )
        wrist_force = np.concatenate(
            [self._arm_wrist_wrench(arm) for arm in self._arms]
        )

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
            obs["images"] = {key: frame for key, frame in zip(self.camera_keys, frames)}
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
