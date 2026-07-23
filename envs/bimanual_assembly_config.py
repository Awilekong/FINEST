from typing import Literal

from .bimanual_assembly import (
    PandaBimanualAssemblyGymEnv,
    PandaSingleAssemblyRLEnv,
)
from .assets import load_insert_asset
from .config import TaskConfigBase
from .utils.observations import InsertJocoObsAdapter
from .utils.policy_wrappers import DualArmPolicyWrapper


class TaskConfig(TaskConfigBase):
    camera_keys = ("ego", "wrist_left", "wrist_right")
    proprio_keys = [
        "tcp_pose",
        "gripper_pose",
        "wrist_force",
        "socket_ori_pose",
        "peg_ori_pose",
        "table_delta_height",
    ]

    def get_environment(
        self,
        policy_mode=False,
        render_mode: Literal["rgb_array", "human"] = "human",
        randomize=False,
        **kwargs,
    ):
        camera_keys = kwargs.pop("camera_keys", self.camera_keys)
        env = PandaBimanualAssemblyGymEnv(
            render_mode=render_mode,
            randomize=randomize,
            hz=30,
            camera_keys=camera_keys,
            **kwargs,
        )
        env = DualArmPolicyWrapper(env)
        return InsertJocoObsAdapter(env, proprio_keys=self.proprio_keys)

    def process_demos(self, demo):
        return demo


class SingleArmTaskConfig(TaskConfigBase):
    camera_keys = ()
    proprio_keys = None

    def get_environment(
        self,
        policy_mode=False,
        render_mode: Literal["rgb_array", "human"] = "human",
        randomize=False,
        **kwargs,
    ):
        asset_id = kwargs.get("asset_id")
        if asset_id:
            asset = load_insert_asset(str(asset_id))
            if asset.required_task_id:
                raise ValueError(
                    f"asset_id={asset.asset_id!r} requires explicit "
                    f"task_id={asset.required_task_id!r}"
                )
        camera_keys = kwargs.pop("camera_keys", None)
        if camera_keys is None:
            camera_keys = self.camera_keys or ("front",)
        return PandaSingleAssemblyRLEnv(
            render_mode=render_mode,
            randomize=randomize,
            hz=30,
            camera_keys=camera_keys,
            **kwargs,
        )

    def process_demos(self, demo):
        return demo
