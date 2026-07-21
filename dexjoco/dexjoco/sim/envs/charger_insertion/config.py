"""Task-local environment factory; no global task registration required."""
from typing import Literal
from .env import PandaSingleChargerInsertionRLEnv

class ChargerInsertionTaskConfig:
    camera_keys = ()
    proprio_keys = None

    def get_environment(self, policy_mode=False, render_mode: Literal["rgb_array", "human"] | None = "human", randomize=False, **kwargs):
        camera_keys = kwargs.pop("camera_keys", None)
        if camera_keys is None:
            camera_keys = self.camera_keys or ("front",)
        return PandaSingleChargerInsertionRLEnv(
            render_mode=render_mode,
            randomize=randomize,
            hz=30,
            camera_keys=camera_keys,
            **kwargs,
        )

    def process_demos(self, demo):
        return demo
