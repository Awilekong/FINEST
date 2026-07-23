from typing import Literal, Type

from .charger_insertion import PandaSingleChargerInsertionRLEnv
from .config import TaskConfigBase
from .gear_insertion import PandaSingleGearInsertionRLEnv


class _SpecializedInsertionTaskConfig(TaskConfigBase):
    camera_keys = ()
    proprio_keys = None
    environment_class: Type

    def get_environment(
        self,
        policy_mode=False,
        render_mode: Literal["rgb_array", "human"] | None = "human",
        randomize=False,
        **kwargs,
    ):
        camera_keys = kwargs.pop("camera_keys", None)
        if camera_keys is None:
            camera_keys = self.camera_keys or ("front",)
        return self.environment_class(
            render_mode=render_mode,
            randomize=randomize,
            hz=30,
            camera_keys=camera_keys,
            **kwargs,
        )

    def process_demos(self, demo):
        return demo


class ChargerInsertionTaskConfig(_SpecializedInsertionTaskConfig):
    environment_class = PandaSingleChargerInsertionRLEnv


class GearInsertionTaskConfig(_SpecializedInsertionTaskConfig):
    environment_class = PandaSingleGearInsertionRLEnv


__all__ = ["ChargerInsertionTaskConfig", "GearInsertionTaskConfig"]
