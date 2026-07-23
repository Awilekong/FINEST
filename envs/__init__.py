"""InsertJoco simulation environments and task registry."""

from importlib import import_module
from typing import Any


_EXPORTS = {
    "CONFIG_MAPPING": ("envs.registry", "CONFIG_MAPPING"),
    "PandaBimanualAssemblyGymEnv": (
        "envs.bimanual_assembly",
        "PandaBimanualAssemblyGymEnv",
    ),
    "PandaSingleAssemblyGymEnv": (
        "envs.bimanual_assembly",
        "PandaSingleAssemblyGymEnv",
    ),
    "PandaSingleAssemblyRLEnv": (
        "envs.bimanual_assembly",
        "PandaSingleAssemblyRLEnv",
    ),
    "PandaSingleChargerInsertionRLEnv": (
        "envs.charger_insertion",
        "PandaSingleChargerInsertionRLEnv",
    ),
    "PandaSingleGearInsertionRLEnv": (
        "envs.gear_insertion",
        "PandaSingleGearInsertionRLEnv",
    ),
    "SingleArmInsertRolloutSnapshot": (
        "envs.bimanual_assembly",
        "SingleArmInsertRolloutSnapshot",
    ),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value
