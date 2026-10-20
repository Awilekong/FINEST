"""InsertJoco simulation environments and task registry."""

from importlib import import_module
from typing import Any


_EXPORTS = {
    "PandaBimanualAssemblyGymEnv": (
        "envs.bimanual_assembly",
        "PandaBimanualAssemblyGymEnv",
    ),
    "PandaSingleAssemblyGymEnv": (
        "envs.bimanual_assembly",
        "PandaSingleAssemblyGymEnv",
    ),
    "SingleArmInsertionEnv": (
        "envs.tasks.insertion",
        "SingleArmInsertionEnv",
    ),
    "RegularInsertionEnv": (
        "envs.tasks.insertion",
        "RegularInsertionEnv",
    ),
    "ConnectorInsertionEnv": (
        "envs.tasks.insertion",
        "ConnectorInsertionEnv",
    ),
    "ChargerInsertionEnv": (
        "envs.tasks.insertion",
        "ChargerInsertionEnv",
    ),
    "GearInsertionEnv": (
        "envs.tasks.insertion",
        "GearInsertionEnv",
    ),
    "GearAssemblyEnv": (
        "envs.tasks.insertion",
        "GearAssemblyEnv",
    ),
    "SnapFitInsertionEnv": (
        "envs.tasks.insertion",
        "SnapFitInsertionEnv",
    ),
    "SingleArmInsertRolloutSnapshot": (
        "envs.tasks.insertion.cpu_contract",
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
