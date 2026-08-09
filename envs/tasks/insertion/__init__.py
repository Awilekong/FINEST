"""Single-arm insertion task hierarchy."""

from importlib import import_module
from typing import Any


_EXPORTS = {
    "SingleArmInsertionEnv": ("envs.tasks.insertion.base", "SingleArmInsertionEnv"),
    "StandardInsertionEnv": ("envs.tasks.insertion.base", "StandardInsertionEnv"),
    "RegularInsertionEnv": (
        "envs.tasks.insertion.regular",
        "RegularInsertionEnv",
    ),
    "ConnectorInsertionEnv": (
        "envs.tasks.insertion.connector",
        "ConnectorInsertionEnv",
    ),
    "ChargerInsertionEnv": (
        "envs.tasks.insertion.charger",
        "ChargerInsertionEnv",
    ),
    "GearInsertionEnv": ("envs.tasks.insertion.gear", "GearInsertionEnv"),
    "GearAssemblyEnv": (
        "envs.tasks.insertion.gear_assembly",
        "GearAssemblyEnv",
    ),
    "IndustrialSurfaceFinishingEnv": (
        "envs.tasks.insertion.surface_finishing",
        "IndustrialSurfaceFinishingEnv",
    ),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(name) from error
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value
