"""Hydra profile discovery and composition for all RL backends."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from finest_runtime import runtime_path

from envs.tasks import BackendId, resolve_task


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOT = PROJECT_ROOT / "config"
_PROFILE_FILES = ("environment.yaml", "train.yaml", "eval.yaml")
_BACKEND_DIRECTORIES = {
    "sb3": BackendId.CPU_SB3,
    "mjlab": BackendId.MJLAB,
}

# Shared by RL profiles and the public collection/evaluation configuration.
# Do not cache: launchers may select project roots after importing this module.
OmegaConf.register_new_resolver("finest_path", runtime_path, replace=True)


@dataclass(frozen=True)
class ProfileRef:
    task_id: str
    backend_name: str
    backend_id: BackendId
    profile: str
    mode: str
    path: Path
    config_name: str

    @property
    def directory(self) -> Path:
        return self.path.parent


def resolve_profile_path(path: str | Path, *, expected_mode: str | None = None) -> ProfileRef:
    selected = Path(path).expanduser()
    if not selected.is_absolute():
        selected = PROJECT_ROOT / selected
    selected = selected.resolve()
    try:
        relative = selected.relative_to(CONFIG_ROOT)
    except ValueError as error:
        raise ValueError(
            f"RL config must be below {CONFIG_ROOT}: {selected}"
        ) from error
    if len(relative.parts) != 4:
        raise ValueError(
            "RL config must match "
            "config/<task_id>/<backend>/<profile>/<mode>.yaml"
        )
    task_id, backend_name, profile, filename = relative.parts
    if task_id == "_shared":
        raise ValueError("Shared recipes are not runnable profiles")
    try:
        backend_id = _BACKEND_DIRECTORIES[backend_name]
    except KeyError as error:
        valid = ", ".join(_BACKEND_DIRECTORIES)
        raise ValueError(f"Unknown profile backend {backend_name!r}; expected {valid}") from error
    mode = selected.stem
    if filename != f"{mode}.yaml" or mode not in {"environment", "train", "eval"}:
        raise ValueError(f"Unknown RL profile file: {selected}")
    if expected_mode is not None and mode != expected_mode:
        raise ValueError(f"Expected {expected_mode}.yaml, got {filename}")
    if not selected.is_file():
        raise FileNotFoundError(selected)
    missing = [
        name for name in _PROFILE_FILES if not (selected.parent / name).is_file()
    ]
    if missing:
        raise ValueError(
            f"Profile {selected.parent} is incomplete; missing: {', '.join(missing)}"
        )
    return ProfileRef(
        task_id=task_id,
        backend_name=backend_name,
        backend_id=backend_id,
        profile=profile,
        mode=mode,
        path=selected,
        config_name=relative.with_suffix("").as_posix(),
    )


def compose_profile(
    profile: ProfileRef | str | Path,
    *,
    overrides: Iterable[str] = (),
    expected_mode: str | None = None,
) -> tuple[ProfileRef, DictConfig]:
    selected = (
        profile
        if isinstance(profile, ProfileRef)
        else resolve_profile_path(profile, expected_mode=expected_mode)
    )
    if expected_mode is not None and selected.mode != expected_mode:
        raise ValueError(f"Expected {expected_mode}.yaml, got {selected.path.name}")
    with initialize_config_dir(
        version_base="1.3",
        config_dir=str(CONFIG_ROOT),
    ):
        config = compose(
            config_name=selected.config_name,
            overrides=list(overrides),
        )
    environment = config.get("environment")
    if environment is not None:
        task_id = str(environment.get("task_id") or "")
        asset_id = environment.get("asset_id")
        if task_id != selected.task_id:
            raise ValueError(
                f"Profile directory task_id={selected.task_id!r} does not match "
                f"environment.task_id={task_id!r}"
            )
        resolve_task(
            task_id,
            None if asset_id is None else str(asset_id),
            selected.backend_id,
        )
    return selected, config


def list_profiles() -> tuple[ProfileRef, ...]:
    result: list[ProfileRef] = []
    for path in sorted(CONFIG_ROOT.glob("*/*/*/train.yaml")):
        if "_shared" in path.parts:
            continue
        result.append(resolve_profile_path(path))
    return tuple(result)


__all__ = [
    "PROJECT_ROOT",
    "ProfileRef",
    "CONFIG_ROOT",
    "compose_profile",
    "list_profiles",
    "resolve_profile_path",
]
