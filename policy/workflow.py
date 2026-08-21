"""Shared task-profile identity and artifact layout for IL baselines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from omegaconf import OmegaConf

from envs.rl.common.profile import compose_profile


@dataclass(frozen=True)
class IlWorkflow:
    task_id: str
    backend: str
    profile: str
    task_mode: str
    episode_count: int
    raw_dataset: Path
    processed_dataset: Path
    training_run: Path | None


def resolve_il_workflow(
    *,
    policy_directory: str,
    task_id: str,
    profile_ref: str,
    episode_count: int,
    seed: int | None = None,
    artifact_suffix: str | None = None,
) -> IlWorkflow:
    if episode_count <= 0:
        raise ValueError("episode_count must be positive")
    if "/" not in profile_ref:
        raise ValueError("profile must be <backend>/<profile>")
    if artifact_suffix is not None and (
        not artifact_suffix
        or any(character not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for character in artifact_suffix)
    ):
        raise ValueError(
            "artifact_suffix must contain only lowercase letters, digits, '_' or '-'"
        )
    artifact_group = (
        str(episode_count)
        if artifact_suffix is None
        else f"{episode_count}_{artifact_suffix}"
    )
    backend, profile_name = profile_ref.split("/", 1)
    profile, source = compose_profile(
        Path("config")
        / task_id
        / backend
        / profile_name
        / "environment.yaml",
        expected_mode="environment",
    )
    resolved = OmegaConf.to_container(source, resolve=True)
    if not isinstance(resolved, dict):
        raise TypeError("Task environment profile did not resolve to a mapping")
    task_mode = str(resolved.get("task_mode") or "")
    if task_mode not in {"insert_only", "grasp_then_insert"}:
        raise ValueError("Task environment profile must declare task_mode")
    raw = Path("data") / task_id / backend / profile_name
    processed = (
        Path("policy")
        / policy_directory
        / "processed_data"
        / task_id
        / backend
        / profile_name
        / artifact_group
    )
    run = (
        None
        if seed is None
        else Path("policy")
        / policy_directory
        / "checkpoints"
        / task_id
        / backend
        / profile_name
        / artifact_group
        / str(seed)
        / "run"
    )
    return IlWorkflow(
        task_id=profile.task_id,
        backend=profile.backend_name,
        profile=profile.profile,
        task_mode=task_mode,
        episode_count=int(episode_count),
        raw_dataset=raw,
        processed_dataset=processed,
        training_run=run,
    )


__all__ = ["IlWorkflow", "resolve_il_workflow"]
