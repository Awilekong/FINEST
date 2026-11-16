"""Shared task-profile identity and artifact layout for IL baselines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from omegaconf import OmegaConf

from envs.rl.common.profile import compose_profile
from finest_runtime import data_root, output_root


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
    asset_id: str | None
    task_variant: str


def resolve_il_workflow(
    *,
    policy_directory: str,
    task_id: str,
    profile_ref: str,
    episode_count: int,
    seed: int | None = None,
) -> IlWorkflow:
    if episode_count <= 0:
        raise ValueError("episode_count must be positive")
    if "/" not in profile_ref:
        raise ValueError("profile must be <backend>/<profile>")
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
    from envs.tasks import resolve_task

    environment = resolved["environment"]
    task = resolve_task(task_id, environment.get("asset_id"), profile.backend_id)
    raw = data_root() / task_id / backend / profile_name
    processed = (
        data_root() / "processed"
        / policy_directory
        / task_id
        / backend
        / profile_name
        / str(episode_count)
    )
    run = (
        None
        if seed is None
        else output_root() / "policy"
        / policy_directory
        / task_id
        / backend
        / profile_name
        / str(episode_count)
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
        asset_id=environment.get("asset_id"),
        task_variant=task.spec.task_variant,
    )


__all__ = ["IlWorkflow", "resolve_il_workflow"]
