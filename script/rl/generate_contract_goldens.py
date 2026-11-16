"""Regenerate deterministic RL profile and trajectory fixtures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import mujoco
from omegaconf import OmegaConf

from envs.rl.common.profile import compose_profile, list_profiles
from envs.rl.sb3.config import resolved_config, structure_single_arm_config
from envs.rl.sb3.environment import make_single_arm_environment


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = ROOT / "test" / "fixtures"
SOURCE_VERSION = "single_arm_insertion.v2"
PROFILE_PATHS = {
    "regular_insert": "regular_insert/sb3/default/train.yaml",
    "connector_insert": (
        "connector_insert/sb3/usb_a_phase_episode_noise_5deg_5m/train.yaml"
    ),
    "charger_insert": "charger_insert/sb3/default/train.yaml",
    "gear_insert": "gear_insert/sb3/default/train.yaml",
    "gear_assembly": "gear_assembly/sb3/default/train.yaml",
}
OMITTED_INFO_KEYS = {
    "asset_id",
    "peg_angvel_norm",
    "peg_qacc_max",
    "step_wall_time",
    "task_id",
    "task_variant",
}


def _fingerprint(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {
            str(key): _plain(item)
            for key, item in value.items()
            if key not in OMITTED_INFO_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def generate_profile_baseline() -> None:
    hashes: dict[str, str] = {}
    profiles = list_profiles()
    for train_profile in profiles:
        for mode in ("environment", "train", "eval"):
            profile, config = compose_profile(
                train_profile.directory / f"{mode}.yaml"
            )
            key = (
                f"{profile.task_id}/{profile.backend_name}/"
                f"{profile.profile}/{mode}"
            )
            hashes[key] = _fingerprint(
                OmegaConf.to_container(config, resolve=False)
            )
    _write_json(
        FIXTURE_ROOT / "rl_profile_baseline_v2.json",
        {
            "hashes": hashes,
            "profile_count": len(profiles),
            "schema": "finest.rl_profile_baseline.v2",
            "source_version": SOURCE_VERSION,
        },
    )


def generate_trajectory_golden() -> None:
    actions = np.asarray(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.1, -0.05, -0.2, 0.0, 0.0, 0.15],
            [-0.08, 0.04, -0.1, 0.0, 0.0, -0.12],
            [0.03, 0.02, 0.05, 0.0, 0.0, 0.06],
        ],
        dtype=np.float32,
    )
    seed = 20_260_723
    tasks: dict[str, Any] = {}
    for task_id, relative_path in PROFILE_PATHS.items():
        _, source = compose_profile(ROOT / "config" / relative_path)
        config = resolved_config(
            structure_single_arm_config("train", source)
        )
        environment = make_single_arm_environment(
            seed=seed,
            camera_keys=("front",),
            render_mode=None,
            environment_config=config["environment"],
            policy_config=config["policy"],
        )
        try:
            observation, reset_info = environment.reset(seed=seed)
            steps = []
            for action in actions:
                next_observation, reward, terminated, truncated, info = (
                    environment.step(action)
                )
                steps.append(
                    {
                        "observation": _plain(next_observation),
                        "reward": float(reward),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                        "info": _plain(info),
                    }
                )
            tasks[task_id] = {
                "asset_id": config["environment"].get("asset_id"),
                "reset_observation": _plain(observation),
                "reset_info": _plain(reset_info),
                "steps": steps,
            }
        finally:
            environment.close()
    _write_json(
        FIXTURE_ROOT / "rl_trajectory_golden_v2.json",
        {
            "actions": actions.tolist(),
            "schema": "finest.rl_trajectory_golden.v2",
            "mujoco_version": mujoco.__version__,
            "seed": seed,
            "source_version": SOURCE_VERSION,
            "tasks": tasks,
        },
    )


def main() -> None:
    generate_profile_baseline()
    generate_trajectory_golden()


if __name__ == "__main__":
    main()
