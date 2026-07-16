from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import torch

from dexjoco.training.mjlab.runner import ForceBenchOnPolicyRunner
from dexjoco.training.mjlab.task import make_runner_cfg


def latest_checkpoint(run_dir: Path) -> Path:
    for name in ("accepted_model.pt", "best_model.pt"):
        candidate = run_dir / name
        if candidate.is_file():
            return candidate.resolve()
    candidates = list(run_dir.glob("model_*.pt"))
    if not candidates:
        raise FileNotFoundError(f"No MJLab model_*.pt checkpoint found under {run_dir}")

    def iteration(path: Path) -> int:
        try:
            return int(path.stem.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            return -1

    return max(candidates, key=iteration)


class MjlabInferencePolicy:
    """Deterministic inference adapter for the task-calibrated RSL-RL actor."""

    def __init__(
        self,
        *,
        env: Any,
        config: Mapping[str, Any],
        device: str,
        checkpoint_path: Path,
    ) -> None:
        agent = asdict(make_runner_cfg(config, max_iterations=1))
        self.runner = ForceBenchOnPolicyRunner(env, agent, log_dir=None, device=device)
        self.runner.load(
            str(checkpoint_path),
            load_cfg={"actor": True},
            strict=True,
            map_location=device,
        )
        self.runner.env.training = False
        self.model = self.runner.get_inference_policy(device=device)

    def predict_tensor(
        self,
        observation: Any,
        *,
        episode_start: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.inference_mode():
            if episode_start is not None:
                self.model.reset(episode_start.to(dtype=torch.bool))
            observation = self.runner.env.normalize_observations(observation)
            return self.model(observation)
