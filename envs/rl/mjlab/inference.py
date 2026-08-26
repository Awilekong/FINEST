from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import torch
torch.backends.cudnn.enabled = False
torch.nn.modules.rnn.RNNBase.flatten_parameters = lambda self: None

from envs.rl.mjlab.runner import ForceBenchOnPolicyRunner
from envs.rl.mjlab.task import make_runner_cfg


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
