from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import statistics
from typing import Any

import torch


class JsonlWandbLogger:
    """Minimal RSL-RL logger backed only by JSONL and an optional W&B run."""

    def __init__(
        self,
        *,
        log_dir: str | Path | None,
        cfg: dict[str, Any],
        num_envs: int,
        world_size: int,
        rank: int,
        device: str,
        wandb_run: Any | None,
        video_manager: Any | None = None,
    ) -> None:
        self.log_dir = None if log_dir is None else str(Path(log_dir))
        self.cfg = cfg
        self.disable_logs = rank != 0
        self.num_envs = int(num_envs)
        self.world_size = int(world_size)
        self.device = device
        self.wandb_run = wandb_run
        self.video_manager = video_manager
        self.rewbuffer: deque[float] = deque(maxlen=100)
        self.lenbuffer: deque[float] = deque(maxlen=100)
        self.current_rewards = torch.zeros(num_envs, device=device)
        self.current_lengths = torch.zeros(num_envs, device=device)
        self.metrics_path = (
            None if log_dir is None else Path(log_dir) / "training_metrics.jsonl"
        )
        self.total_time = 0.0
        self.last_global_environment_steps = 0

    def process_env_step(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict,
        intrinsic_rewards: torch.Tensor | None = None,
    ) -> None:
        del extras
        total_rewards = rewards if intrinsic_rewards is None else rewards + intrinsic_rewards
        self.current_rewards += total_rewards
        self.current_lengths += 1
        done_ids = dones.bool().nonzero(as_tuple=False).flatten()
        if done_ids.numel():
            self.rewbuffer.extend(self.current_rewards[done_ids].detach().cpu().tolist())
            self.lenbuffer.extend(self.current_lengths[done_ids].detach().cpu().tolist())
            self.current_rewards[done_ids] = 0
            self.current_lengths[done_ids] = 0

    def log(
        self,
        *,
        it: int,
        start_it: int,
        total_it: int,
        collect_time: float,
        learn_time: float,
        loss_dict: dict[str, Any],
        learning_rate: float,
        action_std: torch.Tensor,
        rnd_weight: float | None,
        **_: Any,
    ) -> None:
        del start_it, total_it, rnd_weight
        if self.disable_logs or self.metrics_path is None:
            return
        iteration_time = float(collect_time + learn_time)
        self.total_time += iteration_time
        global_steps = (int(it) + 1) * int(self.cfg["global_rollout_size"])
        self.last_global_environment_steps = global_steps
        metrics: dict[str, float | int] = {
            "iteration": int(it),
            "global_environment_steps": global_steps,
            "performance/collection_seconds": float(collect_time),
            "performance/learning_seconds": float(learn_time),
            "performance/throughput_steps_per_second": float(
                self.cfg["global_rollout_size"] / max(iteration_time, 1.0e-9)
            ),
            "policy/mean_action_std": float(action_std.mean().item()),
            "optimizer/learning_rate": float(learning_rate),
            "wall_time_seconds": self.total_time,
        }
        metrics.update(
            {f"loss/{name}": float(value) for name, value in loss_dict.items()}
        )
        if self.rewbuffer:
            metrics["train/mean_reward"] = statistics.mean(self.rewbuffer)
            metrics["train/mean_episode_length"] = statistics.mean(self.lenbuffer)
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(metrics, sort_keys=True) + "\n")
        if self.wandb_run is not None:
            self.wandb_run.log(metrics, step=global_steps)
        if self.video_manager is not None:
            self.video_manager.poll(wandb_run=self.wandb_run)

    def save_model(self, path: str, it: int) -> None:
        del path, it


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
