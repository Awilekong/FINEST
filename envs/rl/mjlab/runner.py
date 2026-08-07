from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import deque
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from mjlab.rl import MjlabOnPolicyRunner
from rich.text import Text

from benchmark.console import console
from envs.rl.mjlab.config import (
    EVAL_DEVICE,
    MAX_ITERATIONS,
    TRAIN_EVAL_EPISODES,
    VIDEO_CAMERAS,
    VIDEO_DEVICE,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    WANDB_LOGGING_CONTRACT_VERSION,
    config_fingerprint,
    training_recipe,
)
from envs.rl.mjlab.console import (
    format_evaluation_summary,
    format_training_summary,
)
from envs.rl.mjlab.env import (
    DIAGNOSTIC_METRIC_KEYS,
    FORCEBENCH_DIAGNOSTIC_METRICS_KEY,
    FORCEBENCH_STEP_METRICS_KEY,
    REWARD_COMPONENT_KEYS,
)
from envs.rl.mjlab import wall_pivot_config
from envs.rl.mjlab.normalization import Sb3VecNormalizeWrapper
from envs.rl.mjlab.layout import checkpoints_dir


class ForceBenchOnPolicyRunner(MjlabOnPolicyRunner):
    """Task-calibrated RSL-RL runner with rank-zero evaluation and video hooks."""

    def __init__(
        self,
        env,
        train_cfg: dict[str, Any],
        log_dir: str | None = None,
        device: str = "cpu",
    ) -> None:
        self._session_started_at = time.monotonic()
        extension = train_cfg.get("forcebench") or {}
        self.forcebench_config = dict(extension.get("config") or {})
        self.training_plan = dict(extension.get("training_plan") or {})
        self._target_iterations = int(train_cfg.get("max_iterations", MAX_ITERATIONS))
        env = Sb3VecNormalizeWrapper(
            env,
            norm_obs=True,
            norm_reward=True,
            clip_obs=5.0,
            clip_reward=float("inf"),
            gamma=0.995,
            epsilon=1.0e-8,
        )
        super().__init__(env, train_cfg, log_dir, device)
        self._run_dir = Path(str(log_dir)).resolve() if log_dir else None
        self._evaluated_checkpoints: set[Path] = set()
        task_name = str(self.forcebench_config.get("environment", {}).get("task_id", ""))
        if task_name == "wall_pivot":
            self._reward_component_keys = wall_pivot_config.REWARD_COMPONENT_KEYS
            self._diagnostic_metric_keys = (
                "actual_invalid_envs",
                "batch_emergency_resets",
                "peer_truncations",
                "reset_invariant_violations",
                "invalid_non_finite_state",
                "invalid_non_finite_reward",
                "invalid_box_fallen_or_hand_contact",
            )
        else:
            self._reward_component_keys = REWARD_COMPONENT_KEYS
            self._diagnostic_metric_keys = DIAGNOSTIC_METRIC_KEYS
        self._rollout_metric_sums = torch.zeros(
            len(self._reward_component_keys),
            device=self.device,
            dtype=torch.float64,
        )
        self._rollout_metric_count = 0
        self._diagnostic_metric_sums = torch.zeros(
            len(self._diagnostic_metric_keys),
            device=self.device,
            dtype=torch.float64,
        )
        self._episode_returns = torch.zeros(
            self.env.num_envs, device=self.device, dtype=torch.float64
        )
        self._episode_lengths = torch.zeros(
            self.env.num_envs, device=self.device, dtype=torch.int64
        )
        self._rollout_step_index = 0
        self._iteration_episode_records: list[torch.Tensor] = []
        self._recent_episode_returns: deque[float] = deque(maxlen=100)
        self._recent_episode_lengths: deque[int] = deque(maxlen=100)
        self._terminal_successes: deque[float] = deque(maxlen=100)
        self._protect_logger_rng()
        self._log_raw_environment_rewards()
        if self.gpu_global_rank == 0 and self._run_dir is not None:
            self._initialize_run_metadata()
        resume_checkpoint = self.forcebench_config.get("run", {}).get(
            "resume_checkpoint"
        )
        warm_start_checkpoint = self.forcebench_config.get("run", {}).get(
            "warm_start_checkpoint"
        )
        if self._run_dir is not None and resume_checkpoint:
            self.load(str(Path(str(resume_checkpoint)).expanduser().resolve()))
        elif self._run_dir is not None and warm_start_checkpoint:
            infos = super().load(
                str(Path(str(warm_start_checkpoint)).expanduser().resolve()),
                load_cfg={"actor": True, "critic": True, "iteration": False},
                strict=True,
                map_location=device,
            )
            if not isinstance(infos, dict) or "vecnormalize" not in infos:
                raise ValueError(
                    "MJLab warm-start checkpoint is missing the "
                    "task-calibrated VecNormalize state"
                )
            self.env.load_normalization_state_dict(infos["vecnormalize"])

    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location: str | None = None,
    ) -> dict:
        """Restore a checkpoint and continue after its completed iteration."""
        infos = super().load(path, load_cfg, strict, map_location)
        if not isinstance(infos, dict) or "vecnormalize" not in infos:
            raise ValueError(
                "MJLab checkpoint is missing the task-calibrated VecNormalize state"
            )
        self.env.load_normalization_state_dict(infos["vecnormalize"])
        self.current_learning_iteration += 1
        return infos

    def _log_raw_environment_rewards(self) -> None:
        process_env_step = self.logger.process_env_step
        log_iteration = self.logger.log

        def process_raw_reward(rewards, dones, extras, intrinsic_rewards=None):
            step_metrics = extras.get(FORCEBENCH_STEP_METRICS_KEY, {})
            if step_metrics:
                values = torch.stack(
                    [step_metrics[key].detach() for key in self._reward_component_keys]
                )
                self._rollout_metric_sums += values.to(torch.float64).sum(dim=1)
                self._rollout_metric_count += int(values.shape[1])
            diagnostic_metrics = extras.get(FORCEBENCH_DIAGNOSTIC_METRICS_KEY, {})
            if diagnostic_metrics:
                self._diagnostic_metric_sums += torch.stack(
                    [
                        diagnostic_metrics[key]
                        .detach()
                        .to(device=self.device, dtype=torch.float64)
                        for key in self._diagnostic_metric_keys
                    ]
                )

            logger_extras = extras
            episode_log = extras.get("log")
            if episode_log:
                logger_extras = dict(extras)
                logger_extras["log"] = {
                    key: value
                    for key, value in episode_log.items()
                    if not key.startswith(("Episode_Metrics/", "Episode_Reward/"))
                }
            raw_rewards = extras.get(Sb3VecNormalizeWrapper.RAW_REWARDS_KEY, rewards)
            self._episode_returns += raw_rewards.detach().to(torch.float64)
            self._episode_lengths += 1
            terminal_success = extras.get("terminal_success")
            if terminal_success is not None:
                done_mask = dones.detach().to(device=self.device, dtype=torch.bool)
                done_env_ids = done_mask.nonzero(as_tuple=False).squeeze(-1)
                terminal_env_ids = extras.get("terminal_env_ids", done_env_ids)
                terminal_env_ids = terminal_env_ids.detach().to(
                    device=self.device, dtype=torch.long
                )
                successes = terminal_success.detach().to(
                    device=self.device, dtype=torch.bool
                )
                terminal_invalid = extras.get("terminal_invalid_physics")
                if terminal_invalid is None:
                    terminal_invalid = torch.zeros_like(successes)
                else:
                    terminal_invalid = terminal_invalid.detach().to(
                        device=self.device, dtype=torch.bool
                    )
                if not (
                    len(terminal_env_ids)
                    == len(successes)
                    == len(terminal_invalid)
                    == len(done_env_ids)
                ) or not torch.equal(torch.sort(terminal_env_ids).values, done_env_ids):
                    raise RuntimeError(
                        "MJLab terminal records do not match the completed episodes"
                    )
                # A rank-local emergency reset truncates every healthy peer.
                # Those censored trajectories are valid PPO timeouts, but they
                # are not completed task episodes and must not replace the
                # rolling success/return window. Keep only the truly invalid
                # worlds, recorded as failures, from an emergency batch.
                record_selector = (
                    terminal_invalid
                    if bool(torch.any(terminal_invalid))
                    else torch.ones_like(terminal_invalid)
                )
                record_env_ids = terminal_env_ids[record_selector]
                if len(record_env_ids):
                    returns = self._episode_returns[record_env_ids]
                    lengths = self._episode_lengths[record_env_ids]
                    recorded_successes = successes[record_selector].to(torch.float64)
                    recorded_successes[terminal_invalid[record_selector]] = 0.0
                    self._iteration_episode_records.append(
                        torch.stack(
                            (
                                torch.full_like(
                                    returns, float(self._rollout_step_index)
                                ),
                                record_env_ids.to(torch.float64),
                                returns,
                                lengths.to(torch.float64),
                                recorded_successes,
                            ),
                            dim=-1,
                        )
                    )
                self._episode_returns[done_mask] = 0.0
                self._episode_lengths[done_mask] = 0
            process_env_step(raw_rewards, dones, logger_extras, intrinsic_rewards)
            self._rollout_step_index += 1

        def log_cpu_rollout_metrics(*args, **kwargs):
            totals = torch.stack(
                [
                    *self._rollout_metric_sums,
                    torch.tensor(
                        float(self._rollout_metric_count),
                        device=self.device,
                        dtype=torch.float64,
                    ),
                ]
            )
            distributed = (
                torch.distributed.is_available() and torch.distributed.is_initialized()
            )
            if distributed:
                torch.distributed.all_reduce(totals)
                torch.distributed.all_reduce(self._diagnostic_metric_sums)
            local_records = (
                torch.cat(self._iteration_episode_records)[-100:]
                if self._iteration_episode_records
                else torch.empty((0, 5), device=self.device, dtype=torch.float64)
            )
            if distributed:
                local_count = torch.tensor(
                    local_records.shape[0], device=self.device, dtype=torch.int64
                )
                rank_counts = [
                    torch.zeros_like(local_count)
                    for _ in range(torch.distributed.get_world_size())
                ]
                torch.distributed.all_gather(rank_counts, local_count)
                max_count = max(int(value.item()) for value in rank_counts)
                if max_count > 0:
                    padded = torch.zeros(
                        (max_count, 5),
                        device=self.device,
                        dtype=torch.float64,
                    )
                    padded[: local_records.shape[0]] = local_records
                    gathered_records = [torch.zeros_like(padded) for _ in rank_counts]
                    torch.distributed.all_gather(gathered_records, padded)
                    rank_records = [
                        values[: int(count.item())]
                        for values, count in zip(
                            gathered_records, rank_counts, strict=True
                        )
                    ]
                else:
                    rank_records = [local_records for _ in rank_counts]
            else:
                rank_records = [local_records]

            if self.gpu_global_rank == 0:
                ordered_records = [
                    (step, rank, env_id, episode_return, episode_length, success)
                    for rank, records in enumerate(rank_records)
                    for (
                        step,
                        env_id,
                        episode_return,
                        episode_length,
                        success,
                    ) in records.cpu().tolist()
                ]
                ordered_records.sort(key=lambda record: record[:3])
                for (
                    _,
                    _,
                    _,
                    episode_return,
                    episode_length,
                    success,
                ) in ordered_records:
                    self._recent_episode_returns.append(float(episode_return))
                    self._recent_episode_lengths.append(int(episode_length))
                    self._terminal_successes.append(float(success))

            count = float(totals[-1].item())
            diagnostic_totals = {
                key: float(value.item())
                for key, value in zip(
                    self._diagnostic_metric_keys,
                    self._diagnostic_metric_sums,
                    strict=True,
                )
            }
            if self.logger.writer is not None and count > 0.0:
                self.logger.ep_extras.append(
                    {
                        **{
                            f"ForceBench_Rollout/{key}": totals[index] / count
                            for index, key in enumerate(self._reward_component_keys)
                        },
                        **{
                            f"ForceBench_Rollout/{key}": value.clone()
                            for key, value in zip(
                                self._diagnostic_metric_keys,
                                self._diagnostic_metric_sums,
                                strict=True,
                            )
                        },
                        **(
                            {
                                "ForceBench_Rollout/ep_rew_mean": sum(
                                    self._recent_episode_returns
                                )
                                / len(self._recent_episode_returns),
                                "ForceBench_Rollout/ep_len_mean": sum(
                                    self._recent_episode_lengths
                                )
                                / len(self._recent_episode_lengths),
                            }
                            if self._recent_episode_returns
                            else {}
                        ),
                        **(
                            {
                                "ForceBench_Rollout/success": (
                                    sum(self._terminal_successes)
                                    / len(self._terminal_successes)
                                )
                            }
                            if self._terminal_successes
                            else {}
                        ),
                    }
                )
            try:
                required = {
                    "it",
                    "start_it",
                    "total_it",
                    "collect_time",
                    "learn_time",
                    "loss_dict",
                    "learning_rate",
                    "action_std",
                }
                print_summary = (
                    self.gpu_global_rank == 0
                    and self.logger.writer is not None
                    and required.issubset(kwargs)
                )
                if not print_summary:
                    return log_iteration(*args, **kwargs)

                logger_kwargs = dict(kwargs)
                logger_kwargs["print_minimal"] = True
                # RSL-RL still owns scalar persistence and timing state. Hide
                # only its verbose console block, then print a stable task-level
                # summary below.
                with redirect_stdout(StringIO()):
                    result = log_iteration(*args, **logger_kwargs)

                iteration = int(kwargs["it"]) + 1
                start_iteration = int(kwargs["start_it"])
                total_iterations = int(kwargs["total_it"])
                completed_in_session = max(1, iteration - start_iteration)
                remaining_iterations = max(0, total_iterations - iteration)
                elapsed = time.monotonic() - self._session_started_at
                eta = elapsed / completed_in_session * remaining_iterations
                collect_time = float(kwargs["collect_time"])
                learn_time = float(kwargs["learn_time"])
                collection_size = self._global_step(1)
                fps = int(collection_size / (collect_time + learn_time))
                losses = {
                    str(key): float(value) for key, value in kwargs["loss_dict"].items()
                }
                success_rate = (
                    sum(self._terminal_successes) / len(self._terminal_successes)
                    if self._terminal_successes
                    else None
                )
                episode_return = (
                    sum(self._recent_episode_returns)
                    / len(self._recent_episode_returns)
                    if self._recent_episode_returns
                    else None
                )
                episode_length = (
                    sum(self._recent_episode_lengths)
                    / len(self._recent_episode_lengths)
                    if self._recent_episode_lengths
                    else None
                )
                action_std = kwargs["action_std"]
                mean_action_std = float(
                    action_std.mean().item()
                    if hasattr(action_std, "mean")
                    else action_std
                )
                target_steps = int(
                    self.training_plan.get(
                        "target_timesteps",
                        self.forcebench_config["training"]["total_timesteps"],
                    )
                )
                rendered = format_training_summary(
                    iteration=iteration,
                    total_iterations=total_iterations,
                    total_steps=self._global_step(iteration),
                    target_steps=target_steps,
                    session_elapsed_seconds=elapsed,
                    eta_seconds=eta,
                    fps=fps,
                    collection_seconds=collect_time,
                    learning_seconds=learn_time,
                    success_rate=success_rate,
                    episode_return=episode_return,
                    episode_length=episode_length,
                    episode_window=len(self._terminal_successes),
                    losses=losses,
                    learning_rate=float(kwargs["learning_rate"]),
                    action_std=mean_action_std,
                    desired_kl=training_recipe(
                        self.forcebench_config
                    ).desired_kl,
                    diagnostics=diagnostic_totals,
                    color=console.is_terminal,
                )
                console.print(
                    Text.from_ansi(rendered) if console.is_terminal else rendered
                )
                return result
            finally:
                self._rollout_metric_sums.zero_()
                self._diagnostic_metric_sums.zero_()
                self._rollout_metric_count = 0
                self._rollout_step_index = 0
                self._iteration_episode_records.clear()

        self.logger.process_env_step = process_raw_reward
        self.logger.log = log_cpu_rollout_metrics

    def _protect_logger_rng(self) -> None:
        initialize = self.logger.init_logging_writer

        def stable_initialize() -> None:
            python_state = random.getstate()
            numpy_state = np.random.get_state()
            torch_state = torch.random.get_rng_state()
            cuda_states = (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
            )
            initialize()
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_state)
            if cuda_states:
                torch.cuda.set_rng_state_all(cuda_states)

        self.logger.init_logging_writer = stable_initialize

    def _initialize_run_metadata(self) -> None:
        assert self._run_dir is not None
        params_dir = self._run_dir / "params"
        params_dir.mkdir(parents=True, exist_ok=True)
        forcebench_path = params_dir / "forcebench.yaml"
        if not forcebench_path.exists():
            with forcebench_path.open("w", encoding="utf-8") as stream:
                yaml.safe_dump(self.forcebench_config, stream, sort_keys=False)
        metadata_path = self._run_dir / "run_metadata.json"
        fingerprint = config_fingerprint(
            self.forcebench_config,
            world_size=self.gpu_world_size,
        )
        environment_cfg = dict(self.forcebench_config.get("environment") or {})
        task_name = str(environment_cfg.get("task_id", "single_arm_insert"))
        metadata = {
            "task": task_name,
            "training_recipe_version": training_recipe(
                self.forcebench_config
            ).name,
            "reward_recipe_version": str(
                self.forcebench_config.get("reward_recipe", "factory_v1")
            ),
            "gpu_ids": list(self.forcebench_config["runtime"]["gpu_ids"]),
            "world_size": self.gpu_world_size,
            "num_envs": int(
                self.training_plan.get(
                    "num_envs", self.env.num_envs * self.gpu_world_size
                )
            ),
            "num_envs_per_gpu": self.env.num_envs,
            "num_steps_per_env": int(self.cfg["num_steps_per_env"]),
            "target_iterations": self._target_iterations,
            "target_timesteps": int(
                self.training_plan.get(
                    "target_timesteps",
                    self._global_step(self._target_iterations),
                )
            ),
            "scheduled_timesteps": self._global_step(self._target_iterations),
            "global_batch_size": self._global_step(1),
            "effective_minibatch_size": int(
                self.training_plan.get("effective_minibatch_size", 0)
            ),
            "num_mini_batches": int(self.cfg["algorithm"]["num_mini_batches"]),
            "num_learning_epochs": int(self.cfg["algorithm"]["num_learning_epochs"]),
            "optimizer_steps_per_iteration": int(
                self.cfg["algorithm"]["num_mini_batches"]
                * self.cfg["algorithm"]["num_learning_epochs"]
            ),
            "wandb_logging_contract_version": WANDB_LOGGING_CONTRACT_VERSION,
            "config_fingerprint": fingerprint,
        }
        unwrapped = getattr(self.env, "unwrapped", None)
        state = getattr(unwrapped, "forcebench_state", None)
        if state is not None and hasattr(state, "insertion_depth_m"):
            insertion_depth_m = float(state.insertion_depth_m)
            reward_cfg = state.cfg["reward"]["tacinsert"]
            metadata.update(
                {
                    "asset_id": state.asset_id,
                    "insertion_depth_m": insertion_depth_m,
                    "root_z_milestones_m": {
                        name: insertion_depth_m * float(reward_cfg[f"{name}_fraction"])
                        for name in ("engage_half", "engage", "success")
                    },
                }
            )
        if state is not None and task_name == "wall_pivot":
            metadata.update(
                {
                    "box_half_size_m": list(environment_cfg.get("box_half_size", [])),
                    "box_mass_scale": environment_cfg.get("box_mass_scale"),
                    "initial_box_angle_range_deg": environment_cfg.get(
                        "initial_box_angle_range_deg"
                    ),
                    "initial_box_yaw_range_deg": environment_cfg.get(
                        "initial_box_yaw_range_deg"
                    ),
                    "initial_box_wall_gap_range_m": environment_cfg.get(
                        "initial_box_wall_gap_range"
                    ),
                    "position_action_scale_m": environment_cfg.get(
                        "position_action_scale"
                    ),
                    "rotation_action_limit_deg": environment_cfg.get(
                        "rotation_action_limit_deg"
                    ),
                }
            )
        if metadata_path.is_file():
            previous = json.loads(metadata_path.read_text(encoding="utf-8"))
            expected_fingerprint = config_fingerprint(
                self.forcebench_config,
                world_size=self.gpu_world_size,
            )
            if previous.get("config_fingerprint") != expected_fingerprint:
                raise ValueError(
                    "Cannot resume MJLab training after changing the task, agent, "
                    "environment count, or GPU world size"
                )
            if (
                previous.get("wandb_logging_contract_version")
                != WANDB_LOGGING_CONTRACT_VERSION
            ):
                raise ValueError(
                    "Cannot resume MJLab training from a different logging "
                    "contract version"
                )
        else:
            metadata_path.write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

    def learn(
        self, num_learning_iterations: int, init_at_random_ep_len: bool = False
    ) -> None:
        del num_learning_iterations
        remaining = max(0, self._target_iterations - self.current_learning_iteration)
        if remaining == 0:
            return
        self._configure_git_snapshot_sources()
        super().learn(
            num_learning_iterations=remaining,
            init_at_random_ep_len=init_at_random_ep_len,
        )

    def _configure_git_snapshot_sources(self) -> None:
        """Limit RSL-RL's code snapshot to the checked-out product repository."""
        # RSL-RL and MJLab register their installed package files as Git
        # snapshot sources. Wheels/Conda packages have no .git directory, so
        # keep the useful product repository snapshot and avoid two harmless
        # but noisy "Could not find git repository" warnings.
        self.logger.git_status_repos = [str(Path(__file__).resolve())]

    def save(self, path: str, infos: dict | None = None) -> None:
        infos = dict(infos or {})
        infos["vecnormalize"] = self.env.normalization_state_dict()
        requested = Path(path).expanduser().resolve()
        if self._run_dir is not None and requested.parent == self._run_dir:
            checkpoint_dir = checkpoints_dir(self._run_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            requested = checkpoint_dir / requested.name
        super().save(str(requested), infos)
        if self.gpu_global_rank != 0 or self._run_dir is None:
            return
        if not bool(self.forcebench_config["evaluation"]["enabled"]):
            return
        checkpoint = requested
        if checkpoint in self._evaluated_checkpoints:
            return
        self._evaluated_checkpoints.add(checkpoint)
        checkpoint_iteration = self.current_learning_iteration
        iteration = checkpoint_iteration + 1
        if (
            not self._should_evaluate(checkpoint_iteration)
            and iteration != self._target_iterations
        ):
            return
        evaluation_dir = self._run_dir / "gpu_eval" / f"iteration_{iteration:05d}"
        summary = self._run_evaluator(
            checkpoint=checkpoint,
            output_dir=evaluation_dir,
        )
        global_step = self._global_step(iteration)
        summary["iteration"] = iteration
        summary["global_step"] = global_step
        self._log_evaluation(summary, checkpoint_iteration)
        promoted = self._promote_best(
            checkpoint,
            evaluation_dir / "summary.json",
            summary,
        )
        rendered = format_evaluation_summary(
            summary,
            promoted=promoted,
            color=console.is_terminal,
        )
        console.print(Text.from_ansi(rendered) if console.is_terminal else rendered)
        if bool(self.forcebench_config["video"]["enabled"]):
            self._run_video(checkpoint=checkpoint, iteration=iteration)

    def _should_evaluate(self, iteration: int) -> bool:
        config = self.forcebench_config["evaluation"]
        if not bool(config["enabled"]):
            return False
        rollout = self._global_step(1)
        save_interval = int(self.cfg["save_interval"])

        def checkpoint_index(step: int) -> int:
            ideal_index = float(step) / float(rollout) - 1.0
            return max(0, round(ideal_index / save_interval) * save_interval)

        evaluations = int(config["evaluations_per_training"])
        target_steps = self.training_plan.get("target_timesteps")
        if target_steps is None:
            target_steps = self.forcebench_config["training"]["total_timesteps"]
        target_steps = int(target_steps)
        # save() always evaluates the final checkpoint.  Schedule the preceding
        # N-1 events at equal fractions of the requested training budget.
        targets = [
            math.ceil(target_steps * index / evaluations)
            for index in range(1, evaluations)
        ]
        return iteration in {checkpoint_index(step) for step in targets}

    def _global_step(self, iteration: int) -> int:
        return (
            int(iteration)
            * int(self.env.num_envs)
            * int(self.cfg["num_steps_per_env"])
            * int(self.gpu_world_size)
        )

    def _tool_environment(self, device: str) -> dict[str, str]:
        environment = os.environ.copy()
        environment["MUJOCO_GL"] = "egl"
        environment["HYDRA_FULL_ERROR"] = "1"
        index = torch.device(device).index
        environment["MUJOCO_EGL_DEVICE_ID"] = str(0 if index is None else index)
        for key in (
            "RANK",
            "LOCAL_RANK",
            "GROUP_RANK",
            "LOCAL_WORLD_SIZE",
            "WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
        ):
            environment.pop(key, None)
        return environment

    def _run_tool(
        self,
        *,
        label: str,
        command: list[str],
        output_dir: Path,
        device: str,
    ) -> float:
        output_dir.mkdir(parents=True, exist_ok=True)
        log_path = output_dir / f"{label}.log"
        start = time.perf_counter()
        with log_path.open("w", encoding="utf-8", buffering=1) as stream:
            result = subprocess.run(
                command,
                cwd=Path(__file__).resolve().parents[3],
                env=self._tool_environment(device),
                stdout=stream,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        if result.returncode != 0:
            tail = "\n".join(
                log_path.read_text(encoding="utf-8", errors="replace").splitlines()[
                    -40:
                ]
            )
            raise RuntimeError(f"{label} failed: {log_path}\n{tail}")
        return time.perf_counter() - start

    def _run_evaluator(
        self,
        *,
        checkpoint: Path,
        output_dir: Path,
    ) -> dict[str, Any]:
        assert self._run_dir is not None
        command = [
            sys.executable,
            "-m",
            "envs.rl.mjlab.eval",
            "--run-dir",
            str(self._run_dir),
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(output_dir),
            "--episodes",
            str(TRAIN_EVAL_EPISODES),
        ]
        console.print(
            f"[EVAL]    running {TRAIN_EVAL_EPISODES} GPU episodes for "
            f"{checkpoint.name} ..."
        )
        self._run_tool(
            label="gpu-eval",
            command=command,
            output_dir=output_dir,
            device=EVAL_DEVICE,
        )
        return json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))

    def _run_video(self, *, checkpoint: Path, iteration: int) -> None:
        assert self._run_dir is not None
        output_dir = self._run_dir / "gpu_videos" / f"iteration_{iteration:05d}"
        command = [
            sys.executable,
            "-m",
            "script.visualize.render_single_arm_insert_mjlab",
            "--run-dir",
            str(self._run_dir),
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(output_dir),
            "--cameras",
            *VIDEO_CAMERAS,
            "--width",
            str(VIDEO_WIDTH),
            "--height",
            str(VIDEO_HEIGHT),
        ]
        try:
            elapsed = self._run_tool(
                label="gpu-video",
                command=command,
                output_dir=output_dir,
                device=VIDEO_DEVICE,
            )
            console.print(
                f"[VIDEO]   front+wrist saved | {elapsed:.1f}s | {output_dir}",
                style="success",
            )
        except RuntimeError as exc:
            console.print(f"[gpu-video] non-fatal failure: {exc}", style="warning")

    def _log_evaluation(self, summary: dict[str, Any], iteration: int) -> None:
        writer = self.logger.writer
        if writer is None:
            return
        for key in (
            "success_rate",
            "strict_success_rate",
            "mean_episode_return",
            "invalid_physics_rate",
            *(f"{name}_mean" for name in self._reward_component_keys),
        ):
            if key in summary:
                writer.add_scalar(f"EvalGPU/{key}", float(summary[key]), iteration)

    def _promote_best(
        self,
        checkpoint: Path,
        summary_path: Path,
        summary: dict[str, Any],
    ) -> bool:
        assert self._run_dir is not None
        metadata_path = self._run_dir / "best_gpu_eval.json"
        primary = (
            float(summary["strict_success_rate"])
            if bool(summary.get("strict_connector_applicable", False))
            else float(summary["success_rate"])
        )
        score = (
            primary,
            float(summary["success_rate"]),
            float(summary["mean_episode_return"]),
        )
        if metadata_path.is_file():
            previous = json.loads(metadata_path.read_text(encoding="utf-8"))
            previous_primary = (
                float(previous["strict_success_rate"])
                if bool(previous.get("strict_connector_applicable", False))
                else float(previous["success_rate"])
            )
            previous_score = (
                previous_primary,
                float(previous["success_rate"]),
                float(previous["mean_episode_return"]),
            )
            if score <= previous_score:
                return False
        payload = {
            **summary,
            "checkpoint": str(checkpoint),
            "summary": str(summary_path),
        }
        self._atomic_copy(checkpoints_dir(self._run_dir) / "best_model.pt", checkpoint)
        self._atomic_json(metadata_path, payload)
        return True

    @staticmethod
    def _atomic_copy(destination: Path, source: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp")
        temporary.unlink(missing_ok=True)
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)

    @staticmethod
    def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
