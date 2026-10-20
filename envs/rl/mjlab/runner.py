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
    VIDEO_EPISODES,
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
    diagnostic_metric_keys,
    reward_component_keys,
)
from envs.rl.mjlab.layout import checkpoints_dir
from envs.rl.mjlab.normalization import Sb3VecNormalizeWrapper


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
        task_id = str(
            self.forcebench_config.get("environment", {}).get("task_id", "")
        )
        self._reward_component_keys = reward_component_keys(task_id)
        self._diagnostic_metric_keys = diagnostic_metric_keys(task_id)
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
        self.alg.configure_contact_teacher(
            self.forcebench_config,
            self.env.obs_rms["critic"],
            self.env.obs_rms["actor"],
        )
        self._run_dir = Path(str(log_dir)).resolve() if log_dir else None
        self._evaluated_checkpoints: set[Path] = set()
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
            self._reset_sim2real_warm_start_progress()
            if not isinstance(infos, dict) or "vecnormalize" not in infos:
                raise ValueError(
                    "MJLab warm-start checkpoint is missing the "
                    "task-calibrated VecNormalize state"
                )
            self.env.load_normalization_state_dict(infos["vecnormalize"])
            if bool(
                self.forcebench_config.get("run", {}).get(
                    "warm_start_reset_contact_residual_output", False
                )
            ):
                reset_output = getattr(
                    self.alg.get_policy(), "reset_contact_residual_output", None
                )
                if reset_output is None:
                    raise RuntimeError(
                        "Configured contact residual reset requires a compatible "
                        "Sim2Real actor"
                    )
                residual_config = self.forcebench_config.get("training", {}).get(
                    "contact_residual", {}
                )
                reset_output(
                    initial_axial_output=float(
                        residual_config.get("axial_branch_initial_output", 0.0)
                    )
                )
            axial_output_override = self.forcebench_config.get("run", {}).get(
                "warm_start_axial_branch_output_override"
            )
            if axial_output_override is not None:
                reset_axial_output = getattr(
                    self.alg.get_policy(), "reset_contact_axial_output", None
                )
                if reset_axial_output is None:
                    raise RuntimeError(
                        "Configured axial output override requires a compatible "
                        "Sim2Real actor"
                    )
                reset_axial_output(float(axial_output_override))
        # A fresh Sim2Real run must optimize the actor during the 0--5M
        # nominal-sensor curriculum.  Only an explicit warm start freezes a
        # transferred actor until additive hole-pose noise begins; treating a
        # fresh actor as a warm start silently produced critic-only training.
        self._sync_sim2real_actor_normalization()
        self._sync_sim2real_contact_action_scales()

    def _sync_sim2real_actor_normalization(self) -> None:
        algorithm = getattr(self, "alg", None)
        normalizers = getattr(getattr(self, "env", None), "obs_rms", None)
        if algorithm is None or normalizers is None:
            return
        policy = algorithm.get_policy()
        configure = getattr(policy, "configure_contact_gate_normalization", None)
        if configure is None:
            return
        normalizer = self.env.obs_rms["actor"]
        configure(
            normalizer.mean,
            normalizer.var,
            epsilon=float(self.env.epsilon),
        )

    def _sync_sim2real_contact_action_scales(self) -> None:
        """Reapply configured non-learned residual scales after checkpoint load.

        Contact residual and axial scale tensors are checkpoint buffers.  A
        diagnosed warm start may intentionally enable the already-present
        axial branch, so loading an older checkpoint must not silently restore
        its disabled (all-zero) scale buffer.
        """
        environment = self.forcebench_config.get("environment", {})
        if environment.get("task_id") != "sim2real_insert":
            return
        residual = self.forcebench_config.get("training", {}).get(
            "contact_residual", {}
        )
        if not bool(residual.get("enabled", False)):
            return
        policy = self.alg.get_policy()
        action_scale = getattr(policy, "contact_residual_action_scale", None)
        axial_scale = getattr(policy, "contact_axial_action_scale", None)
        if action_scale is None or axial_scale is None:
            raise RuntimeError(
                "Sim2Real contact residual config requires action scale buffers"
            )
        configured_action_scale = torch.as_tensor(
            residual["action_scale"],
            device=action_scale.device,
            dtype=action_scale.dtype,
        )
        if configured_action_scale.shape != action_scale.shape:
            raise ValueError("Configured contact residual action scale shape changed")
        configured_axial_scale = torch.zeros_like(axial_scale)
        axial_enabled = bool(residual.get("axial_branch_enabled", False))
        if axial_enabled:
            configured_axial_scale[2] = float(
                residual.get("axial_branch_action_scale", 2.0)
            )
        with torch.no_grad():
            action_scale.copy_(configured_action_scale)
            axial_scale.copy_(configured_axial_scale)
        policy.contact_axial_branch_enabled = axial_enabled

    def _sync_sim2real_auxiliary_learning_rates(self) -> None:
        """Keep configured adapter rates authoritative after checkpoint resume.

        PyTorch optimizer state dictionaries include each parameter group's
        learning rate.  Restoring them without this resynchronization silently
        ignores an explicitly configured residual or axial rate, which makes a
        resumed Sim2Real screening run indistinguishable from the old run.
        """
        environment = self.forcebench_config.get("environment", {})
        if environment.get("task_id") != "sim2real_insert":
            return
        residual = self.forcebench_config.get("training", {}).get(
            "contact_residual", {}
        )
        if not bool(residual.get("enabled", False)):
            return
        for optimizer_name, config_key in (
            ("contact_residual_optimizer", "learning_rate"),
            ("contact_axial_branch_optimizer", "axial_branch_learning_rate"),
        ):
            optimizer = getattr(self.alg, optimizer_name, None)
            configured_rate = residual.get(config_key)
            if optimizer is None or configured_rate is None:
                continue
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = float(configured_rate)

    def _reset_sim2real_warm_start_progress(self) -> None:
        """Freeze a fresh or transferred actor until contact search starts."""
        environment = self.forcebench_config.get("environment", {})
        if environment.get("task_id") != "sim2real_insert":
            return
        # MJLab's base runner restores env_state even when iteration loading is
        # disabled. A warm start is a new run, so retaining that clock would
        # silently skip the hole-pose and sensor curricula.
        self.env.unwrapped.common_step_counter = 0
        exploration = environment["sim2real"]["exploration"]
        initial_std = float(exploration["initial_action_std"])
        policy = self.alg.get_policy()
        log_std = policy.distribution.log_std_param
        with torch.no_grad():
            log_std.fill_(math.log(initial_std))
        self.alg.optimizer.state.pop(log_std, None)
        freeze_nominal = getattr(policy, "freeze_nominal_actor", None)
        if freeze_nominal is None:
            for parameter in policy.parameters():
                parameter.requires_grad_(False)
        else:
            freeze_nominal(residual_trainable=False)
        self._sim2real_warm_start_actor_frozen = True
        initial_learning_rate = float(exploration["initial_learning_rate"])
        # A frozen actor reports zero KL. Leaving the adaptive scheduler active
        # would repeatedly raise the critic learning rate for the wrong reason.
        self.alg.schedule = "fixed"
        self.alg.learning_rate = initial_learning_rate
        for parameter_group in self.alg.optimizer.param_groups:
            parameter_group["lr"] = initial_learning_rate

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
        self._sync_sim2real_actor_normalization()
        environment = self.forcebench_config.get("environment", {})
        if environment.get("task_id") == "sim2real_insert":
            # ``resume_transition`` already represents all samples completed by
            # the checkpoint. RSL-RL also restores ``common_step_counter`` from
            # ``infos.env_state``; retaining both clocks double-counts the
            # pre-resume samples and advances every Sim2Real curriculum boundary
            # early. Keep the explicit checkpoint offset and restart only the
            # per-process environment clock. Legacy tasks retain their original
            # restore behavior.
            self.env.unwrapped.common_step_counter = 0
        self.current_learning_iteration += 1
        self._sync_sim2real_contact_action_scales()
        self._sync_sim2real_auxiliary_learning_rates()
        self._reset_sim2real_resume_tilt_output()
        return infos

    def _reset_sim2real_resume_tilt_output(self) -> None:
        """Make newly enabled roll/pitch residual rows start as an exact no-op."""
        run = self.forcebench_config.get("run", {})
        if not bool(run.get("resume_reset_contact_residual_tilt_output", False)):
            return
        policy = self.alg.get_policy()
        reset_output = getattr(
            policy, "reset_contact_residual_tilt_output", None
        )
        if reset_output is None:
            raise RuntimeError(
                "Configured tilt-output reset requires a compatible Sim2Real actor"
            )
        parameters = reset_output()
        optimizer = getattr(self.alg, "contact_residual_optimizer", None)
        if optimizer is None:
            raise RuntimeError(
                "Configured tilt-output reset requires the contact residual optimizer"
            )
        # Adam keeps full-tensor moments. Clear just the two reset rows so x/y
        # history and the recurrent feature extractor remain continuous.
        for parameter in parameters:
            for value in optimizer.state.get(parameter, {}).values():
                if not torch.is_tensor(value) or value.shape != parameter.shape:
                    continue
                value[3:5].zero_()

    def _log_raw_environment_rewards(self) -> None:
        process_env_step = self.logger.process_env_step
        log_iteration = self.logger.log
        component_keys = getattr(
            self, "_reward_component_keys", REWARD_COMPONENT_KEYS
        )
        diagnostic_keys = getattr(
            self, "_diagnostic_metric_keys", DIAGNOSTIC_METRIC_KEYS
        )

        def process_raw_reward(rewards, dones, extras, intrinsic_rewards=None):
            step_metrics = extras.get(FORCEBENCH_STEP_METRICS_KEY, {})
            if step_metrics:
                values = torch.stack(
                    [step_metrics[key].detach() for key in component_keys]
                )
                self._rollout_metric_sums += values.to(torch.float64).sum(dim=1)
                self._rollout_metric_count += int(values.shape[1])
            diagnostic_metrics = extras.get(FORCEBENCH_DIAGNOSTIC_METRICS_KEY, {})
            if diagnostic_metrics:
                self._diagnostic_metric_sums += torch.stack(
                    [
                        diagnostic_metrics.get(
                            key,
                            torch.zeros((), device=self.device),
                        )
                        .detach()
                        .to(device=self.device, dtype=torch.float64)
                        for key in diagnostic_keys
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
                synchronized_resets = (
                    getattr(self, "forcebench_config", {})
                    .get("environment", {})
                    .get(
                        "reset_mode", "synchronized"
                    )
                    != "independent"
                )
                # Synchronized emergency resets censor healthy peers. With
                # independent resets every done world is a genuine completed
                # episode, even if another world was invalid on the same step.
                record_selector = torch.ones_like(terminal_invalid)
                if synchronized_resets and bool(torch.any(terminal_invalid)):
                    record_selector = terminal_invalid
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
                    diagnostic_keys,
                    self._diagnostic_metric_sums,
                    strict=True,
                )
            }
            if self.logger.writer is not None and count > 0.0:
                self.logger.ep_extras.append(
                    {
                        **{
                            f"ForceBench_Rollout/{key}": totals[index] / count
                            for index, key in enumerate(component_keys)
                        },
                        **{
                            f"ForceBench_Rollout/{key}": value.clone()
                            for key, value in zip(
                                diagnostic_keys,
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
        metadata = {
            "task": "Mjlab-Manipulation-SingleArmInsert-Panda",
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
        if state is not None:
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
        self._install_sim2real_exploration_transition()
        super().learn(
            num_learning_iterations=remaining,
            init_at_random_ep_len=init_at_random_ep_len,
        )

    def _install_sim2real_exploration_transition(self) -> None:
        """Apply the one-off search and deterministic-mean consolidation stages."""
        environment = self.forcebench_config.get("environment", {})
        if environment.get("task_id") != "sim2real_insert":
            return
        sim2real = environment["sim2real"]
        if bool(
            sim2real.get("reward", {}).get("direct_tacinsert_mode", False)
        ):
            # Direct PPO keeps one optimizer/exploration regime throughout
            # the DR curriculum, matching TacInsert.  DR levels still advance
            # in the environment; only the old adapter-era optimizer resets
            # and observation-normalizer freeze are bypassed.
            base_learning_rate = float(
                sim2real["exploration"]["initial_learning_rate"]
            )
            # A warm start temporarily freezes the transferred actor while
            # resetting checkpoint progress.  The adapter-era schedule below
            # used to release that freeze at its DR boundary, but direct PPO
            # returns before reaching it.  Direct-policy transfers must be
            # trainable immediately; otherwise only the critic changes and KL
            # remains identically zero for the whole continuation.
            if bool(
                self.forcebench_config.get("run", {}).get(
                    "warm_start_checkpoint"
                )
            ):
                policy = self.alg.get_policy()
                for parameter in policy.parameters():
                    parameter.requires_grad_(True)
                    self.alg.optimizer.state.pop(parameter, None)
                self._sim2real_warm_start_actor_frozen = False
                for parameter_group in self.alg.optimizer.param_groups:
                    parameter_group["lr"] = base_learning_rate
                self.alg.learning_rate = base_learning_rate
                self.alg.schedule = "adaptive"
            self.alg.forcebench_min_learning_rate = base_learning_rate / 10.0
            self.alg.forcebench_max_learning_rate = base_learning_rate
            run = self.forcebench_config.get("run", {})
            explicit_overrides = {
                key: run.get(key)
                for key in (
                    "resume_learning_rate_override",
                    "resume_action_std_override",
                )
                if run.get(key) is not None
            }
            if explicit_overrides:
                runtime = (
                    self.env.unwrapped.forcebench_state.sim2real_cfg.get(
                        "_runtime", {}
                    )
                )
                if int(runtime.get("resume_transition", 0)) <= 0:
                    raise ValueError(
                        "Explicit resume optimizer/exploration overrides require a "
                        "resume checkpoint"
                    )
            learning_rate = explicit_overrides.get(
                "resume_learning_rate_override"
            )
            if learning_rate is not None:
                learning_rate = float(learning_rate)
                if not math.isfinite(learning_rate) or learning_rate <= 0.0:
                    raise ValueError(
                        "run.resume_learning_rate_override must be finite and "
                        "positive"
                    )
                self.alg.learning_rate = learning_rate
                for parameter_group in self.alg.optimizer.param_groups:
                    parameter_group["lr"] = learning_rate
                self.alg.forcebench_min_learning_rate = learning_rate / 10.0
                self.alg.forcebench_max_learning_rate = learning_rate * 50.0
                self.alg.schedule = "fixed"
                if self.gpu_global_rank == 0:
                    console.print(
                        "[ForceBench/MJLab] direct PPO resume optimizer "
                        "retuned without resetting state; fixed learning rate "
                        f"set to {learning_rate:.2e}",
                        style="info",
                    )
            action_std = explicit_overrides.get("resume_action_std_override")
            if action_std is not None:
                policy = self.alg.get_policy()
                log_std = policy.distribution.log_std_param
                target_std = torch.as_tensor(
                    action_std, device=self.device, dtype=torch.float32
                )
                if target_std.shape != log_std.shape or not bool(
                    torch.isfinite(target_std).all() and (target_std > 0.0).all()
                ):
                    raise ValueError(
                        "run.resume_action_std_override must contain six finite "
                        "positive values"
                    )
                with torch.no_grad():
                    log_std.copy_(torch.log(target_std))
                self.alg.optimizer.state.pop(log_std, None)
                if self.gpu_global_rank == 0:
                    std_message = ", ".join(
                        f"{value:.3f}" for value in target_std.tolist()
                    )
                    console.print(
                        "[ForceBench/MJLab] direct PPO resume exploration "
                        f"retuned; action std set to [{std_message}]",
                        style="info",
                    )
            return
        exploration = sim2real["exploration"]
        additive_std = torch.as_tensor(
            exploration["additive_stage_action_std"],
            device=self.device,
            dtype=torch.float32,
        )
        additive_learning_rate = float(
            exploration["additive_stage_learning_rate"]
        )
        additive_std_ramp_steps_value = exploration.get(
            "additive_stage_action_std_ramp_steps"
        )
        additive_std_ramp_steps = (
            int(additive_std_ramp_steps_value)
            if additive_std_ramp_steps_value is not None
            else None
        )
        initial_std = torch.full_like(
            additive_std, float(exploration.get("initial_action_std", 0.05))
        )
        target_mean_z = exploration.get("additive_stage_action_mean_z")
        if target_mean_z is not None:
            target_mean_z = float(target_mean_z)
        additive_boundary = int(
            sim2real["curriculum"]["transition_boundaries"][0]
        )
        consolidation_boundary_value = exploration.get(
            "consolidation_transition"
        )
        consolidation_std_value = exploration.get("consolidation_action_std")
        consolidation_learning_rate_value = exploration.get(
            "consolidation_learning_rate"
        )
        has_consolidation = consolidation_boundary_value is not None
        consolidation_boundary = (
            int(consolidation_boundary_value) if has_consolidation else None
        )
        consolidation_std = (
            torch.as_tensor(
                consolidation_std_value,
                device=self.device,
                dtype=torch.float32,
            )
            if has_consolidation
            else None
        )
        consolidation_learning_rate = (
            float(consolidation_learning_rate_value)
            if has_consolidation
            else None
        )
        state = self.env.unwrapped.forcebench_state
        runtime = state.sim2real_cfg.get("_runtime", {})
        resume_transition = int(runtime.get("resume_transition", 0))
        resume_exploration_migration = bool(
            runtime.get("resume_exploration_migration", False)
        )
        is_warm_start = bool(
            self.forcebench_config.get("run", {}).get("warm_start_checkpoint")
        )
        transitions_per_step = int(
            runtime.get("transitions_per_step", self.env.num_envs)
        )
        additive_transitioned = False
        consolidation_transitioned = False
        additive_ramp_completed = (
            additive_std_ramp_steps is None
            or resume_transition
            >= additive_boundary + additive_std_ramp_steps
        )
        original_act = self.alg.act

        def additive_std_at(transitions: int) -> torch.Tensor:
            if additive_std_ramp_steps is None:
                return additive_std
            alpha = min(
                1.0,
                max(
                    0.0,
                    (transitions - additive_boundary)
                    / float(additive_std_ramp_steps),
                ),
            )
            return torch.exp(
                torch.log(initial_std)
                + alpha * (torch.log(additive_std) - torch.log(initial_std))
            )

        def configure_adaptive_scheduler(base_learning_rate: float) -> None:
            self.alg.forcebench_min_learning_rate = base_learning_rate / 10.0
            self.alg.forcebench_max_learning_rate = base_learning_rate * 50.0
            self.alg.schedule = (
                "adaptive"
                if bool(
                    exploration.get(
                        "adaptive_learning_rate_enabled", True
                    )
                )
                else "fixed"
            )

        def unfreeze_warm_start_actor(*, reset_optimizer_state: bool) -> None:
            """Enable learning after a warm start has crossed the DR boundary."""
            if not getattr(self, "_sim2real_warm_start_actor_frozen", False):
                return
            policy = self.alg.get_policy()
            freeze_nominal = getattr(policy, "freeze_nominal_actor", None)
            if freeze_nominal is None:
                for parameter in policy.parameters():
                    parameter.requires_grad_(True)
                    if reset_optimizer_state:
                        self.alg.optimizer.state.pop(parameter, None)
            else:
                residual_mode = str(
                    self.forcebench_config.get("training", {})
                    .get("contact_residual", {})
                    .get("optimizer_mode", "joint")
                )
                if residual_mode == "teacher_only":
                    # Teacher-only transfer preserves the validated nominal
                    # actor and releases just the tactile adapter.
                    freeze_nominal(residual_trainable=True)
                else:
                    # Joint Sim2Real continuation must let PPO update the
                    # nominal recurrent actor from return.  Residual parameters
                    # remain isolated in their dedicated optimizer.
                    for parameter in policy.parameters():
                        parameter.requires_grad_(True)
                        if reset_optimizer_state:
                            self.alg.optimizer.state.pop(parameter, None)
            self._sim2real_warm_start_actor_frozen = False

        def freeze_actor_observation_normalization() -> None:
            """Keep deployable actor features checkpoint-stationary after 5M."""
            # The contact gate and analytic wrench guidance reconstruct
            # physical 25D fields from normalized actor observations. Freezing
            # only actor statistics keeps rollout and PPO replay transforms
            # identical; critic and reward normalization continue adapting.
            freeze_group = getattr(self.env, "freeze_observation_group", None)
            if freeze_group is None and hasattr(self.env, "obs_rms"):
                raise RuntimeError(
                    "Sim2Real additive DR requires group-wise observation "
                    "normalization freezing"
                )
            if freeze_group is not None:
                freeze_group("actor")
                ForceBenchOnPolicyRunner._sync_sim2real_actor_normalization(self)

        def apply_transition(
            *,
            label: str,
            target_std: torch.Tensor,
            target_learning_rate: float,
            reset_mean_z: float | None = None,
        ) -> None:
            policy = self.alg.get_policy()
            if label == "additive DR started":
                freeze_actor_observation_normalization()
            unfreeze_warm_start_actor(reset_optimizer_state=True)
            log_std = policy.distribution.log_std_param
            if target_std.shape != log_std.shape:
                raise ValueError(
                    "Sim2Real additive-stage action std must match the 6D action"
                )
            with torch.no_grad():
                log_std.copy_(torch.log(target_std))
            self.alg.optimizer.state.pop(log_std, None)
            self.alg.learning_rate = target_learning_rate
            # The repository-wide 1e-5--3e-4 bounds target legacy tasks. Tight
            # contact needs a safe sub-1e-5 boundary update and must never jump
            # upward when a high-KL batch asks the scheduler to reduce its LR.
            configure_adaptive_scheduler(target_learning_rate)
            for parameter_group in self.alg.optimizer.param_groups:
                parameter_group["lr"] = target_learning_rate
            if reset_mean_z is not None:
                output_layer = [
                    module
                    for module in policy.mlp
                    if isinstance(module, torch.nn.Linear)
                ][-1]
                with torch.no_grad():
                    output_layer.bias[2] = reset_mean_z
                self.alg.optimizer.state.pop(output_layer.bias, None)
            if self.gpu_global_rank == 0:
                mean_message = (
                    f", z mean reset to {reset_mean_z:.3f}"
                    if reset_mean_z is not None
                    else ""
                )
                std_message = ", ".join(f"{value:.3f}" for value in target_std)
                console.print(
                    f"[ForceBench/MJLab] {label}; "
                    f"action std reset to [{std_message}], "
                    f"learning rate set to {target_learning_rate:.2e}"
                    f"{mean_message}",
                    style="info",
                )

        def preserve_optimizer(base_learning_rate: float) -> None:
            # A post-boundary warm start preserves exploration and optimizer
            # state, but it must still release the actor freeze installed by
            # _reset_sim2real_warm_start_progress(). Without this, a run can
            # report teacher loss for millions of steps while updating no
            # actor parameters at all.
            freeze_actor_observation_normalization()
            unfreeze_warm_start_actor(reset_optimizer_state=False)
            learning_rates = {
                float(group["lr"])
                for group in self.alg.optimizer.param_groups
            }
            if len(learning_rates) != 1:
                raise ValueError(
                    "Sim2Real resume requires one shared optimizer learning rate"
                )
            self.alg.learning_rate = learning_rates.pop()
            configure_adaptive_scheduler(base_learning_rate)

        def retune_optimizer(target_learning_rate: float) -> None:
            if not math.isfinite(target_learning_rate) or target_learning_rate <= 0.0:
                raise ValueError(
                    "run.resume_learning_rate_override must be finite and positive"
                )
            self.alg.learning_rate = target_learning_rate
            for parameter_group in self.alg.optimizer.param_groups:
                parameter_group["lr"] = target_learning_rate
            configure_adaptive_scheduler(target_learning_rate)
            # An explicit resume override is a diagnosed stabilization action,
            # not a new adaptive-scheduler seed. Keep the requested rate fixed.
            self.alg.schedule = "fixed"
            if self.gpu_global_rank == 0:
                console.print(
                    "[ForceBench/MJLab] resume optimizer retuned without "
                    "resetting state; fixed learning rate set to "
                    f"{target_learning_rate:.2e}",
                    style="info",
                )

        def retune_action_mean_z(target_mean_z: float) -> None:
            if not math.isfinite(target_mean_z) or not -1.0 <= target_mean_z <= 0.0:
                raise ValueError(
                    "run.resume_action_mean_z_override must be finite and in [-1, 0]"
                )
            policy = self.alg.get_policy()
            output_layer = [
                module
                for module in policy.mlp
                if isinstance(module, torch.nn.Linear)
            ][-1]
            with torch.no_grad():
                output_layer.bias[2] = target_mean_z
            # Preserve all learned weights and recurrent state, but discard the
            # stale optimizer moment for the deliberately recalibrated bias.
            self.alg.optimizer.state.pop(output_layer.bias, None)
            if self.gpu_global_rank == 0:
                console.print(
                    "[ForceBench/MJLab] resume axial action recalibrated; "
                    f"z output bias set to {target_mean_z:.3f}",
                    style="info",
                )

        def retune_action_mean_xy(target_values: object) -> None:
            target_xy = torch.as_tensor(
                target_values, device=self.device, dtype=torch.float32
            )
            if target_xy.shape != (2,) or not bool(
                torch.isfinite(target_xy).all()
                and (target_xy >= -1.0).all()
                and (target_xy <= 1.0).all()
            ):
                raise ValueError(
                    "run.resume_action_mean_xy_override must contain two finite "
                    "values in [-1, 1]"
                )
            policy = self.alg.get_policy()
            output_layer = [
                module
                for module in policy.mlp
                if isinstance(module, torch.nn.Linear)
            ][-1]
            with torch.no_grad():
                output_layer.bias[:2] = target_xy
            # Preserve every learned recurrent/output weight. Only the stale
            # optimizer moment for the deliberately changed bias is removed.
            self.alg.optimizer.state.pop(output_layer.bias, None)
            if self.gpu_global_rank == 0:
                console.print(
                    "[ForceBench/MJLab] resume planar search symmetry broken; "
                    f"xy output bias set to [{target_xy[0]:.3f}, "
                    f"{target_xy[1]:.3f}]",
                    style="info",
                )

        def retune_action_std(target_values: object) -> None:
            target_std = torch.as_tensor(
                target_values, device=self.device, dtype=torch.float32
            )
            policy = self.alg.get_policy()
            log_std = policy.distribution.log_std_param
            if target_std.shape != log_std.shape or not bool(
                torch.isfinite(target_std).all() and (target_std > 0.0).all()
            ):
                raise ValueError(
                    "run.resume_action_std_override must contain six finite "
                    "positive values"
                )
            with torch.no_grad():
                log_std.copy_(torch.log(target_std))
            self.alg.optimizer.state.pop(log_std, None)
            if self.gpu_global_rank == 0:
                std_message = ", ".join(
                    f"{value:.3f}" for value in target_std.tolist()
                )
                console.print(
                    "[ForceBench/MJLab] resume exploration retuned; "
                    f"action std set to [{std_message}]",
                    style="info",
                )

        # A strict post-boundary resume preserves the learned distribution and
        # optimizer LR. A compatibility migration at/after consolidation resets
        # only the global log-std and learning rate; the actor/critic, optimizer
        # moments and normalization statistics remain checkpoint-continuous.
        if (
            has_consolidation
            and consolidation_boundary is not None
            and resume_transition >= consolidation_boundary
        ):
            if resume_exploration_migration or is_warm_start:
                assert consolidation_std is not None
                assert consolidation_learning_rate is not None
                apply_transition(
                    label="deterministic-mean consolidation started",
                    target_std=consolidation_std,
                    target_learning_rate=consolidation_learning_rate,
                )
            else:
                assert consolidation_learning_rate is not None
                preserve_optimizer(consolidation_learning_rate)
            additive_transitioned = True
            consolidation_transitioned = True
        elif resume_transition >= additive_boundary:
            if resume_exploration_migration or is_warm_start:
                apply_transition(
                    label="additive DR started",
                    target_std=additive_std_at(resume_transition),
                    target_learning_rate=additive_learning_rate,
                    reset_mean_z=target_mean_z,
                )
            else:
                preserve_optimizer(additive_learning_rate)
            additive_transitioned = True

        resume_learning_rate_override = self.forcebench_config.get("run", {}).get(
            "resume_learning_rate_override"
        )
        if resume_learning_rate_override is not None:
            if resume_transition <= 0:
                raise ValueError(
                    "run.resume_learning_rate_override requires a resume checkpoint"
                )
            retune_optimizer(float(resume_learning_rate_override))

        resume_action_mean_z_override = self.forcebench_config.get("run", {}).get(
            "resume_action_mean_z_override"
        )
        if resume_action_mean_z_override is not None:
            if resume_transition <= 0:
                raise ValueError(
                    "run.resume_action_mean_z_override requires a resume checkpoint"
                )
            retune_action_mean_z(float(resume_action_mean_z_override))

        resume_action_mean_xy_override = self.forcebench_config.get("run", {}).get(
            "resume_action_mean_xy_override"
        )
        if resume_action_mean_xy_override is not None:
            if resume_transition <= 0:
                raise ValueError(
                    "run.resume_action_mean_xy_override requires a resume checkpoint"
                )
            retune_action_mean_xy(resume_action_mean_xy_override)

        resume_action_std_override = self.forcebench_config.get("run", {}).get(
            "resume_action_std_override"
        )
        if resume_action_std_override is not None:
            if resume_transition <= 0:
                raise ValueError(
                    "run.resume_action_std_override requires a resume checkpoint"
                )
            retune_action_std(resume_action_std_override)

        def reapply_resume_overrides() -> None:
            """Keep explicit stabilization overrides authoritative at boundaries."""
            if resume_learning_rate_override is not None:
                retune_optimizer(float(resume_learning_rate_override))
            if resume_action_mean_z_override is not None:
                retune_action_mean_z(float(resume_action_mean_z_override))
            if resume_action_mean_xy_override is not None:
                retune_action_mean_xy(resume_action_mean_xy_override)
            if resume_action_std_override is not None:
                retune_action_std(resume_action_std_override)

        def act_with_curriculum(observations):
            nonlocal additive_ramp_completed
            nonlocal additive_transitioned, consolidation_transitioned
            transitions = resume_transition + (
                int(state.env.common_step_counter) * transitions_per_step
            )
            ForceBenchOnPolicyRunner._sync_sim2real_actor_normalization(self)
            if (
                not additive_transitioned
                and transitions >= additive_boundary
            ):
                apply_transition(
                    label="additive DR started",
                    target_std=additive_std_at(transitions),
                    target_learning_rate=additive_learning_rate,
                    reset_mean_z=target_mean_z,
                )
                reapply_resume_overrides()
                additive_transitioned = True
            if (
                additive_transitioned
                and additive_std_ramp_steps is not None
                and not additive_ramp_completed
                and not consolidation_transitioned
            ):
                policy = self.alg.get_policy()
                log_std = policy.distribution.log_std_param
                with torch.no_grad():
                    log_std.copy_(torch.log(additive_std_at(transitions)))
                self.alg.optimizer.state.pop(log_std, None)
                additive_ramp_completed = (
                    transitions
                    >= additive_boundary + additive_std_ramp_steps
                )
            if (
                has_consolidation
                and not consolidation_transitioned
                and consolidation_boundary is not None
                and transitions >= consolidation_boundary
            ):
                assert consolidation_std is not None
                assert consolidation_learning_rate is not None
                apply_transition(
                    label="deterministic-mean consolidation started",
                    target_std=consolidation_std,
                    target_learning_rate=consolidation_learning_rate,
                )
                reapply_resume_overrides()
                consolidation_transitioned = True
            return original_act(observations)

        self.alg.act = act_with_curriculum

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
        # Rank-zero evaluation is synchronous while the remaining DDP ranks
        # wait at the next collective.  Rendering five full-length videos can
        # push that wait past NCCL's watchdog timeout, so multi-GPU runs defer
        # videos to the post-training/model-selection pass.
        if self._should_run_training_video():
            self._run_video(checkpoint=checkpoint, iteration=iteration)
        elif bool(self.forcebench_config["video"]["enabled"]):
            console.print(
                "[VIDEO]   deferred for multi-GPU training; render the selected "
                "checkpoint after training",
                style="warning",
            )

    def _should_run_training_video(self) -> bool:
        return (
            bool(self.forcebench_config["video"]["enabled"])
            and self.gpu_world_size == 1
        )

    def _should_evaluate(self, iteration: int) -> bool:
        config = self.forcebench_config["evaluation"]
        if not bool(config["enabled"]):
            return False
        rollout = self._global_step(1)
        save_interval = int(self.cfg["save_interval"])

        def checkpoint_index(step: int) -> int:
            ideal_index = float(step) / float(rollout) - 1.0
            return max(0, round(ideal_index / save_interval) * save_interval)

        target_steps = self.training_plan.get("target_timesteps")
        if target_steps is None:
            target_steps = self.forcebench_config["training"]["total_timesteps"]
        target_steps = int(target_steps)
        explicit_targets = config.get("milestone_timesteps")
        if explicit_targets is not None:
            # save() handles the final checkpoint independently.  Keeping the
            # final target in product configuration makes the complete schedule
            # explicit while excluding it here avoids rounding past the final
            # learning iteration.
            targets = [
                int(step)
                for step in explicit_targets
                if int(step) < target_steps
            ]
        else:
            evaluations = int(config["evaluations_per_training"])
            # save() always evaluates the final checkpoint.  Schedule the
            # preceding N-1 events at equal fractions of the requested budget.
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
            "--episodes",
            str(VIDEO_EPISODES),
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
            *(
                f"{name}_mean"
                for name in getattr(
                    self, "_reward_component_keys", REWARD_COMPONENT_KEYS
                )
            ),
        ):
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
