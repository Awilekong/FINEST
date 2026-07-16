from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from mjlab.rl import MjlabOnPolicyRunner

from dexjoco.training.mjlab.config import (
    MAX_ITERATIONS,
    config_fingerprint,
)
from dexjoco.training.mjlab.normalization import Sb3VecNormalizeWrapper


class _AcceptanceReached(Exception):
    pass


class ForceBenchOnPolicyRunner(MjlabOnPolicyRunner):
    """Stock RSL-RL runner with rank-zero evaluation and video hooks."""

    def __init__(
        self,
        env,
        train_cfg: dict[str, Any],
        log_dir: str | None = None,
        device: str = "cpu",
    ) -> None:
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
        self._accepted = False
        self._evaluated_checkpoints: set[Path] = set()
        self._protect_logger_rng()
        self._log_raw_environment_rewards()
        self._protect_distributed_acceptance_stop()
        if self.gpu_global_rank == 0 and self._run_dir is not None:
            self._initialize_run_metadata()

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

        def process_raw_reward(rewards, dones, extras, intrinsic_rewards=None):
            raw_rewards = extras.get(Sb3VecNormalizeWrapper.RAW_REWARDS_KEY, rewards)
            process_env_step(raw_rewards, dones, extras, intrinsic_rewards)

        self.logger.process_env_step = process_raw_reward

    def _protect_logger_rng(self) -> None:
        initialize = self.logger.init_logging_writer

        def stable_initialize() -> None:
            python_state = random.getstate()
            numpy_state = np.random.get_state()
            torch_state = torch.random.get_rng_state()
            cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
            initialize()
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_state)
            if cuda_states:
                torch.cuda.set_rng_state_all(cuda_states)

        self.logger.init_logging_writer = stable_initialize

    def _protect_distributed_acceptance_stop(self) -> None:
        """Let every rank leave together after rank zero publishes acceptance."""
        if self.gpu_world_size <= 1 or self._run_dir is None:
            return
        log_iteration = self.logger.log
        acceptance_path = self._run_dir / "acceptance.json"

        def synchronized_log(*args, **kwargs) -> None:
            log_iteration(*args, **kwargs)
            if acceptance_path.is_file():
                raise _AcceptanceReached

        self.logger.log = synchronized_log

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
            "world_size": self.gpu_world_size,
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
            "num_learning_epochs": int(
                self.cfg["algorithm"]["num_learning_epochs"]
            ),
            "optimizer_steps_per_iteration": int(
                self.cfg["algorithm"]["num_mini_batches"]
                * self.cfg["algorithm"]["num_learning_epochs"]
            ),
            "config_fingerprint": fingerprint,
        }
        if metadata_path.is_file():
            previous = json.loads(metadata_path.read_text(encoding="utf-8"))
            if previous.get("config_fingerprint") != fingerprint:
                raise ValueError(
                    "Cannot resume MJLab training after changing the task, agent, "
                    "environment count, or GPU world size"
                )
        else:
            metadata_path.write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        del num_learning_iterations
        remaining = max(0, self._target_iterations - self.current_learning_iteration)
        if remaining == 0:
            return
        try:
            super().learn(
                num_learning_iterations=remaining,
                init_at_random_ep_len=init_at_random_ep_len,
            )
        except _AcceptanceReached:
            if self.logger.writer is not None:
                self.logger.stop_logging_writer()
            print(
                "[ForceBench/MJLab] acceptance target reached; training stopped cleanly",
                flush=True,
            )

    def save(self, path: str, infos: dict | None = None) -> None:
        infos = dict(infos or {})
        infos["vecnormalize"] = self.env.normalization_state_dict()
        super().save(path, infos)
        if self.gpu_global_rank != 0 or self._run_dir is None:
            return
        if not bool(self.forcebench_config["evaluation"]["enabled"]):
            return
        checkpoint = Path(path).resolve()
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
        screening_dir = self._run_dir / "gpu_eval" / f"iteration_{iteration:05d}"
        summary = self._run_evaluator(
            checkpoint=checkpoint,
            output_dir=screening_dir,
            episodes=int(self.forcebench_config["evaluation"]["screening_episodes"]),
        )
        global_step = self._global_step(iteration)
        summary["iteration"] = iteration
        summary["global_step"] = global_step
        self._log_evaluation(summary, iteration)
        promoted = self._promote_best(checkpoint, screening_dir / "summary.json", summary)
        if promoted and bool(self.forcebench_config["video"]["enabled"]):
            self._run_video(checkpoint=checkpoint, iteration=iteration)
        trigger = float(self.forcebench_config["evaluation"]["acceptance_trigger"])
        if float(summary["success_rate"]) >= trigger:
            acceptance_dir = self._run_dir / "acceptance" / f"iteration_{iteration:05d}"
            acceptance = self._run_evaluator(
                checkpoint=checkpoint,
                output_dir=acceptance_dir,
                episodes=int(
                    self.forcebench_config["evaluation"]["acceptance_episodes"]
                ),
            )
            acceptance["iteration"] = iteration
            acceptance["global_step"] = global_step
            if self._passes_acceptance(acceptance):
                self._promote_accepted(checkpoint, acceptance_dir / "summary.json", acceptance)
                self._accepted = True
                if self.gpu_world_size == 1:
                    raise _AcceptanceReached

    def _should_evaluate(self, iteration: int) -> bool:
        config = self.forcebench_config["evaluation"]
        if not bool(config["enabled"]):
            return False
        rollout = self._global_step(1)
        save_interval = int(self.cfg["save_interval"])

        def checkpoint_index(step: int) -> int:
            ideal_index = float(step) / float(rollout) - 1.0
            return max(0, round(ideal_index / save_interval) * save_interval)

        targets = [int(step) for step in config["milestone_steps"]]
        periodic = int(config["periodic_interval_steps"])
        next_step = ((targets[-1] // periodic) + 1) * periodic
        max_step = self._global_step(self._target_iterations)
        targets.extend(range(next_step, max_step + periodic, periodic))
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
    ) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        log_path = output_dir / f"{label}.log"
        start = time.perf_counter()
        with log_path.open("w", encoding="utf-8", buffering=1) as stream:
            result = subprocess.run(
                command,
                cwd=Path(__file__).resolve().parents[4],
                env=self._tool_environment(device),
                stdout=stream,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        if result.returncode != 0:
            tail = "\n".join(
                log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
            )
            raise RuntimeError(f"{label} failed: {log_path}\n{tail}")
        print(
            f"[{label}] elapsed_sec={time.perf_counter() - start:.2f} output={output_dir}",
            flush=True,
        )

    def _run_evaluator(
        self,
        *,
        checkpoint: Path,
        output_dir: Path,
        episodes: int,
    ) -> dict[str, Any]:
        assert self._run_dir is not None
        config = self.forcebench_config["evaluation"]
        num_envs = min(int(config["num_envs"]), int(episodes))
        for attempt in range(2):
            command = [
                sys.executable,
                "scripts/eval_single_arm_insert_mjlab.py",
                f"evaluation.run_dir={self._run_dir}",
                f"evaluation.checkpoint={checkpoint}",
                f"evaluation.output_dir={output_dir}",
                f"evaluation.episodes={episodes}",
                f"evaluation.num_envs={num_envs}",
                f"evaluation.max_steps={int(config['max_steps'])}",
                f"evaluation.seed={int(config['seed'])}",
                f"evaluation.device={config['device']}",
                f"hydra.run.dir={output_dir / 'hydra'}",
            ]
            try:
                self._run_tool(
                    label="gpu-eval",
                    command=command,
                    output_dir=output_dir,
                    device=str(config["device"]),
                )
                return json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
            except RuntimeError:
                if attempt == 1:
                    raise
                num_envs = max(1, num_envs // 2)
        raise AssertionError("unreachable")

    def _run_video(self, *, checkpoint: Path, iteration: int) -> None:
        assert self._run_dir is not None
        config = self.forcebench_config["video"]
        output_dir = self._run_dir / "gpu_videos" / f"iteration_{iteration:05d}"
        cameras = ",".join(str(camera) for camera in config["cameras"])
        command = [
            sys.executable,
            "scripts/render_single_arm_insert_mjlab.py",
            f"video.run_dir={self._run_dir}",
            f"video.checkpoint={checkpoint}",
            f"video.output_dir={output_dir}",
            f"video.episodes={int(config['episodes'])}",
            f"video.max_steps={int(config['max_steps'])}",
            f"video.cameras=[{cameras}]",
            f"video.seed={int(config['seed']) + iteration}",
            f"video.device={config['device']}",
            f"video.width={int(config['width'])}",
            f"video.height={int(config['height'])}",
            f"hydra.run.dir={output_dir / 'hydra'}",
        ]
        try:
            self._run_tool(
                label="gpu-video",
                command=command,
                output_dir=output_dir,
                device=str(config["device"]),
            )
        except RuntimeError as exc:
            print(f"[gpu-video] non-fatal failure: {exc}", flush=True)

    def _log_evaluation(self, summary: dict[str, Any], iteration: int) -> None:
        writer = self.logger.writer
        if writer is None:
            return
        for key in (
            "success_rate",
            "mean_episode_return",
            "invalid_physics_rate",
            "completed_rate",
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
        score = (float(summary["success_rate"]), float(summary["mean_episode_return"]))
        if metadata_path.is_file():
            previous = json.loads(metadata_path.read_text(encoding="utf-8"))
            previous_score = (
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
        self._atomic_link(self._run_dir / "best_model.pt", checkpoint)
        self._atomic_json(metadata_path, payload)
        return True

    def _passes_acceptance(self, summary: dict[str, Any]) -> bool:
        config = self.forcebench_config["evaluation"]
        if float(summary["success_rate"]) < float(config["acceptance_success_rate"]):
            return False
        if float(summary["completed_rate"]) != 1.0:
            return False
        return not bool(config["require_zero_invalid"]) or int(
            summary["invalid_physics_episodes"]
        ) == 0

    def _promote_accepted(
        self,
        checkpoint: Path,
        summary_path: Path,
        summary: dict[str, Any],
    ) -> None:
        assert self._run_dir is not None
        payload = {
            **summary,
            "checkpoint": str(checkpoint),
            "summary": str(summary_path),
        }
        self._atomic_link(self._run_dir / "accepted_model.pt", checkpoint)
        self._atomic_json(self._run_dir / "acceptance.json", payload)

    @staticmethod
    def _atomic_link(link: Path, target: Path) -> None:
        temporary = link.with_name(f".{link.name}.tmp")
        temporary.unlink(missing_ok=True)
        temporary.symlink_to(target.resolve())
        os.replace(temporary, link)

    @staticmethod
    def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
