import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexjoco"))

import hydra
import numpy as np
import torch.nn as nn
import yaml
from omegaconf import DictConfig, OmegaConf
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from dexjoco.sim.envs import panda_bimanual_assembly_env as assembly_env
from dexjoco.tasks.mappings import CONFIG_MAPPING
from dexjoco.training.single_arm_insert_config import (
    core_training_config,
    resolved_config,
    structure_single_arm_config,
)
from dexjoco.training.adaptive_learning_rate import (
    KLAdaptiveLearningRateCallback,
    KLAdaptiveSchedule,
    get_kl_adaptive_schedule,
)
from dexjoco.training.single_arm_insert_policies import (
    AsymmetricActorCriticPolicy,
    TacInsertRecurrentPolicy,
)
from dexjoco.training.rollout_success import (
    append_rollout_success,
    plot_rollout_success_csv,
)
from dexjoco.training.wandb_logging import WandbKVWriter, init_wandb_run


DEFAULT_CAMERAS = ("front",)
_SB3_CHECKPOINT_RE = re.compile(r"model_(\d+)_steps\.zip$")
REWARD_COMPONENT_KEYS = (
    "reward_xy",
    "reward_z",
    "reward_action",
    "reward_action_gradient",
    "reward_engage_half",
    "reward_engage",
    "reward_success",
    "reward_force_limit",
    "reward_yaw_alignment",
)


def _make_single_env(
    seed: int,
    camera_keys: Sequence[str],
    render_mode: str | None,
    controller_mode: str = "mujoco_opspace",
    controller_preset: str = "current",
    gripper_hold_width: float | None = None,
    gripper_stiffness: float = assembly_env._RL_GRIPPER_STIFFNESS,
    gripper_damping: float = assembly_env._RL_GRIPPER_DAMPING,
    gripper_force_limit: float = assembly_env._RL_GRIPPER_FORCE_LIMIT,
    physics_profile: str = "current",
    safety_profile: str = "current",
    held_peg_mass: float | None = None,
    environment_config=None,
    policy_config=None,
):
    def _init():
        config = CONFIG_MAPPING["bimanual_assembly_single"]()
        environment_kwargs = {}
        if environment_config is not None:
            environment_kwargs = {
                "asset_id": environment_config.get("asset_id"),
                "controller_mode": environment_config["controller_mode"],
                "controller_preset": environment_config["controller_preset"],
                "gripper_hold_width": environment_config["gripper_hold_width"],
                "gripper_stiffness": environment_config["gripper_stiffness"],
                "gripper_damping": environment_config["gripper_damping"],
                "gripper_force_limit": environment_config["gripper_force_limit"],
                "physics_profile": environment_config["physics_profile"],
                "safety_profile": environment_config["safety_profile"],
                "held_peg_mass": environment_config["held_peg_mass"],
                "randomization_config": environment_config["randomization"],
                "observation_noise_config": environment_config["observation_noise"],
                "tacinsert_observation_config": environment_config["tacinsert_observation"],
                "wrist_wrench_config": environment_config["wrist_wrench"],
                "reward_config": environment_config["reward"],
                "asymmetric_enabled": bool(
                    policy_config is not None
                    and policy_config.get("asymmetric", {}).get("enabled", False)
                ),
                "critic_state_order": (
                    policy_config.get("asymmetric", {}).get("critic_state_order")
                    if policy_config is not None
                    else None
                ),
            }
        else:
            environment_kwargs = {
                "controller_mode": controller_mode,
                "controller_preset": controller_preset,
                "gripper_hold_width": gripper_hold_width,
                "gripper_stiffness": gripper_stiffness,
                "gripper_damping": gripper_damping,
                "gripper_force_limit": gripper_force_limit,
                "physics_profile": physics_profile,
                "safety_profile": safety_profile,
                "held_peg_mass": held_peg_mass,
            }
        env = config.get_environment(
            policy_mode=True,
            render_mode=render_mode,
            seed=seed,
            camera_keys=tuple(camera_keys),
            **environment_kwargs,
        )
        return Monitor(env)

    return _init


def make_vec_env(
    num_envs: int,
    seed: int,
    vec_env: str = "subproc",
    camera_keys: Sequence[str] = DEFAULT_CAMERAS,
    render_mode: str | None = None,
    controller_mode: str = "mujoco_opspace",
    controller_preset: str = "current",
    gripper_hold_width: float | None = None,
    gripper_stiffness: float = assembly_env._RL_GRIPPER_STIFFNESS,
    gripper_damping: float = assembly_env._RL_GRIPPER_DAMPING,
    gripper_force_limit: float = assembly_env._RL_GRIPPER_FORCE_LIMIT,
    physics_profile: str = "current",
    safety_profile: str = "current",
    held_peg_mass: float | None = None,
    environment_config=None,
    policy_config=None,
):
    env_fns = [
        _make_single_env(
            seed=seed + rank,
            camera_keys=camera_keys,
            render_mode=render_mode,
            controller_mode=controller_mode,
            controller_preset=controller_preset,
            gripper_hold_width=gripper_hold_width,
            gripper_stiffness=gripper_stiffness,
            gripper_damping=gripper_damping,
            gripper_force_limit=gripper_force_limit,
            physics_profile=physics_profile,
            safety_profile=safety_profile,
            held_peg_mass=held_peg_mass,
            environment_config=environment_config,
            policy_config=policy_config,
        )
        for rank in range(num_envs)
    ]
    if vec_env == "dummy":
        return DummyVecEnv(env_fns)
    if vec_env == "subproc":
        return SubprocVecEnv(env_fns, start_method="forkserver")
    raise ValueError(f"Unsupported vec_env={vec_env!r}; expected 'dummy' or 'subproc'.")


def _import_recurrent_ppo():
    try:
        from sb3_contrib import RecurrentPPO
    except ImportError as exc:
        raise ImportError(
            "Recurrent PPO requires sb3-contrib. Install sb3-contrib==2.9.0."
        ) from exc
    return RecurrentPPO


def build_model(
    env,
    device: str = "cuda",
    n_steps: int = 128,
    batch_size: int = 512,
    n_epochs: int = 4,
    seed: int = 0,
    learning_rate: float = 1.0e-4,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    clip_range_vf: float | None = 0.2,
    ent_coef: float = 0.0,
    vf_coef: float = 1.0,
    max_grad_norm: float = 1.0,
    target_kl: float | None = None,
    lr_schedule_config=None,
    policy_config=None,
):
    policy_config = policy_config or {
        "activation": "elu",
        "actor_layers": [512, 128, 64],
        "critic_layers": [512, 128, 64],
        "log_std_init": 0.0,
        "use_sde": False,
        "recurrent": {"enabled": False},
        "asymmetric": {"enabled": False},
    }
    if isinstance(policy_config, DictConfig):
        policy_config = OmegaConf.to_container(policy_config, resolve=True)
    activation_by_name = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh}
    activation_name = str(policy_config["activation"]).lower()
    if activation_name not in activation_by_name:
        raise ValueError(f"Unsupported policy activation: {activation_name}")
    policy_kwargs = {
        "activation_fn": activation_by_name[activation_name],
        "net_arch": {
            "pi": list(policy_config["actor_layers"]),
            "vf": list(policy_config["critic_layers"]),
        },
        "log_std_init": float(policy_config.get("log_std_init", 0.0)),
    }
    recurrent_config = dict(policy_config.get("recurrent", {}))
    asymmetric_config = dict(policy_config.get("asymmetric", {}))
    recurrent_enabled = bool(recurrent_config.get("enabled", False))
    asymmetric_enabled = bool(asymmetric_config.get("enabled", False))
    if recurrent_enabled:
        policy_kwargs.update(
            {
                "lstm_hidden_size": int(recurrent_config.get("hidden_size", 1024)),
                "n_lstm_layers": int(recurrent_config.get("num_layers", 2)),
                "layer_norm_enabled": bool(recurrent_config.get("layer_norm", True)),
            }
        )
    if lr_schedule_config is None:
        lr_schedule_config = {
            "type": "kl_adaptive",
            "kl_threshold": 0.008,
            "factor": 1.5,
            "min_learning_rate": 1.0e-5,
            "max_learning_rate": 3.0e-4,
        }
    if isinstance(lr_schedule_config, DictConfig):
        lr_schedule_config = OmegaConf.to_container(lr_schedule_config, resolve=True)
    learning_rate_schedule = learning_rate
    if lr_schedule_config and str(lr_schedule_config.get("type")) == "kl_adaptive":
        learning_rate_schedule = KLAdaptiveSchedule(
            initial_learning_rate=learning_rate,
            kl_threshold=float(lr_schedule_config["kl_threshold"]),
            factor=float(lr_schedule_config["factor"]),
            min_learning_rate=float(lr_schedule_config["min_learning_rate"]),
            max_learning_rate=float(lr_schedule_config["max_learning_rate"]),
        )
    common_kwargs = dict(
        env=env,
        device=device,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        learning_rate=learning_rate_schedule,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        clip_range_vf=clip_range_vf,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        normalize_advantage=True,
        policy_kwargs=policy_kwargs,
        seed=seed,
        verbose=1,
        use_sde=bool(policy_config.get("use_sde", False)),
    )
    if target_kl is not None and target_kl > 0:
        common_kwargs["target_kl"] = target_kl

    if recurrent_enabled:
        recurrent_ppo = _import_recurrent_ppo()
        return recurrent_ppo(TacInsertRecurrentPolicy, **common_kwargs)
    if asymmetric_enabled:
        return PPO(AsymmetricActorCriticPolicy, **common_kwargs)
    return PPO("MlpPolicy", **common_kwargs)


def _save_resolved_config(run_dir: Path, cfg) -> None:
    with (run_dir / "params.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(resolved_config(cfg), f, sort_keys=False)


def _save_resume_config(run_dir: Path, cfg, step: int) -> None:
    history_dir = run_dir / "config_history"
    history_dir.mkdir(parents=True, exist_ok=True)
    with (history_dir / f"resume_{int(step):012d}.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(resolved_config(cfg), f, sort_keys=False)


def fractional_evaluation_milestones(
    *, total_timesteps: int, evaluations: int, start_timestep: int = 0
) -> tuple[int, ...]:
    """Return equal-budget evaluation targets, including the final timestep."""
    if total_timesteps <= 0 or evaluations <= 0 or evaluations > total_timesteps:
        raise ValueError(
            "evaluations and total_timesteps must be positive, with evaluations "
            "not exceeding total_timesteps"
        )
    return tuple(
        int(start_timestep) + math.ceil(total_timesteps * index / evaluations)
        for index in range(1, evaluations + 1)
    )


def train(cfg) -> Path:
    run_dir = Path(cfg.run.dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    resume_model_path = None
    resume_vecnormalize_path = None
    if cfg.run.resume:
        params_path = run_dir / "params.yaml"
        if not params_path.is_file():
            raise RuntimeError("Cannot resume training without params.yaml")
        previous_cfg = structure_single_arm_config("train", OmegaConf.load(params_path))
        if core_training_config(previous_cfg) != core_training_config(cfg):
            raise ValueError("Cannot change core training configuration while resuming")
        resume_source = Path(cfg.run.resume_checkpoint) if cfg.run.resume_checkpoint else run_dir
        if not resume_source.is_absolute():
            resume_source = run_dir / resume_source
        if not resume_source.resolve().is_relative_to(run_dir.resolve()):
            raise ValueError("Resume checkpoint must be inside run.dir")
        resume_model_path, resume_vecnormalize_path = _resolve_resume_paths(resume_source)
        if resume_vecnormalize_path is None:
            raise RuntimeError("Cannot resume training without the matching VecNormalize state")
    else:
        _save_resolved_config(run_dir, cfg)

    environment_config = resolved_config(cfg).get("environment", {})
    policy_config = resolved_config(cfg).get("policy", {})
    raw_env = make_vec_env(
        num_envs=int(cfg.training.num_envs),
        seed=int(cfg.training.seed),
        vec_env=str(cfg.training.vec_env),
        camera_keys=tuple(cfg.environment.cameras),
        render_mode=None,
        environment_config=environment_config,
        policy_config=policy_config,
    )
    if resume_vecnormalize_path is not None:
        env = VecNormalize.load(resume_vecnormalize_path, raw_env)
        env.training = True
        env.norm_reward = bool(cfg.normalization.norm_reward)
    else:
        env = VecNormalize(
            raw_env,
            norm_obs=bool(cfg.normalization.norm_obs),
            norm_reward=bool(cfg.normalization.norm_reward),
            clip_obs=float(cfg.normalization.clip_obs),
            clip_reward=float(cfg.normalization.clip_reward),
            gamma=float(cfg.algorithm.gamma),
        )
    wandb_run = None
    try:
        wandb_run = init_wandb_run(cfg, run_dir, resume=bool(cfg.run.resume))
        if resume_model_path is not None:
            model = _load_resume_model(
                recurrent_enabled=bool(cfg.policy.recurrent.enabled),
                model_path=resume_model_path,
                env=env,
                device=str(cfg.training.device),
                seed=int(cfg.training.seed),
            )
        else:
            model = build_model(
                env=env,
                device=str(cfg.training.device),
                n_steps=int(cfg.algorithm.n_steps),
                batch_size=int(cfg.algorithm.batch_size),
                n_epochs=int(cfg.algorithm.n_epochs),
                seed=int(cfg.training.seed),
                learning_rate=float(cfg.algorithm.learning_rate),
                gamma=float(cfg.algorithm.gamma),
                gae_lambda=float(cfg.algorithm.gae_lambda),
                clip_range=float(cfg.algorithm.clip_range),
                clip_range_vf=(
                    None
                    if cfg.algorithm.clip_range_vf is None
                    else float(cfg.algorithm.clip_range_vf)
                ),
                ent_coef=float(cfg.algorithm.ent_coef),
                vf_coef=float(cfg.algorithm.vf_coef),
                max_grad_norm=float(cfg.algorithm.max_grad_norm),
                target_kl=(
                    None if cfg.algorithm.target_kl is None else float(cfg.algorithm.target_kl)
                ),
                lr_schedule_config=cfg.algorithm.lr_schedule,
                policy_config=cfg.policy,
            )
        logger = configure(folder=None, format_strings=["stdout"])
        logger.output_formats.append(WandbKVWriter(wandb_run))
        model.set_logger(logger)
        save_freq = max(1, int(cfg.checkpoint.every_timesteps) // max(1, int(cfg.training.num_envs)))
        callbacks = [
            CheckpointCallback(
                save_freq=save_freq,
                save_path=str(checkpoint_dir),
                name_prefix="model",
                save_vecnormalize=True,
            ),
            RolloutSuccessArtifactCallback(run_dir),
            RewardComponentLoggingCallback(),
        ]
        if get_kl_adaptive_schedule(model.lr_schedule) is not None:
            callbacks.append(KLAdaptiveLearningRateCallback())
        if cfg.eval_video.enabled:
            evaluation_count = int(cfg.eval_video.evaluations_per_training)
            evaluation_start = int(model.num_timesteps)
            callbacks.append(
                EvalVideoCallback(
                    run_dir=run_dir,
                    params_path=run_dir / "params.yaml",
                    milestones=fractional_evaluation_milestones(
                        total_timesteps=int(cfg.training.total_timesteps),
                        evaluations=evaluation_count,
                        start_timestep=evaluation_start,
                    ),
                    episodes=int(cfg.eval_video.episodes),
                    max_steps=int(cfg.eval_video.max_steps),
                    cameras=tuple(cfg.eval_video.cameras),
                    seed=int(cfg.eval_video.seed),
                    device=str(cfg.eval_video.device),
                    compare_random=bool(cfg.eval_video.compare_random),
                    overlay_enabled=bool(cfg.eval_video.overlay_enabled),
                    wandb_run=wandb_run,
                )
            )
        callback = CallbackList(callbacks)
        model.learn(
            total_timesteps=int(cfg.training.total_timesteps),
            callback=callback,
            progress_bar=bool(cfg.training.progress_bar),
            reset_num_timesteps=not bool(cfg.run.resume),
        )
        model.save(run_dir / "model")
        env.save(run_dir / "vecnormalize.pkl")
        if cfg.run.resume:
            _save_resume_config(run_dir, cfg, model.num_timesteps)
        _save_resolved_config(run_dir, cfg)
    finally:
        env.close()
        if wandb_run is not None:
            wandb_run.finish()
    return run_dir


def _checkpoint_step(path: Path) -> int:
    match = _SB3_CHECKPOINT_RE.fullmatch(path.name)
    return int(match.group(1)) if match is not None else -1


def _latest_checkpoint_model(checkpoint_dir: Path) -> Path | None:
    candidates = [path for path in checkpoint_dir.glob("model_*_steps.zip") if _checkpoint_step(path) >= 0]
    if not candidates:
        return None
    return max(candidates, key=_checkpoint_step)


def _matching_vecnormalize_path(model_path: Path) -> Path | None:
    if model_path.name == "model.zip":
        candidate = model_path.with_name("vecnormalize.pkl")
        return candidate if candidate.is_file() else None

    step = _checkpoint_step(model_path)
    if step >= 0:
        candidate = model_path.with_name(f"model_vecnormalize_{step}_steps.pkl")
        return candidate if candidate.is_file() else None

    candidate = model_path.with_name(f"{model_path.stem}_vecnormalize.pkl")
    return candidate if candidate.is_file() else None


def _resolve_resume_paths(resume_from: str | Path) -> tuple[Path, Path | None]:
    path = Path(resume_from)
    if path.is_dir():
        if (path / "model.zip").is_file():
            model_path = path / "model.zip"
        elif (path / "checkpoints").is_dir() and _latest_checkpoint_model(path / "checkpoints") is not None:
            model_path = _latest_checkpoint_model(path / "checkpoints")
        elif _latest_checkpoint_model(path) is not None:
            model_path = _latest_checkpoint_model(path)
        else:
            raise FileNotFoundError(f"No SB3 model checkpoint found under resume_from={path}.")
    elif path.is_file():
        model_path = path
    else:
        raise FileNotFoundError(f"resume_from path does not exist: {path}")

    if model_path.suffix != ".zip":
        raise ValueError(f"resume_from must resolve to an SB3 .zip model checkpoint, got {model_path}.")
    return model_path, _matching_vecnormalize_path(model_path)


def _load_resume_model(
    *,
    recurrent_enabled: bool,
    model_path: Path,
    env,
    device: str,
    seed: int,
):
    kwargs = dict(
        env=env,
        device=device,
        seed=seed,
    )
    if recurrent_enabled:
        recurrent_ppo = _import_recurrent_ppo()
        return recurrent_ppo.load(model_path, **kwargs)
    return PPO.load(model_path, **kwargs)


class RewardComponentLoggingCallback(BaseCallback):
    """Aggregate environment reward decomposition into each SB3/W&B rollout dump."""

    def __init__(self):
        super().__init__(verbose=0)
        self._values = {key: [] for key in REWARD_COMPONENT_KEYS}

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", ()):
            for key in REWARD_COMPONENT_KEYS:
                value = info.get(key)
                if value is not None and np.isfinite(value):
                    self._values[key].append(float(value))
        return True

    def _on_rollout_end(self) -> None:
        for key, values in self._values.items():
            if values:
                self.logger.record(f"rollout/{key}_mean", float(np.mean(values)))
                values.clear()


class RolloutSuccessArtifactCallback(BaseCallback):
    """Persist the same rolling success metric shown in the SB3 rollout table."""

    def __init__(self, run_dir: str | Path):
        super().__init__(verbose=0)
        self.run_dir = Path(run_dir)
        self.csv_path = self.run_dir / "rollout_success.csv"
        self.plot_path = self.run_dir / "rollout_success.png"

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        successes = getattr(self.model, "ep_success_buffer", ())
        if successes:
            append_rollout_success(
                self.csv_path,
                int(self.num_timesteps),
                float(np.mean(successes)),
            )

    def _on_training_end(self) -> None:
        plot_rollout_success_csv(self.csv_path, self.plot_path)


class EvalVideoCallback(BaseCallback):
    def __init__(
        self,
        *,
        run_dir: Path,
        params_path: Path,
        milestones: Sequence[int],
        episodes: int,
        max_steps: int | None,
        cameras: Sequence[str],
        seed: int,
        device: str,
        compare_random: bool = False,
        overlay_enabled: bool = True,
        wandb_run=None,
        verbose: int = 1,
    ):
        super().__init__(verbose=verbose)
        self.run_dir = Path(run_dir)
        self.params_path = Path(params_path)
        self.milestones = tuple(int(value) for value in milestones)
        if not self.milestones or any(value <= 0 for value in self.milestones):
            raise ValueError("evaluation milestones must be positive")
        if any(
            current <= previous
            for previous, current in zip(
                self.milestones, self.milestones[1:], strict=False
            )
        ):
            raise ValueError("evaluation milestones must be strictly increasing")
        self.episodes = int(episodes)
        self.max_steps = max_steps
        self.cameras = tuple(cameras)
        self.seed = int(seed)
        self.device = device
        self.compare_random = bool(compare_random)
        self.overlay_enabled = bool(overlay_enabled)
        self.wandb_run = wandb_run
        self._milestone_index = 0

    def _on_training_start(self) -> None:
        current = int(self.num_timesteps)
        while (
            self._milestone_index < len(self.milestones)
            and self.milestones[self._milestone_index] <= current
        ):
            self._milestone_index += 1

    def _on_step(self) -> bool:
        if self._milestone_index >= len(self.milestones):
            return True
        if self.num_timesteps < self.milestones[self._milestone_index]:
            return True
        self._write_eval_video()
        self._milestone_index += 1
        return True

    def _write_eval_video(self) -> None:
        from eval_single_arm_insert_sb3 import evaluate_checkpoint

        start_time = time.time()
        eval_dir = self.run_dir / "eval_videos" / f"step_{self.num_timesteps:09d}"
        checkpoint_dir = eval_dir / "checkpoint"
        if self.verbose:
            print(
                f"[eval-video] start step={self.num_timesteps} "
                f"eval={self._milestone_index + 1}/{len(self.milestones)} "
                f"episodes={self.episodes} max_steps={self.max_steps} cameras={','.join(self.cameras)} "
                f"output={eval_dir}",
                flush=True,
            )
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.model.save(checkpoint_dir / "model")
        vec_normalize = self.model.get_vec_normalize_env()
        if vec_normalize is not None:
            vec_normalize.save(checkpoint_dir / "vecnormalize.pkl")
        shutil.copy2(self.params_path, checkpoint_dir / "params.yaml")
        evaluate_checkpoint(
            run_dir=checkpoint_dir,
            output_dir=eval_dir,
            episodes=self.episodes,
            max_steps=self.max_steps,
            compare_random=self.compare_random,
            cameras=self.cameras,
            seed=self.seed + self._milestone_index + 1,
            device=self.device,
            overlay_enabled=self.overlay_enabled,
        )
        metrics_path = eval_dir / "eval_metrics.csv"
        if self.wandb_run is not None and metrics_path.is_file():
            import csv

            with metrics_path.open("r", encoding="utf-8", newline="") as f:
                rows = [row for row in csv.DictReader(f) if row.get("policy") == "trained"]
            if rows:
                episodes = {}
                for row in rows:
                    episodes.setdefault(row["episode"], []).append(row)
                episode_returns = [sum(float(row["reward"]) for row in values) for values in episodes.values()]
                success_rate = np.mean(
                    [any(row["succeed"].lower() == "true" for row in values) for values in episodes.values()]
                )
                invalid_rate = np.mean(
                    [any(row["invalid_physics"].lower() == "true" for row in values) for values in episodes.values()]
                )
                eval_metrics = {
                    "eval/mean_episode_return": float(np.mean(episode_returns)),
                    "eval/success_rate": float(success_rate),
                    "eval/invalid_physics_rate": float(invalid_rate),
                }
                for key in REWARD_COMPONENT_KEYS:
                    values = [float(row[key]) for row in rows if row.get(key) not in (None, "", "nan")]
                    if values:
                        eval_metrics[f"eval/{key}_mean"] = float(np.mean(values))
                self.wandb_run.log(eval_metrics, step=int(self.num_timesteps))
        if self.verbose:
            print(
                f"[eval-video] done step={self.num_timesteps} elapsed_sec={time.time() - start_time:.2f} "
                f"output={eval_dir}",
                flush=True,
            )


@hydra.main(version_base="1.3", config_path="../configs/single_arm_insert", config_name="train")
def main(cfg: DictConfig) -> None:
    train(structure_single_arm_config("train", cfg))


if __name__ == "__main__":
    main()
