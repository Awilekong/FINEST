"""SB3 PPO training for the wall-pivot task.

Usage:
    python scripts/train_wall_pivot_sb3.py \
        --config-path "$PWD/configs/wall_pivot" --config-name train

Hydra overrides work as usual, e.g. `training.total_timesteps=100000 run.num_envs=4`.
"""

import os
import sys
from collections import deque
from pathlib import Path

# Training never renders, so do not force a GL backend here (EGL may be absent
# on headless nodes). Rendering entry points set MUJOCO_GL themselves.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexjoco"))

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from dexjoco.sim.envs.panda_wall_pivot_env import PandaWallPivotEnv

_REWARD_KEYS = (
    "reward_success",
    "reward_delta_theta",
    "reward_effective_contact",
    "reward_wall_gap",
    "reward_contact_edge",
    "reward_reach",
    "reward_roll_yaw_smooth",
    "reward_force_limit",
    "reward_failure",
)
_INFO_KEYS = ("theta_deg", "finger_force", "wall_gap", "hand_contact_failure")


def _plain(cfg) -> dict:
    return OmegaConf.to_container(cfg, resolve=True)


def make_env_factory(env_cfg: dict, seed: int):
    def _init():
        env = PandaWallPivotEnv(
            seed=seed,
            time_limit=float(env_cfg["time_limit"]),
            control_dt=float(env_cfg["control_dt"]),
            physics_dt=float(env_cfg["physics_dt"]),
            physics_config=env_cfg["physics"],
            reward_config=env_cfg["reward"],
            randomization_config=env_cfg["randomization"],
            observation_noise_config=env_cfg["observation_noise"],
            wrist_wrench_config=env_cfg["wrist_wrench"],
        )
        return Monitor(env, info_keywords=_REWARD_KEYS + _INFO_KEYS + ("is_success",))

    return _init


class PivotMetricsCallback(BaseCallback):
    """Aggregate episode-terminal success/theta/reward-component metrics."""

    def __init__(self, window: int = 100):
        super().__init__()
        self._success = deque(maxlen=window)
        self._final_theta = deque(maxlen=window)
        self._hand_fail = deque(maxlen=window)
        self._components = {key: deque(maxlen=window) for key in _REWARD_KEYS}

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            episode = info.get("episode")
            if episode is None:
                continue
            self._success.append(float(info.get("is_success", False)))
            self._final_theta.append(float(info.get("theta_deg", np.nan)))
            self._hand_fail.append(float(info.get("hand_contact_failure", False)))
            for key in _REWARD_KEYS:
                if key in info:
                    self._components[key].append(float(info[key]))
        return True

    def _on_rollout_end(self) -> None:
        if self._success:
            self.logger.record("pivot/success_rate", float(np.mean(self._success)))
            self.logger.record("pivot/final_theta_deg", float(np.nanmean(self._final_theta)))
            self.logger.record("pivot/hand_fail_rate", float(np.mean(self._hand_fail)))
        for key, values in self._components.items():
            if values:
                self.logger.record(f"pivot/{key}", float(np.mean(values)))


class TiltCurriculumCallback(BaseCallback):
    """Reverse curriculum on the initial box tilt.

    The box is bistable (rests only near-upright or flat), so training starts
    with near-upright resets that need only a short push, then widens the tilt
    range toward flat (90 deg) whenever the recent success rate clears a
    threshold. Easy resets are always kept in the mix to prevent forgetting.
    """

    def __init__(
        self,
        min_tilt: float = 15.0,
        start_max_tilt: float = 32.0,
        end_max_tilt: float = 90.0,
        step: float = 6.0,
        advance_success_rate: float = 0.6,
        window: int = 200,
        min_episodes: int = 120,
    ):
        super().__init__()
        self._min_tilt = float(min_tilt)
        self._max_tilt = float(start_max_tilt)
        self._end_max_tilt = float(end_max_tilt)
        self._step = float(step)
        self._advance = float(advance_success_rate)
        self._success = deque(maxlen=window)
        self._min_episodes = int(min_episodes)

    def _init_callback(self) -> None:
        self.training_env.env_method("set_tilt_range", self._min_tilt, self._max_tilt)

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if info.get("episode") is not None:
                self._success.append(float(info.get("is_success", False)))
        return True

    def _on_rollout_end(self) -> None:
        if (
            self._max_tilt < self._end_max_tilt
            and len(self._success) >= self._min_episodes
            and float(np.mean(self._success)) >= self._advance
        ):
            self._max_tilt = min(self._end_max_tilt, self._max_tilt + self._step)
            self.training_env.env_method("set_tilt_range", self._min_tilt, self._max_tilt)
            self._success.clear()
        self.logger.record("pivot/curriculum_max_tilt_deg", self._max_tilt)


@hydra.main(version_base=None, config_path=None, config_name="train")
def main(cfg: DictConfig) -> None:
    env_cfg = _plain(cfg.environment)
    run_cfg = cfg.run
    seed = int(run_cfg.seed)
    num_envs = int(run_cfg.num_envs)

    run_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir / "resolved_config.yaml")
    print(f"[wall-pivot] run dir: {run_dir}", flush=True)

    env_fns = [make_env_factory(env_cfg, seed + i) for i in range(num_envs)]
    vec_cls = DummyVecEnv if num_envs == 1 else SubprocVecEnv
    vec_env = vec_cls(env_fns)
    vec_env = VecNormalize(
        vec_env,
        norm_obs=bool(cfg.normalization.norm_obs),
        norm_reward=bool(cfg.normalization.norm_reward),
        clip_obs=float(cfg.normalization.clip_obs),
    )

    algo = cfg.algorithm
    model = PPO(
        policy=str(algo.policy),
        env=vec_env,
        seed=seed,
        device=str(run_cfg.device),
        policy_kwargs={"net_arch": list(algo.net_arch)},
        learning_rate=float(algo.learning_rate),
        n_steps=int(algo.n_steps),
        batch_size=int(algo.batch_size),
        n_epochs=int(algo.n_epochs),
        gamma=float(algo.gamma),
        gae_lambda=float(algo.gae_lambda),
        clip_range=float(algo.clip_range),
        ent_coef=float(algo.ent_coef),
        vf_coef=float(algo.vf_coef),
        max_grad_norm=float(algo.max_grad_norm),
        target_kl=float(algo.target_kl) if algo.target_kl is not None else None,
        verbose=1,
    )
    log_formats = ["stdout", "csv"]
    try:
        import tensorboard  # noqa: F401

        log_formats.append("tensorboard")
    except ImportError:
        pass
    model.set_logger(configure(str(run_dir), log_formats))

    checkpoint_freq = max(1, int(cfg.training.checkpoint_freq_steps) // num_envs)
    callback_list = [
        CheckpointCallback(
            save_freq=checkpoint_freq,
            save_path=str(checkpoint_dir),
            name_prefix="model",
            save_vecnormalize=True,
        ),
        PivotMetricsCallback(),
    ]
    curriculum = cfg.get("curriculum", None)
    if curriculum is not None and bool(curriculum.get("enabled", False)):
        callback_list.append(
            TiltCurriculumCallback(
                min_tilt=float(curriculum.min_tilt_deg),
                start_max_tilt=float(curriculum.start_max_tilt_deg),
                end_max_tilt=float(curriculum.end_max_tilt_deg),
                step=float(curriculum.step_deg),
                advance_success_rate=float(curriculum.advance_success_rate),
            )
        )
        print(
            f"[wall-pivot] curriculum on: tilt {curriculum.start_max_tilt_deg}->"
            f"{curriculum.end_max_tilt_deg} deg",
            flush=True,
        )
    callbacks = CallbackList(callback_list)

    model.learn(total_timesteps=int(cfg.training.total_timesteps), callback=callbacks, progress_bar=False)
    model.save(str(run_dir / "model.zip"))
    vec_env.save(str(run_dir / "vecnormalize.pkl"))
    print(f"[wall-pivot] done. saved to {run_dir}", flush=True)


if __name__ == "__main__":
    main()
