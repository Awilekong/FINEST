import argparse
import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexjoco"))

import numpy as np
import torch.nn as nn
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from dexjoco.sim.envs import panda_bimanual_assembly_env as assembly_env
from dexjoco.tasks.mappings import CONFIG_MAPPING


DEFAULT_CAMERAS = ("front",)
DEFAULT_RUN_ROOT = Path("logs") / "single_arm_insert_sb3"
_SB3_CHECKPOINT_RE = re.compile(r"model_(\d+)_steps\.zip$")


def _parse_cameras(value: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    return tuple(value)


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
):
    def _init():
        config = CONFIG_MAPPING["bimanual_assembly_single"]()
        env = config.get_environment(
            policy_mode=True,
            render_mode=render_mode,
            seed=seed,
            camera_keys=tuple(camera_keys),
            controller_mode=controller_mode,
            controller_preset=controller_preset,
            gripper_hold_width=gripper_hold_width,
            gripper_stiffness=gripper_stiffness,
            gripper_damping=gripper_damping,
            gripper_force_limit=gripper_force_limit,
            physics_profile=physics_profile,
            safety_profile=safety_profile,
            held_peg_mass=held_peg_mass,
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
    algo: str = "ppo",
    device: str = "cuda",
    n_steps: int = 128,
    batch_size: int = 512,
    n_epochs: int = 4,
    tensorboard_log: str | Path | None = None,
    seed: int = 0,
    learning_rate: float = 1.0e-4,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    target_kl: float | None = 0.008,
):
    policy_kwargs = {
        "activation_fn": nn.ELU,
        "net_arch": {"pi": [512, 128, 64], "vf": [512, 128, 64]},
    }
    common_kwargs = dict(
        env=env,
        device=device,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        learning_rate=learning_rate,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        normalize_advantage=True,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(tensorboard_log) if tensorboard_log is not None else None,
        seed=seed,
        verbose=1,
    )
    if target_kl is not None and target_kl > 0:
        common_kwargs["target_kl"] = target_kl

    if algo == "ppo":
        return PPO("MlpPolicy", **common_kwargs)
    if algo == "recurrent_ppo":
        recurrent_ppo = _import_recurrent_ppo()
        return recurrent_ppo("MlpLstmPolicy", **common_kwargs)
    raise ValueError(f"Unsupported algo={algo!r}; expected 'ppo' or 'recurrent_ppo'.")


def _default_run_dir(algo: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return DEFAULT_RUN_ROOT / f"{algo}_{stamp}"


def _save_params(run_dir: Path, args: argparse.Namespace) -> None:
    params = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    params["run_dir"] = str(run_dir)
    with (run_dir / "params.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(params, f, sort_keys=True)
    with (run_dir / "command.txt").open("w", encoding="utf-8") as f:
        f.write(" ".join(sys.argv) + "\n")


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
    algo: str,
    model_path: Path,
    env,
    device: str,
    tensorboard_log: Path,
    seed: int,
):
    kwargs = dict(
        env=env,
        device=device,
        tensorboard_log=str(tensorboard_log),
        seed=seed,
    )
    if algo == "ppo":
        return PPO.load(model_path, **kwargs)
    if algo == "recurrent_ppo":
        recurrent_ppo = _import_recurrent_ppo()
        return recurrent_ppo.load(model_path, **kwargs)
    raise ValueError(f"Unsupported algo={algo!r}; expected 'ppo' or 'recurrent_ppo'.")


class EvalVideoCallback(BaseCallback):
    def __init__(
        self,
        *,
        run_dir: Path,
        params_path: Path,
        eval_freq_timesteps: int,
        max_evals: int,
        episodes: int,
        max_steps: int | None,
        cameras: Sequence[str],
        seed: int,
        device: str,
        verbose: int = 1,
    ):
        super().__init__(verbose=verbose)
        self.run_dir = Path(run_dir)
        self.params_path = Path(params_path)
        self.eval_freq_timesteps = max(1, int(eval_freq_timesteps))
        self.max_evals = max(1, int(max_evals))
        self.episodes = int(episodes)
        self.max_steps = max_steps
        self.cameras = tuple(cameras)
        self.seed = int(seed)
        self.device = device
        self._next_eval_timestep = self.eval_freq_timesteps
        self._eval_index = 1

    def _on_step(self) -> bool:
        if self._eval_index > self.max_evals:
            return True
        if self.num_timesteps < self._next_eval_timestep:
            return True
        self._write_eval_video()
        self._eval_index += 1
        self._next_eval_timestep = self.eval_freq_timesteps * self._eval_index
        return True

    def _write_eval_video(self) -> None:
        from eval_single_arm_insert_sb3 import evaluate_checkpoint

        start_time = time.time()
        eval_dir = self.run_dir / "eval_videos" / f"step_{self.num_timesteps:09d}"
        checkpoint_dir = eval_dir / "checkpoint"
        if self.verbose:
            print(
                f"[eval-video] start step={self.num_timesteps} eval={self._eval_index}/{self.max_evals} "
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
            compare_random=False,
            cameras=self.cameras,
            seed=self.seed + self._eval_index,
            device=self.device,
        )
        if self.verbose:
            print(
                f"[eval-video] done step={self.num_timesteps} elapsed_sec={time.time() - start_time:.2f} "
                f"output={eval_dir}",
                flush=True,
            )


def train_from_args(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Train SB3 PPO on the single-arm peg insertion task.")
    parser.add_argument("--algo", choices=("ppo", "recurrent_ppo"), default="ppo")
    parser.add_argument("--total-timesteps", type=int, default=50_000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--vec-env", choices=("dummy", "subproc"), default="subproc")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help=(
            "Resume from a run dir, eval-video checkpoint dir, checkpoints dir, or SB3 model .zip. "
            "When set, --total-timesteps is treated as additional timesteps."
        ),
    )
    parser.add_argument("--cameras", default="front")
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--target-kl", type=float, default=0.008)
    parser.add_argument("--controller-mode", choices=assembly_env._RL_CONTROLLER_MODES, default="mujoco_opspace")
    parser.add_argument(
        "--controller-preset",
        choices=tuple(sorted(assembly_env._RL_CONTROLLER_PRESETS)),
        default="current",
    )
    parser.add_argument("--gripper-hold-width", type=float, default=None)
    parser.add_argument("--gripper-stiffness", type=float, default=assembly_env._RL_GRIPPER_STIFFNESS)
    parser.add_argument("--gripper-damping", type=float, default=assembly_env._RL_GRIPPER_DAMPING)
    parser.add_argument("--gripper-force-limit", type=float, default=assembly_env._RL_GRIPPER_FORCE_LIMIT)
    parser.add_argument("--physics-profile", choices=assembly_env._RL_PHYSICS_PROFILES, default="current")
    parser.add_argument("--safety-profile", choices=assembly_env._RL_SAFETY_PROFILES, default="current")
    parser.add_argument("--held-peg-mass", type=float, default=None)
    parser.add_argument("--checkpoint-freq", type=int, default=25_000)
    parser.add_argument("--eval-video", action="store_true")
    parser.add_argument("--eval-video-intervals", type=int, default=10)
    parser.add_argument("--eval-video-episodes", type=int, default=1)
    parser.add_argument("--eval-video-max-steps", type=int, default=500)
    parser.add_argument("--eval-video-cameras", default="front,wrist")
    parser.add_argument("--eval-video-seed", type=int, default=100_000)
    parser.add_argument("--eval-video-device", default="cpu")
    parser.add_argument("--progress-bar", dest="progress_bar", action="store_true")
    parser.add_argument("--no-progress-bar", dest="progress_bar", action="store_false")
    parser.set_defaults(progress_bar=False)
    args = parser.parse_args(argv)

    run_dir = args.run_dir or _default_run_dir(args.algo)
    run_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir = run_dir / "tb"
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    _save_params(run_dir, args)

    raw_env = make_vec_env(
        num_envs=args.num_envs,
        seed=args.seed,
        vec_env=args.vec_env,
        camera_keys=_parse_cameras(args.cameras),
        controller_mode=args.controller_mode,
        controller_preset=args.controller_preset,
        gripper_hold_width=args.gripper_hold_width,
        gripper_stiffness=args.gripper_stiffness,
        gripper_damping=args.gripper_damping,
        gripper_force_limit=args.gripper_force_limit,
        physics_profile=args.physics_profile,
        safety_profile=args.safety_profile,
        held_peg_mass=args.held_peg_mass,
    )
    resume_model_path = None
    resume_vecnormalize_path = None
    if args.resume_from is not None:
        resume_model_path, resume_vecnormalize_path = _resolve_resume_paths(args.resume_from)
        if resume_vecnormalize_path is not None:
            env = VecNormalize.load(resume_vecnormalize_path, raw_env)
            env.training = True
            env.norm_reward = True
        else:
            env = VecNormalize(
                raw_env,
                norm_obs=True,
                norm_reward=True,
                clip_obs=5.0,
                clip_reward=np.inf,
                gamma=args.gamma,
            )
        print(
            f"[resume] model={resume_model_path} "
            f"vecnormalize={resume_vecnormalize_path if resume_vecnormalize_path is not None else 'none'}",
            flush=True,
        )
    else:
        env = VecNormalize(
            raw_env,
            norm_obs=True,
            norm_reward=True,
            clip_obs=5.0,
            clip_reward=np.inf,
            gamma=args.gamma,
        )

    try:
        if resume_model_path is not None:
            model = _load_resume_model(
                algo=args.algo,
                model_path=resume_model_path,
                env=env,
                device=args.device,
                tensorboard_log=tensorboard_dir,
                seed=args.seed,
            )
        else:
            model = build_model(
                env=env,
                algo=args.algo,
                device=args.device,
                n_steps=args.n_steps,
                batch_size=args.batch_size,
                n_epochs=args.n_epochs,
                tensorboard_log=tensorboard_dir,
                seed=args.seed,
                learning_rate=args.learning_rate,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                clip_range=args.clip_range,
                target_kl=args.target_kl,
            )
        save_freq = max(1, args.checkpoint_freq // max(1, args.num_envs))
        callback = CheckpointCallback(
            save_freq=save_freq,
            save_path=str(checkpoint_dir),
            name_prefix="model",
            save_vecnormalize=True,
        )
        if args.eval_video:
            eval_freq = int(np.ceil(args.total_timesteps / max(1, args.eval_video_intervals)))
            callback = CallbackList(
                [
                    callback,
                    EvalVideoCallback(
                        run_dir=run_dir,
                        params_path=run_dir / "params.yaml",
                        eval_freq_timesteps=eval_freq,
                        max_evals=args.eval_video_intervals,
                        episodes=args.eval_video_episodes,
                        max_steps=args.eval_video_max_steps,
                        cameras=_parse_cameras(args.eval_video_cameras),
                        seed=args.eval_video_seed,
                        device=args.eval_video_device,
                    ),
                ]
            )
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=callback,
            progress_bar=args.progress_bar,
            tb_log_name=args.algo,
            reset_num_timesteps=args.resume_from is None,
        )
        model.save(run_dir / "model")
        env.save(run_dir / "vecnormalize.pkl")
        _save_params(run_dir, args)
    finally:
        env.close()

    return run_dir


def main() -> None:
    train_from_args()


if __name__ == "__main__":
    main()
