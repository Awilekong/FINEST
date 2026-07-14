from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, Callable

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ["XLA_FLAGS"] = (
    os.environ.get("XLA_FLAGS", "") + " --xla_gpu_triton_gemm_any=True"
).strip()

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

import hydra  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402
import yaml  # noqa: E402

from dexjoco.training.rsl_rl import (  # noqa: E402
    build_rsl_rl_config,
    cuda_visible_device_for_rank,
    resolve_distributed_context,
    resolve_resume_checkpoint,
    select_rank_device,
)
from dexjoco.training.single_arm_insert_config import (  # noqa: E402
    core_training_config,
    resolved_config,
    structure_single_arm_config,
)


def _run_training_body(
    operation: Callable[[], None],
    *,
    video_manager: Any | None,
    wandb_run: Any | None,
    distributed: Any,
    drain_video_on_exit: bool,
) -> None:
    interrupted = False
    try:
        operation()
    except KeyboardInterrupt:
        interrupted = True
        raise
    finally:
        try:
            if video_manager is not None:
                if interrupted:
                    video_manager.cancel()
                elif drain_video_on_exit:
                    video_manager.drain(wandb_run=wandb_run)
        finally:
            try:
                if wandb_run is not None:
                    wandb_run.finish()
            finally:
                if distributed.is_initialized():
                    distributed.destroy_process_group()


def _prepare_run(cfg: DictConfig, run_dir: Path, *, is_primary: bool) -> None:
    params_path = run_dir / "params.yaml"
    if bool(cfg.run.resume):
        if not params_path.is_file():
            raise RuntimeError("Cannot resume RSL-RL training without params.yaml")
        previous = structure_single_arm_config("train", OmegaConf.load(params_path))
        if core_training_config(previous) != core_training_config(cfg):
            raise ValueError("Cannot change core training configuration while resuming")
        return
    if not is_primary:
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    with params_path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(resolved_config(cfg), stream, sort_keys=False)


def _write_backend_metadata(
    run_dir: Path,
    cfg: DictConfig,
    train_cfg: dict,
    *,
    world_size: int,
) -> None:
    with (run_dir / "rsl_rl_config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(train_cfg, stream, sort_keys=False)
    metadata = {
        "simulation_backend": "mjx_warp",
        "mjx_implementation": "warp",
        "trainer": "rsl_rl",
        "checkpoint_format": "rsl_rl_pt",
        "checkpoint_compatible_with_sb3": False,
        "world_size": world_size,
        "num_envs_per_device": int(cfg.simulation.gpu.num_envs_per_device),
        "actor_observation_key": "state",
        "critic_observation_key": "privileged_state",
        "logging": "wandb_jsonl",
        "tensorboard_enabled": False,
    }
    with (run_dir / "backend.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True)


def train(cfg: DictConfig) -> Path:
    if str(cfg.simulation.backend) != "mjx_warp":
        raise ValueError("RSL-RL entrypoint requires simulation.backend=mjx_warp")
    context = resolve_distributed_context(cfg)
    shared_run_dir = os.environ.get("DEXJOCO_RUN_DIR", str(cfg.run.dir))
    run_dir = Path(shared_run_dir).expanduser()
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    run_dir = run_dir.resolve()
    OmegaConf.update(cfg, "run.dir", str(run_dir))
    _prepare_run(cfg, run_dir, is_primary=context.is_primary)
    resume_checkpoint = resolve_resume_checkpoint(cfg)
    train_cfg = build_rsl_rl_config(cfg)
    if context.is_primary:
        run_dir.mkdir(parents=True, exist_ok=True)
        _write_backend_metadata(
            run_dir,
            cfg,
            train_cfg,
            world_size=context.world_size,
        )

    os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible_device_for_rank(
        context,
        os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    os.environ["JAX_CUDA_VISIBLE_DEVICES"] = "0"

    import jax
    import torch
    import warp as wp
    from mujoco_playground import wrapper_torch
    from dexjoco.sim.mjx.single_arm_insert import SingleArmInsertMjxEnv
    from dexjoco.training.rsl_rl_extensions import (
        DexJocoOnPolicyRunner,
        NormalizedRewardEnv,
    )
    from dexjoco.training.async_video import AsyncVideoManager
    from dexjoco.training.wandb_logging import init_wandb_run

    class IsolatedGpuOnPolicyRunner(DexJocoOnPolicyRunner):
        """Keep torchrun ranks while every worker exposes logical cuda:0 only."""

        def _configure_multi_gpu(self) -> None:
            self.gpu_world_size = int(os.environ.get("WORLD_SIZE", "1"))
            self.is_distributed = self.gpu_world_size > 1
            self.gpu_local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            self.gpu_global_rank = int(os.environ.get("RANK", "0"))
            if not self.is_distributed:
                self.multi_gpu_cfg = None
                return
            if self.device != "cuda:0":
                raise ValueError(
                    "An isolated RSL-RL worker must use its logical cuda:0 device"
                )
            if not 0 <= self.gpu_local_rank < self.gpu_world_size:
                raise ValueError("LOCAL_RANK must be within WORLD_SIZE")
            if not 0 <= self.gpu_global_rank < self.gpu_world_size:
                raise ValueError("RANK must be within WORLD_SIZE")
            self.multi_gpu_cfg = {
                "global_rank": self.gpu_global_rank,
                "local_rank": self.gpu_local_rank,
                "world_size": self.gpu_world_size,
            }
            torch.cuda.set_device(0)
            torch.distributed.init_process_group(
                backend="nccl",
                rank=self.gpu_global_rank,
                world_size=self.gpu_world_size,
            )

    rank_device = select_rank_device(context, jax.devices("gpu"))
    jax.config.update("jax_default_device", rank_device)
    torch.cuda.set_device(0)
    wp.config.kernel_cache_dir = str(cfg.simulation.gpu.kernel_cache_dir)
    environment_config = OmegaConf.to_container(cfg.environment, resolve=True)
    simulation_config = OmegaConf.to_container(cfg.simulation, resolve=True)
    raw_env = SingleArmInsertMjxEnv(
        environment_config=environment_config,
        simulation_config=simulation_config,
        policy_config=OmegaConf.to_container(cfg.policy, resolve=True),
    )
    env = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        int(cfg.simulation.gpu.num_envs_per_device),
        int(cfg.training.seed) + context.global_rank,
        raw_env._config.episode_length,
        raw_env._config.action_repeat,
        device_rank=0,
    )
    # Both frameworks see the worker's selected physical GPU as logical cuda:0.
    env.device = "cuda:0"
    # Playground 0.2's wrapper predates RSL-RL 3.2's logger contract.
    env.cfg = resolved_config(cfg)["environment"]
    env = NormalizedRewardEnv(
        env,
        enabled=bool(cfg.normalization.norm_reward),
        gamma=float(cfg.algorithm.gamma),
        clip_reward=float(cfg.normalization.clip_reward),
    )
    wandb_run = (
        init_wandb_run(cfg, run_dir, resume=bool(cfg.run.resume))
        if context.is_primary
        else None
    )
    video_manager = (
        AsyncVideoManager(
            run_dir=run_dir,
            repository_root=ROOT,
            config=cfg.eval_video,
            enabled=bool(cfg.eval_video.enabled),
        )
        if context.is_primary
        else None
    )
    def _train_runner() -> None:
        runner = IsolatedGpuOnPolicyRunner(
            env,
            train_cfg,
            str(run_dir),
            device="cuda:0",
            wandb_run=wandb_run,
            video_manager=video_manager,
        )
        if not context.is_primary:
            # RSL-RL 3.2 otherwise lets every rank write the same model file.
            runner.save = lambda *_args, **_kwargs: None
        if resume_checkpoint is not None:
            runner.load(str(resume_checkpoint), map_location="cuda:0")
        if video_manager is not None:
            video_manager.start()
        completed = runner.current_learning_iteration if resume_checkpoint else 0
        remaining = max(0, int(train_cfg["max_iterations"]) - completed)
        if remaining:
            runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)

    _run_training_body(
        _train_runner,
        video_manager=video_manager,
        wandb_run=wandb_run,
        distributed=torch.distributed,
        drain_video_on_exit=bool(cfg.eval_video.drain_on_exit),
    )
    return run_dir


@hydra.main(version_base="1.3", config_path="../configs/single_arm_insert", config_name="train")
def main(cfg: DictConfig) -> None:
    train(structure_single_arm_config("train", cfg))


if __name__ == "__main__":
    main()
