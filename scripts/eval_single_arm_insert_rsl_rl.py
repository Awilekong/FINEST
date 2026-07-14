from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

import hydra  # noqa: E402
import numpy as np  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402
import torch  # noqa: E402

from dexjoco.training.gpu_evaluation import (  # noqa: E402
    aggregate_episode_metrics,
    allocate_episode_seeds,
    resolve_evaluation_checkpoint,
)
from dexjoco.training.policy_export import export_recurrent_actor  # noqa: E402
from dexjoco.training.rsl_rl import build_rsl_rl_config  # noqa: E402
from dexjoco.training.single_arm_insert_config import (  # noqa: E402
    resolved_config,
    structure_single_arm_config,
)


def _jax_to_torch(value: Any) -> torch.Tensor:
    return torch.utils.dlpack.from_dlpack(value)


def _load_training_config(run_dir: Path) -> DictConfig:
    params_path = run_dir / "params.yaml"
    if not params_path.is_file():
        raise FileNotFoundError(f"Missing training configuration: {params_path}")
    cfg = structure_single_arm_config("train", OmegaConf.load(params_path))
    if str(cfg.simulation.backend) != "mjx_warp":
        raise ValueError("GPU evaluation requires an MJX-Warp training run")
    return cfg


def _render_trajectory(raw_env: Any, trajectory: list[Any], output_dir: Path, cameras: list[str]) -> None:
    if not trajectory:
        return
    import imageio.v2 as imageio

    for camera in cameras:
        frames = raw_env.render(trajectory, camera=camera, height=480, width=640)
        with imageio.get_writer(
            output_dir / f"rollout_{camera}.mp4",
            fps=1.0 / raw_env.dt,
        ) as writer:
            for frame in frames:
                writer.append_data(np.asarray(frame))


def _cpu_verification(
    *,
    training_cfg: DictConfig,
    actor_path: Path,
    metadata_path: Path,
    episodes: int,
    max_steps: int,
    seed: int,
) -> tuple[dict[str, float | int], list[dict[str, object]]]:
    from train_single_arm_insert_sb3 import _make_single_env

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    policy = torch.jit.load(str(actor_path), map_location="cpu").eval()
    environment = resolved_config(training_cfg)["environment"]
    policy_config = resolved_config(training_cfg)["policy"]
    records = []
    for episode_seed in allocate_episode_seeds(seed, episodes):
        env = _make_single_env(
            seed=episode_seed,
            camera_keys=(),
            render_mode=None,
            environment_config=environment,
            policy_config=policy_config,
        )()
        try:
            observation, _ = env.reset(seed=episode_seed)
            hidden = torch.zeros(
                int(metadata["recurrent_num_layers"]),
                1,
                int(metadata["recurrent_hidden_size"]),
            )
            cell = torch.zeros_like(hidden)
            episode_return = 0.0
            success = False
            invalid = False
            length = 0
            for length in range(1, max_steps + 1):
                actor_observation = (
                    observation["policy"]
                    if isinstance(observation, dict)
                    else observation
                )
                tensor = torch.as_tensor(actor_observation, dtype=torch.float32).unsqueeze(0)
                with torch.inference_mode():
                    action, hidden, cell = policy(tensor, hidden, cell)
                observation, reward, terminated, truncated, info = env.step(
                    action.clamp(-1.0, 1.0).squeeze(0).numpy()
                )
                episode_return += float(reward)
                success = success or bool(info.get("succeed", False))
                invalid = invalid or bool(info.get("invalid_physics", False))
                if terminated or truncated:
                    break
            records.append(
                {
                    "seed": episode_seed,
                    "success": success,
                    "invalid_physics": invalid,
                    "return": episode_return,
                    "length": length,
                }
            )
        finally:
            env.close()
    return aggregate_episode_metrics(records), records


def evaluate(cfg: DictConfig) -> Path:
    if str(cfg.simulation.backend) != "mjx_warp":
        raise ValueError("Set simulation.backend=mjx_warp for GPU evaluation")
    run_dir = Path(str(cfg.gpu_eval.run_dir)).expanduser().resolve()
    if not str(cfg.gpu_eval.run_dir):
        raise ValueError("gpu_eval.run_dir is required")
    checkpoint = resolve_evaluation_checkpoint(run_dir, cfg.gpu_eval.checkpoint)
    training_cfg = _load_training_config(run_dir)
    output_dir = (
        Path(str(cfg.gpu_eval.output_dir)).expanduser().resolve()
        if cfg.gpu_eval.output_dir
        else run_dir / "gpu_eval" / checkpoint.stem
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    import jax
    import warp as wp
    from mujoco_playground import wrapper_torch
    from dexjoco.sim.mjx.single_arm_insert import SingleArmInsertMjxEnv
    from dexjoco.training.rsl_rl_extensions import DexJocoOnPolicyRunner

    wp.config.kernel_cache_dir = str(training_cfg.simulation.gpu.kernel_cache_dir)
    raw_env = SingleArmInsertMjxEnv(
        environment_config=OmegaConf.to_container(training_cfg.environment, resolve=True),
        simulation_config=OmegaConf.to_container(training_cfg.simulation, resolve=True),
        policy_config=OmegaConf.to_container(training_cfg.policy, resolve=True),
    )
    num_envs = int(cfg.gpu_eval.num_envs)
    max_steps = int(cfg.gpu_eval.max_steps)
    env = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_envs,
        int(cfg.gpu_eval.seed),
        max_steps,
        1,
        device_rank=0,
    )
    env.cfg = resolved_config(training_cfg)["environment"]
    rsl_cfg = build_rsl_rl_config(training_cfg)
    runner = DexJocoOnPolicyRunner(env, rsl_cfg, log_dir=None, device="cuda:0")
    runner.load(str(checkpoint), load_optimizer=False, map_location="cuda:0")
    policy = runner.alg.policy
    policy.eval()

    actor_path = output_dir / "actor.ts"
    metadata_path = export_recurrent_actor(
        policy,
        actor_path,
        checkpoint_path=checkpoint,
        observation_key="state",
    )
    policy.to("cuda:0")
    observations = env.get_observations().to("cuda:0")
    episode_returns = torch.zeros(num_envs, device="cuda:0")
    episode_lengths = torch.zeros(num_envs, dtype=torch.int32, device="cuda:0")
    success_seen = torch.zeros(num_envs, dtype=torch.bool, device="cuda:0")
    invalid_seen = torch.zeros(num_envs, dtype=torch.bool, device="cuda:0")
    records: list[dict[str, object]] = []
    trajectory = []
    capture_trajectory = int(cfg.gpu_eval.render_episodes) > 0
    max_vector_steps = math.ceil(int(cfg.gpu_eval.episodes) / num_envs) * max_steps * 2
    for _ in range(max_vector_steps):
        # RSL-RL resets recurrent state in-place after a done.  no_grad keeps
        # those hidden tensors mutable, unlike inference_mode tensors.
        with torch.no_grad():
            actions = policy.act_inference(observations)
        observations, rewards, dones, _ = env.step(actions)
        observations = observations.to("cuda:0")
        rewards = rewards.to("cuda:0")
        dones = dones.to("cuda:0")
        episode_returns += rewards
        episode_lengths += 1
        success_seen |= _jax_to_torch(env.env_state.metrics["success"]).bool()
        invalid_seen |= _jax_to_torch(env.env_state.metrics["invalid_physics"]).bool()
        if capture_trajectory:
            trajectory.append(jax.tree_util.tree_map(lambda value: value[0], env.env_state))
            capture_trajectory = not bool(dones[0])
        policy.reset(dones)
        for index in dones.nonzero(as_tuple=False).flatten().tolist():
            if len(records) >= int(cfg.gpu_eval.episodes):
                break
            records.append(
                {
                    "success": bool(success_seen[index]),
                    "invalid_physics": bool(invalid_seen[index]),
                    "return": float(episode_returns[index]),
                    "length": int(episode_lengths[index]),
                }
            )
            episode_returns[index] = 0.0
            episode_lengths[index] = 0
            success_seen[index] = False
            invalid_seen[index] = False
        if len(records) >= int(cfg.gpu_eval.episodes):
            break
    if len(records) < int(cfg.gpu_eval.episodes):
        raise RuntimeError("GPU evaluation did not finish the requested episodes")

    gpu_metrics = aggregate_episode_metrics(records)
    result: dict[str, Any] = {
        "backend": "mjx_warp",
        "checkpoint": str(checkpoint),
        "episode_seeds": allocate_episode_seeds(
            int(cfg.gpu_eval.seed), int(cfg.gpu_eval.episodes)
        ),
        "gpu": gpu_metrics,
    }
    verification = cfg.gpu_eval.cpu_verification
    if bool(verification.enabled):
        cpu_metrics, cpu_records = _cpu_verification(
            training_cfg=training_cfg,
            actor_path=actor_path,
            metadata_path=metadata_path,
            episodes=int(verification.episodes),
            max_steps=max_steps,
            seed=int(cfg.gpu_eval.seed),
        )
        gap = abs(float(gpu_metrics["success_rate"]) - float(cpu_metrics["success_rate"])) * 100.0
        result["cpu_verification"] = cpu_metrics
        result["cpu_release_records"] = cpu_records
        result["success_gap_percentage_points"] = gap
        result["cpu_verification_passed"] = gap <= float(
            verification.max_success_gap_percentage_points
        )
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if trajectory:
        _render_trajectory(raw_env, trajectory, output_dir, list(cfg.gpu_eval.cameras))
    return output_dir


@hydra.main(version_base="1.3", config_path="../configs/single_arm_insert", config_name="eval")
def main(cfg: DictConfig) -> None:
    output_dir = evaluate(structure_single_arm_config("eval", cfg))
    print(output_dir)


if __name__ == "__main__":
    main()
