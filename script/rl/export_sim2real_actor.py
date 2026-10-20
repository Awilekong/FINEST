"""Export a trained Sim2Real MJLab LSTM actor and immutable manifest."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

from envs.deployment.sim2real_insert.export import export_actor
from envs.rl.mjlab.config import load_run_config, task_config
from envs.rl.mjlab.env import (
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)
from envs.rl.mjlab.inference import MjlabInferencePolicy
from envs.rl.mjlab.layout import latest_checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--qualification-summary", type=Path)
    parser.add_argument("--device", default="cuda:0")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    config = load_run_config(run_dir)
    if config["environment"]["task_id"] != "sim2real_insert":
        raise ValueError("Only sim2real_insert checkpoints can use this exporter")
    checkpoint = (
        args.checkpoint.expanduser().resolve()
        if args.checkpoint is not None
        else latest_checkpoint(run_dir)
    )
    qualification = None
    if args.qualification_summary is not None:
        summary_path = args.qualification_summary.expanduser().resolve()
        qualification = json.loads(summary_path.read_text(encoding="utf-8"))
        qualified_checkpoint = Path(str(qualification.get("checkpoint", ""))).resolve()
        if qualified_checkpoint != checkpoint:
            raise ValueError(
                "Qualification summary checkpoint does not match the exported checkpoint"
            )
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("MJLab actor export requires a CUDA-capable training environment")
    torch.cuda.set_device(device)
    if device.index is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(device.index)
    configure_torch_backends()
    env_cfg = make_single_arm_insert_env_cfg(
        task_config(config, evaluation=True), num_envs=1, seed=0
    )
    environment = ForceBenchManagerBasedRlEnv(cfg=env_cfg, device=str(device))
    wrapped_env = RslRlVecEnvWrapper(environment, clip_actions=1.0)
    policy = MjlabInferencePolicy(
        env=wrapped_env,
        config=config,
        device=str(device),
        checkpoint_path=checkpoint,
    )
    try:
        normalizer = policy.runner.env.obs_rms["actor"]
        actor = policy.model.as_jit().cpu().eval()
        actor_path, manifest_path = export_actor(
            actor=actor,
            observation_mean=normalizer.mean.cpu(),
            observation_variance=normalizer.var.cpu(),
            normalization_epsilon=float(policy.runner.env.epsilon),
            normalization_clip=float(policy.runner.env.clip_obs),
            config=config,
            asset_id=str(config["environment"]["asset_id"]),
            shape=str(config["environment"]["sim2real"]["shape"]),
            output_path=args.output,
            source_checkpoint_path=checkpoint,
            qualification=qualification,
        )
    finally:
        wrapped_env.close()
    print(f"actor={actor_path}\nmanifest={manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
