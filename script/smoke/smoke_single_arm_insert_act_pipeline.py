#!/usr/bin/env python3
"""Run a real MuJoCo collect-convert-train ACT smoke pipeline.

The generated SB3 expert deliberately starts from a valid inserted pose and
outputs a fixed nonzero action. This verifies real environment, video, Zarr,
HDF5, and optimizer integration; it is not a policy-quality benchmark.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
from pathlib import Path

from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation  # noqa: F401

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.collection import collect_expert_dataset  # noqa: E402
from finest_runtime import output_root  # noqa: E402
from benchmark.evaluation import evaluate_policy  # noqa: E402
from benchmark.terminal import CollectionTerminal  # noqa: E402
from benchmark.terminal import EvaluationTerminal  # noqa: E402
from benchmark.common import atomic_write_json  # noqa: E402
from policy.ACT.conversion import convert_dataset  # noqa: E402
from policy.ACT.terminal import ConversionTerminal  # noqa: E402
from policy.ACT.terminal import TrainingTerminal  # noqa: E402
from policy.ACT.deploy_policy import build_policy_server  # noqa: E402
from policy.ACT.training import train_act  # noqa: E402
from policy.ACT.config import load_config  # noqa: E402
from policy.checkpoint_manifest import package_checkpoint  # noqa: E402
from envs.rl.sb3.config import (  # noqa: E402
    compose_single_arm_config,
    resolved_config,
)
from envs.rl.sb3.environment import make_single_arm_vec_env  # noqa: E402
from envs.rl.sb3.policies import (  # noqa: E402
    AsymmetricActorCriticPolicy,
)


def _validation_environment_config() -> dict:
    config = resolved_config(compose_single_arm_config("train"))
    config["training"]["num_envs"] = 1
    config["training"]["vec_env"] = "dummy"
    config["training"]["total_timesteps"] = 2
    config["eval_video"]["evaluations_per_training"] = 1
    config["algorithm"]["n_steps"] = 2
    config["algorithm"]["batch_size"] = 2
    config["policy"]["recurrent"]["enabled"] = False
    config["policy"]["actor_layers"] = [1]
    config["policy"]["critic_layers"] = [1]
    config["normalization"]["norm_obs"] = False
    config["normalization"]["norm_reward"] = False
    reset = config["environment"]["randomization"]["reset"]
    for field in reset.values():
        field["enabled"] = False
    reset["hand_position"].update(
        {"enabled": True, "low": [0.0, 0.0, -0.06], "high": [0.0, 0.0, -0.06]}
    )
    config["environment"]["observation_noise"]["enabled"] = False
    return config


def _write_validation_expert(directory: Path) -> Path:
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize

    source = _validation_environment_config()
    directory.mkdir(parents=True)
    OmegaConf.save(config=OmegaConf.create(source), f=directory / "params.yaml")
    raw_vec = make_single_arm_vec_env(
        num_envs=1,
        seed=0,
        vec_env="dummy",
        camera_keys=("front",),
        render_mode=None,
        environment_config=source["environment"],
        policy_config=source["policy"],
    )
    vec = VecNormalize(raw_vec, norm_obs=False, norm_reward=False)
    try:
        model = PPO(
            AsymmetricActorCriticPolicy,
            vec,
            n_steps=2,
            batch_size=2,
            n_epochs=1,
            policy_kwargs={
                "net_arch": {"pi": [], "vf": []},
                "activation_fn": torch.nn.ELU,
            },
            device="cpu",
            seed=0,
            verbose=0,
        )
        with torch.no_grad():
            model.policy.action_net.weight.zero_()
            model.policy.action_net.bias.copy_(
                torch.tensor([0.02, -0.02, 0.0, 0.03, -0.03, 0.02])
            )
        model.save(directory / "model")
        vec.save(directory / "vecnormalize.pkl")
    finally:
        vec.close()
    return directory / "model.zip"


def run_smoke(output_root: Path) -> dict:
    output_root = output_root.resolve()
    if output_root.is_relative_to(ROOT):
        raise ValueError("Smoke outputs must be outside the source checkout")
    if output_root.exists():
        raise FileExistsError(f"Smoke output already exists: {output_root}")

    checkpoint = _write_validation_expert(output_root / "expert")
    raw_base = output_root / "raw"
    dataset_name = "real_mujoco_smoke"
    collection_config = {
        "expert": {
            "checkpoint": str(checkpoint),
            "device": "cpu",
            "deterministic": True,
        },
        "collection": {
            "dataset_name": dataset_name,
            "demonstration_mode": "insert_only",
            "camera_keys": ["front", "wrist"],
            "output_dir": str(raw_base),
            "target_success_episodes": 1,
            "seed_start": 700000,
            "max_steps_per_attempt": 10,
            "stable_success_steps": 3,
            "max_attempts": 1,
            "resume": True,
            "num_workers": 1,
            "egl_device_ids": [0],
            "torch_num_threads": 1,
        },
        "storage": {"video_crf": 28, "video_profile": "high"},
    }
    collect_terminal = CollectionTerminal()
    try:
        raw_dataset = collect_expert_dataset(
            collection_config,
            event_callback=collect_terminal,
        )
    finally:
        collect_terminal.close()

    processed = output_root / "processed/ACT/regular_insert/sb3/smoke/1"
    convert_terminal = ConversionTerminal()
    try:
        conversion = convert_dataset(
            raw_dataset,
            processed,
            train_ratio=1.0,
            split_seed=42,
            compression_level=1,
            event_callback=convert_terminal,
        )
    finally:
        convert_terminal.close()

    import h5py
    import zarr

    episode = raw_dataset / "success" / "episode_000000"
    replay = zarr.open_group(str(episode / "replay.zarr"), mode="r")
    teacher = np.asarray(replay["data/expert_action_command"], dtype=np.float32)
    applied = np.asarray(replay["data/applied_action"], dtype=np.float32)
    meta = json.loads((episode / "meta.json").read_text(encoding="utf-8"))
    expected = []
    previous = np.zeros(6, dtype=np.float32)
    alpha = float(meta["action_ema_factor"])
    for command in teacher:
        previous = alpha * command + (1.0 - alpha) * previous
        expected.append(previous.copy())
    expected_array = np.stack(expected)
    np.testing.assert_allclose(applied, expected_array, atol=1.0e-6)
    with h5py.File(processed / "episodes" / "episode_000000.hdf5", "r") as root:
        demonstration = np.asarray(replay["data/demonstration_action"])
        np.testing.assert_allclose(root["action"][:], demonstration[: len(root["action"])])

    training_config = {
        "task_mode": "insert_only",
        "experiment": {
            "name": "act-v3-real-smoke",
            "seed": 0,
            "device": "cuda:0" if torch.cuda.is_available() else "cpu",
            "output_dir": str(output_root / "training"),
        },
        "dataset": {"directory": str(processed)},
        "model": {
            "chunk_size": 2,
            "hidden_dim": 32,
            "feedforward_dim": 64,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "heads": 4,
            "dropout": 0.0,
            "latent_dim": 32,
            "kl_weight": 1.0,
            "pretrained_backbone": False,
        },
        "optimization": {
            "learning_rate": 1.0e-4,
            "backbone_learning_rate": 1.0e-4,
            "weight_decay": 1.0e-4,
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 1,
        },
        "training": {
            "precision": "fp32",
            "num_workers": 0,
            "max_optimizer_steps": 1,
            "checkpoint_every_steps": 1,
            "validation_every_steps": 1,
            "log_every_steps": 1,
        },
        "wandb": {
            "enabled": False,
            "project": "single_arm_insert_act",
            "mode": "disabled",
            "entity": None,
        },
    }
    training_output = train_act(
        training_config,
        event_callback=TrainingTerminal(),
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = int(listener.getsockname()[1])
    dataset_metadata = json.loads((processed / "dataset_meta.json").read_text())
    packaged = package_checkpoint(
        policy_name="act", native_weight=training_output / "checkpoints/last.ckpt",
        run_directory=training_output, training_config=training_config,
        dataset_metadata=dataset_metadata, prediction_horizon=2,
        observation_requirements={
            "state_fields": ["eef_pos", "eef_quat_wxyz", "wrist_wrench_processed", "gripper_width"],
            "image_fields": ["front", "wrist"],
        },
    )
    serve_config = load_config(ROOT / "policy/ACT/deploy_policy.yaml")
    serve_config["policy"].update(checkpoint=str(packaged), device="cpu")
    serve_config["server"].update(host="127.0.0.1", port=port)
    server = build_policy_server(serve_config)
    stop = threading.Event()
    server_thread = threading.Thread(
        target=server.serve_until,
        args=(stop,),
        daemon=True,
    )
    server_thread.start()
    try:
        evaluation = evaluate_policy(
            {
                "policy_endpoint": {
                    "host": "127.0.0.1",
                    "port": port,
                    "connect_timeout_s": 30.0,
                    "request_timeout_s": 60.0,
                    "inference_timeout_s": 60.0,
                },
                "benchmark": {
                    "backend": "cpu_sb3",
                    "device": "cpu",
                    "profile": "sb3/smoke",
                    "environment_config": {**dataset_metadata["environment_config"], "task_mode": "insert_only"},
                    "camera_keys": ["front", "wrist"],
                },
                "evaluation": {
                    "seed_start": 710000,
                    "episodes": 1,
                    "max_candidate_seeds": 10,
                    "max_steps": 3,
                    "stable_success_steps": 1,
                    "stop_on_stable_success": False,
                    "save_videos": False,
                    "video_crf": 28,
                    "output_dir": str(output_root / "evaluation"),
                    "resume": False,
                },
            },
            event_callback=EvaluationTerminal(),
        )
    finally:
        stop.set()
        server_thread.join(timeout=10.0)
    if server_thread.is_alive():
        raise RuntimeError("ACT smoke policy server did not stop")
    result = {
        "kind": "real_mujoco_operational_smoke",
        "policy_quality_benchmark": False,
        "raw_dataset": str(raw_dataset),
        "converted_dataset": str(processed),
        "converted_episodes": int(conversion["episode_count"]),
        "converted_steps": int(conversion["total_steps"]),
        "verified_action_target": "demonstration_action_7d",
        "max_action_target_error": float(np.max(np.abs(applied - expected_array))),
        "training_output": str(training_output),
        "checkpoint": str(packaged),
        "evaluation": evaluation,
        "verified_evaluation_action_processing": "no_clip_no_ema_sequential_chunk",
    }
    atomic_write_json(output_root / "smoke_summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=output_root() / "single_arm_insert_act_real_smoke",
    )
    args = parser.parse_args()
    result = run_smoke(args.output_root)
    print("\n" + json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
