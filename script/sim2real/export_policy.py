"""Export an MJLab checkpoint as a simulator-free TorchScript policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

from envs.rl.mjlab.model import LayerNormRNNModel
from sim2real.contract import INSERTION_DEPLOYMENT_CONTRACT
from sim2real.numpy_policy import (
    NUMPY_POLICY_FORMAT,
    NumpyRecurrentPolicy,
    save_numpy_policy,
)
from sim2real.policy_artifact import (
    StatefulRecurrentActor,
    VecNormalizedRecurrentPolicy,
    save_policy_artifact,
    sha256_file,
)


def _actor_from_checkpoint(checkpoint: dict[str, Any]) -> LayerNormRNNModel:
    sample = TensorDict(
        {"actor": torch.zeros(1, INSERTION_DEPLOYMENT_CONTRACT.observation_dim)},
        batch_size=[1],
    )
    actor = LayerNormRNNModel(
        sample,
        {"actor": ["actor"]},
        "actor",
        INSERTION_DEPLOYMENT_CONTRACT.action_dim,
        hidden_dims=(512, 128, 64),
        activation="elu",
        obs_normalization=False,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "log",
        },
        rnn_type="lstm",
        rnn_hidden_dim=1_024,
        rnn_num_layers=2,
        layer_norm_enabled=True,
        output_init_gain=0.01,
    )
    actor.load_state_dict(checkpoint["actor_state_dict"], strict=True)
    return actor.eval()


def _normalization(checkpoint: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, float, float, float]:
    try:
        state = checkpoint["infos"]["vecnormalize"]
        actor = state["obs_rms"]["actor"]
    except (KeyError, TypeError) as exc:
        raise ValueError("checkpoint is missing actor VecNormalize state") from exc
    if state.get("norm_obs") is not True:
        raise ValueError("checkpoint actor observations were not normalized")
    mean = actor["mean"].detach().cpu()
    variance = actor["var"].detach().cpu()
    if mean.shape != (INSERTION_DEPLOYMENT_CONTRACT.observation_dim,):
        raise ValueError(f"unexpected actor normalization shape: {tuple(mean.shape)}")
    return (
        mean,
        variance,
        float(state["epsilon"]),
        float(state["clip_obs"]),
        float(actor["count"].item()),
    )


def _parity_check(
    scripted: torch.jit.ScriptModule,
    reference: torch.nn.Module,
    mean: torch.Tensor,
    variance: torch.Tensor,
    epsilon: float,
    clip: float,
    *,
    seed: int = 20260728,
    steps: int = 32,
) -> float:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    scripted.reset()
    reference.reset()
    maximum_error = 0.0
    with torch.inference_mode():
        for _ in range(steps):
            observation = torch.randn(
                1,
                INSERTION_DEPLOYMENT_CONTRACT.observation_dim,
                generator=generator,
            )
            normalized = ((observation - mean.float()) / torch.sqrt(
                variance.float() + epsilon
            )).clamp(-clip, clip)
            expected = reference(normalized)
            actual = scripted(observation)
            maximum_error = max(
                maximum_error,
                float(torch.max(torch.abs(expected - actual)).item()),
            )
    return maximum_error


def export_policy(checkpoint_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    checkpoint_file = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("MJLab checkpoint root must be a dictionary")
    actor = _actor_from_checkpoint(checkpoint)
    mean, variance, epsilon, clip, normalization_count = _normalization(checkpoint)
    deterministic_output = actor.distribution.as_deterministic_output_module()
    deployment_actor = StatefulRecurrentActor(
        actor.rnn.rnn,
        actor.layer_norm,
        actor.mlp,
        deterministic_output,
    )
    eager = VecNormalizedRecurrentPolicy(
        deployment_actor,
        mean,
        variance,
        epsilon=epsilon,
        clip=clip,
    ).eval()
    scripted = torch.jit.script(eager)
    maximum_error = _parity_check(
        scripted,
        actor.as_jit(),
        mean,
        variance,
        epsilon,
        clip,
    )
    if maximum_error > 1.0e-6:
        raise RuntimeError(f"TorchScript parity error is too large: {maximum_error:.9g}")

    contract = INSERTION_DEPLOYMENT_CONTRACT
    metadata = {
        "format": "insertjoco.mjlab.torchscript.v1",
        "checkpoint_sha256": sha256_file(checkpoint_file),
        "checkpoint_iteration": int(checkpoint["iter"]),
        "contract_id": contract.contract_id,
        "control_rate_hz": contract.control_rate_hz,
        "observation_dim": contract.observation_dim,
        "observation_order": list(contract.observation_order),
        "observation_sizes": list(contract.observation_sizes),
        "action_dim": contract.action_dim,
        "position_step_m": list(contract.position_step_m),
        "rotation_step_rad": list(contract.rotation_step_rad),
        "policy_workspace_half_extent_m": list(
            contract.policy_workspace_half_extent_m
        ),
        "action_ema_alpha": contract.action_ema_alpha,
        "wrench_ema_alpha": contract.wrench_ema_alpha,
        "normalization_count": normalization_count,
        "normalization_epsilon": epsilon,
        "normalization_clip": clip,
        "parity_max_abs_error": maximum_error,
    }
    output = save_policy_artifact(scripted, output_path, metadata)
    metadata["artifact_path"] = str(output)
    metadata["artifact_sha256"] = sha256_file(output)
    return metadata


def _numpy_arrays(
    checkpoint: dict[str, Any], mean: torch.Tensor, variance: torch.Tensor
) -> dict[str, np.ndarray]:
    state = checkpoint["actor_state_dict"]
    arrays: dict[str, np.ndarray] = {
        "observation_mean": mean.float().numpy(),
        "observation_variance": variance.float().numpy(),
        "layer_norm_weight": state["layer_norm.weight"].cpu().numpy(),
        "layer_norm_bias": state["layer_norm.bias"].cpu().numpy(),
    }
    for layer in range(2):
        for field in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            arrays[f"lstm_{layer}_{field}"] = (
                state[f"rnn.rnn.{field}_l{layer}"].cpu().numpy()
            )
    for index, source_index in enumerate((0, 2, 4, 6)):
        arrays[f"mlp_{index}_weight"] = state[f"mlp.{source_index}.weight"].cpu().numpy()
        arrays[f"mlp_{index}_bias"] = state[f"mlp.{source_index}.bias"].cpu().numpy()
    return arrays


def _numpy_parity_check(
    policy: NumpyRecurrentPolicy,
    reference: torch.nn.Module,
    mean: torch.Tensor,
    variance: torch.Tensor,
    epsilon: float,
    clip: float,
    *,
    seed: int = 20260728,
    steps: int = 32,
) -> float:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    policy.reset()
    reference.reset()
    maximum_error = 0.0
    with torch.inference_mode():
        for _ in range(steps):
            observation = torch.randn(
                1,
                INSERTION_DEPLOYMENT_CONTRACT.observation_dim,
                generator=generator,
            )
            normalized = ((observation - mean.float()) / torch.sqrt(
                variance.float() + epsilon
            )).clamp(-clip, clip)
            expected = reference(normalized).squeeze(0).numpy()
            actual = policy(observation.squeeze(0).numpy())
            maximum_error = max(
                maximum_error, float(np.max(np.abs(expected - actual)))
            )
    return maximum_error


def export_numpy_policy(
    checkpoint_path: str | Path, output_path: str | Path
) -> dict[str, Any]:
    checkpoint_file = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    actor = _actor_from_checkpoint(checkpoint)
    mean, variance, epsilon, clip, normalization_count = _normalization(checkpoint)
    contract = INSERTION_DEPLOYMENT_CONTRACT
    metadata = {
        "format": NUMPY_POLICY_FORMAT,
        "checkpoint_sha256": sha256_file(checkpoint_file),
        "checkpoint_iteration": int(checkpoint["iter"]),
        "contract_id": contract.contract_id,
        "control_rate_hz": contract.control_rate_hz,
        "observation_dim": contract.observation_dim,
        "observation_order": list(contract.observation_order),
        "observation_sizes": list(contract.observation_sizes),
        "action_dim": contract.action_dim,
        "position_step_m": list(contract.position_step_m),
        "rotation_step_rad": list(contract.rotation_step_rad),
        "policy_workspace_half_extent_m": list(
            contract.policy_workspace_half_extent_m
        ),
        "action_ema_alpha": contract.action_ema_alpha,
        "wrench_ema_alpha": contract.wrench_ema_alpha,
        "normalization_count": normalization_count,
        "normalization_epsilon": epsilon,
        "normalization_clip": clip,
        "recurrent_hidden_size": 1_024,
        "recurrent_num_layers": 2,
    }
    arrays = _numpy_arrays(checkpoint, mean, variance)
    policy = NumpyRecurrentPolicy(arrays, metadata)
    maximum_error = _numpy_parity_check(
        policy, actor.as_jit(), mean, variance, epsilon, clip
    )
    if maximum_error > 2.0e-5:
        raise RuntimeError(
            f"NumPy policy parity error is too large: {maximum_error:.9g}"
        )
    metadata["parity_max_abs_error"] = maximum_error
    output = save_numpy_policy(output_path, arrays, metadata)
    metadata["artifact_path"] = str(output)
    metadata["artifact_sha256"] = sha256_file(output)
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata-output")
    parser.add_argument("--numpy-output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata: dict[str, Any] = {
        "torchscript": export_policy(args.checkpoint, args.output)
    }
    if args.numpy_output:
        metadata["numpy"] = export_numpy_policy(args.checkpoint, args.numpy_output)
    rendered = json.dumps(metadata, indent=2, sort_keys=True)
    if args.metadata_output:
        metadata_path = Path(args.metadata_output).expanduser().resolve()
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
