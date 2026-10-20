"""Deterministic TorchScript export and manifest generation."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from envs.assets import load_insert_asset
from envs.tasks.sim2real_insert.contract import SIM2REAL_INSERT_CONTRACT_V1


class NormalizedLstmActor(nn.Module):
    """Stateful actor with the training observation normalizer embedded."""

    def __init__(
        self,
        actor: nn.Module,
        mean: torch.Tensor,
        variance: torch.Tensor,
        *,
        epsilon: float,
        clip: float,
    ) -> None:
        super().__init__()
        self.actor = actor
        self.register_buffer("observation_mean", mean.float().reshape(1, -1))
        self.register_buffer("observation_variance", variance.float().reshape(1, -1))
        self.epsilon = float(epsilon)
        self.clip = float(clip)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        normalized = (observation - self.observation_mean) / torch.sqrt(
            self.observation_variance + self.epsilon
        )
        output = self.actor(normalized.clamp(-self.clip, self.clip))
        # MJLab's exportable recurrent model shares one implementation with
        # its ONNX path, so TorchScript retains a Tensor-or-state-tuple return
        # annotation even though the deployment instance always returns only
        # the action tensor. Refine that union here and fail closed if a future
        # actor accidentally exposes the ONNX interface.
        if torch.jit.isinstance(output, torch.Tensor):
            return output
        raise RuntimeError("Deployment actor returned recurrent ONNX state")

    @torch.jit.export
    def reset(self) -> None:
        self.actor.reset()


def config_sha256(config: Mapping[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(
    *,
    config: Mapping[str, Any],
    asset_id: str,
    shape: str,
    observation_mean: torch.Tensor,
    observation_variance: torch.Tensor,
    normalization_epsilon: float,
    normalization_clip: float,
) -> dict[str, Any]:
    asset = load_insert_asset(asset_id)
    if asset.shape != shape:
        raise ValueError("Export shape must match the selected insertion asset")
    square_yaw_tolerance_rad = (
        None
        if asset.phase_tolerance_deg is None
        else math.radians(float(asset.phase_tolerance_deg))
    )
    safety = config.get("environment", {}).get("sim2real", {}).get("safety", {})
    return {
        "contract_id": SIM2REAL_INSERT_CONTRACT_V1.contract_id,
        "asset_id": str(asset_id),
        "task": str(shape),
        "actor_observation_dim": SIM2REAL_INSERT_CONTRACT_V1.actor_observation_dim,
        "field_order": list(SIM2REAL_INSERT_CONTRACT_V1.policy_observation_order),
        "normalization": {
            "mean": observation_mean.detach().cpu().double().tolist(),
            "variance": observation_variance.detach().cpu().double().tolist(),
            "epsilon": float(normalization_epsilon),
            "clip": float(normalization_clip),
        },
        "action": {
            "order": ["x", "y", "z", "roll", "pitch", "yaw"],
            "position_scale_m": list(
                SIM2REAL_INSERT_CONTRACT_V1.position_action_scale_m
            ),
            "rotation_scale_rad": list(
                SIM2REAL_INSERT_CONTRACT_V1.rotation_action_scale_rad
            ),
            "reference": SIM2REAL_INSERT_CONTRACT_V1.action_reference,
            "ema_alpha": SIM2REAL_INSERT_CONTRACT_V1.action_ema_alpha,
            "yaw_masked": shape == "circle",
        },
        "deployment": {
            "control_frequency_hz": 50,
            "wrench_ema_alpha": 0.25,
            "wrench_deadzone": [0.1, 0.1, 0.1, 0.02, 0.02, 0.02],
            "tcp_to_peg_tip_m": 0.06,
            "tcp_to_peg_quaternion_wxyz": [0.0, 1.0, 0.0, 0.0],
            "hard_force_n": float(safety.get("hard_force_n", 60.0)),
            "hard_torque_nm": float(safety.get("hard_torque_nm", 2.5)),
            "max_linear_velocity_m_s": 0.03,
            "max_angular_velocity_rad_s": 0.5,
            "timeout_s": 10.0,
        },
        "success": {
            "insertion_depth_m": 0.020,
            "center_error_m": 0.00005,
            "roll_pitch_error_rad": math.radians(0.5),
            "square_yaw_tolerance_rad": square_yaw_tolerance_rad,
            "hold_steps": SIM2REAL_INSERT_CONTRACT_V1.success_hold_steps,
        },
        "training_config_sha256": config_sha256(config),
    }


def export_actor(
    *,
    actor: nn.Module,
    observation_mean: torch.Tensor,
    observation_variance: torch.Tensor,
    normalization_epsilon: float,
    normalization_clip: float,
    config: Mapping[str, Any],
    asset_id: str,
    shape: str,
    output_path: Path,
    source_checkpoint_path: Path | None = None,
    qualification: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    if shape not in {"circle", "square"}:
        raise ValueError("shape must be circle or square")
    if observation_mean.numel() != SIM2REAL_INSERT_CONTRACT_V1.actor_observation_dim:
        raise ValueError("Sim2Real export requires 25D actor normalization statistics")
    scripted_actor = actor if isinstance(actor, torch.jit.ScriptModule) else torch.jit.script(actor)
    wrapped = NormalizedLstmActor(
        scripted_actor,
        observation_mean,
        observation_variance,
        epsilon=normalization_epsilon,
        clip=normalization_clip,
    ).eval()
    scripted = torch.jit.script(wrapped)
    base_probe = torch.linspace(
        -1.0,
        1.0,
        SIM2REAL_INSERT_CONTRACT_V1.actor_observation_dim,
    )
    probe_sequence = torch.stack(
        [
            torch.roll(base_probe, shifts=step) * (1.0 - 0.05 * step)
            for step in range(8)
        ]
    )
    normalized_sequence = (
        probe_sequence - observation_mean.float().reshape(1, -1)
    ) / torch.sqrt(
        observation_variance.float().reshape(1, -1)
        + float(normalization_epsilon)
    )
    normalized_sequence = normalized_sequence.clamp(
        -float(normalization_clip), float(normalization_clip)
    )
    scripted_actor.reset()
    with torch.inference_mode():
        expected = torch.cat(
            [scripted_actor(probe[None, :]) for probe in normalized_sequence],
            dim=0,
        )
    scripted.reset()
    with torch.inference_mode():
        actual = torch.cat(
            [scripted(probe[None, :]) for probe in probe_sequence], dim=0
        )
    if not torch.allclose(actual, expected, atol=1.0e-6, rtol=1.0e-5):
        raise RuntimeError(
            "Exported TorchScript LSTM sequence diverges from the training actor"
        )
    scripted.reset()
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(scripted, str(output_path))
    reloaded = torch.jit.load(str(output_path)).eval()
    reloaded.reset()
    with torch.inference_mode():
        reloaded_actual = torch.cat(
            [reloaded(probe[None, :]) for probe in probe_sequence], dim=0
        )
    if not torch.allclose(
        reloaded_actual, expected, atol=1.0e-6, rtol=1.0e-5
    ):
        raise RuntimeError(
            "Reloaded TorchScript LSTM sequence diverges from the training actor"
        )
    manifest = build_manifest(
        config=config,
        asset_id=asset_id,
        shape=shape,
        observation_mean=observation_mean,
        observation_variance=observation_variance,
        normalization_epsilon=normalization_epsilon,
        normalization_clip=normalization_clip,
    )
    manifest["artifact"] = {
        "actor_filename": output_path.name,
        "actor_sha256": file_sha256(output_path),
    }
    if source_checkpoint_path is not None:
        source_checkpoint_path = source_checkpoint_path.expanduser().resolve()
        if not source_checkpoint_path.is_file():
            raise FileNotFoundError(source_checkpoint_path)
        manifest["source_checkpoint"] = {
            "filename": source_checkpoint_path.name,
            "sha256": file_sha256(source_checkpoint_path),
        }
    if qualification is not None:
        qualification_task = str(qualification.get("asset_id", "")).split("_", 1)[0]
        if qualification_task != shape:
            raise ValueError("Qualification summary shape does not match exported actor")
        if int(qualification.get("episodes", 0)) <= 0:
            raise ValueError("Qualification summary must contain evaluated episodes")
        manifest["qualification"] = {
            "suite": str(qualification.get("qualification_suite", "")),
            "episodes": int(qualification["episodes"]),
            "strict_success_rate": float(qualification["strict_success_rate"]),
            "checkpoint_timesteps": int(qualification["checkpoint_timesteps"]),
            "invalid_physics_rate": float(qualification["invalid_physics_rate"]),
            "max_wrist_force_n": float(qualification["max_wrist_force_n"]),
            "max_wrist_torque_nm": float(qualification["max_wrist_torque_nm"]),
        }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output_path, manifest_path


__all__ = [
    "NormalizedLstmActor",
    "build_manifest",
    "config_sha256",
    "export_actor",
    "file_sha256",
]
