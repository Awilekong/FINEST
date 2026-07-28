"""TorchScript policy artifact utilities shared by export and lab runtime."""

from __future__ import annotations

import hashlib
import json
import copy
from pathlib import Path
from typing import Any

import torch
from torch import nn


METADATA_EXTRA_FILE = "insertjoco_metadata.json"


class StatefulRecurrentActor(nn.Module):
    """Tensor-only deployment form of the RSL-RL recurrent actor."""

    def __init__(
        self,
        rnn: nn.LSTM,
        layer_norm: nn.Module,
        mlp: nn.Module,
        deterministic_output: nn.Module,
    ) -> None:
        super().__init__()
        self.rnn = copy.deepcopy(rnn)
        self.layer_norm = copy.deepcopy(layer_norm)
        self.mlp = copy.deepcopy(mlp)
        self.deterministic_output = copy.deepcopy(deterministic_output)
        self.register_buffer(
            "hidden_state",
            torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size),
        )
        self.register_buffer(
            "cell_state",
            torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        value, (hidden, cell) = self.rnn(
            observation.unsqueeze(0), (self.hidden_state, self.cell_state)
        )
        self.hidden_state[:] = hidden
        self.cell_state[:] = cell
        latent = self.layer_norm(value.squeeze(0))
        return self.deterministic_output(self.mlp(latent))

    @torch.jit.export
    def reset(self) -> None:
        self.hidden_state.zero_()
        self.cell_state.zero_()


class VecNormalizedRecurrentPolicy(nn.Module):
    """Bundle raw-observation normalization with a stateful recurrent actor."""

    def __init__(
        self,
        policy: nn.Module,
        mean: torch.Tensor,
        variance: torch.Tensor,
        *,
        epsilon: float,
        clip: float,
    ) -> None:
        super().__init__()
        self.policy = policy
        self.register_buffer("observation_mean", mean.to(dtype=torch.float32))
        self.register_buffer("observation_variance", variance.to(dtype=torch.float32))
        self.epsilon = float(epsilon)
        self.clip = float(clip)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        normalized = (observation - self.observation_mean) / torch.sqrt(
            self.observation_variance + self.epsilon
        )
        normalized = normalized.clamp(-self.clip, self.clip)
        return self.policy(normalized)

    @torch.jit.export
    def reset(self) -> None:
        self.policy.reset()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_policy_artifact(
    module: torch.jit.ScriptModule,
    output_path: str | Path,
    metadata: dict[str, Any],
) -> Path:
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    torch.jit.save(module, str(output), _extra_files={METADATA_EXTRA_FILE: encoded})
    return output


def load_policy_artifact(
    artifact_path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[torch.jit.ScriptModule, dict[str, Any]]:
    extra_files = {METADATA_EXTRA_FILE: ""}
    module = torch.jit.load(
        str(Path(artifact_path).expanduser().resolve()),
        map_location=map_location,
        _extra_files=extra_files,
    )
    raw = extra_files[METADATA_EXTRA_FILE]
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if not raw:
        raise ValueError("policy artifact is missing InsertJoco deployment metadata")
    metadata = json.loads(raw)
    if not isinstance(metadata, dict):
        raise ValueError("policy artifact metadata must be a JSON object")
    return module, metadata


__all__ = [
    "METADATA_EXTRA_FILE",
    "StatefulRecurrentActor",
    "VecNormalizedRecurrentPolicy",
    "load_policy_artifact",
    "save_policy_artifact",
    "sha256_file",
]
