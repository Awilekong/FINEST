from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn


class RecurrentActorExport(nn.Module):
    def __init__(self, policy: nn.Module):
        super().__init__()
        self.normalizer = deepcopy(policy.actor_obs_normalizer)
        self.rnn = deepcopy(policy.memory_a.rnn)
        self.layer_norm = deepcopy(getattr(policy, "actor_layer_norm", nn.Identity()))
        self.actor = deepcopy(policy.actor)

    def forward(
        self,
        observation: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        action, next_hidden, next_cell, _ = self.forward_with_normalized(
            observation,
            hidden,
            cell,
        )
        return action, next_hidden, next_cell

    @torch.jit.export
    def forward_with_normalized(
        self,
        observation: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        normalized = self.normalizer(observation)
        encoded, (next_hidden, next_cell) = self.rnn(
            normalized.unsqueeze(0),
            (hidden, cell),
        )
        action = self.actor(self.layer_norm(encoded.squeeze(0)))
        return action, next_hidden, next_cell, normalized


def _last_linear(module: nn.Module) -> nn.Linear:
    layers = [layer for layer in module.modules() if isinstance(layer, nn.Linear)]
    if not layers:
        raise TypeError("Exported actor must contain at least one Linear layer")
    return layers[-1]


def export_recurrent_actor(
    policy: Any,
    output_path: str | Path,
    *,
    checkpoint_path: str | Path,
    observation_key: str = "state",
) -> Path:
    """Export the recurrent actor with explicit LSTM state for deployment."""
    if not isinstance(policy.memory_a.rnn, nn.LSTM):
        raise TypeError("Only LSTM recurrent actors are supported for export")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    exporter = RecurrentActorExport(policy).eval().cpu()
    torch.jit.script(exporter).save(str(output_path))

    actor_output = _last_linear(policy.actor).out_features
    metadata = {
        "format": "dexjoco_rsl_rl_recurrent_actor_v3",
        "checkpoint": Path(checkpoint_path).name,
        "observation_key": observation_key,
        "observation_size": int(policy.memory_a.rnn.input_size),
        "action_size": int(actor_output),
        "recurrent_type": "lstm",
        "recurrent_hidden_size": int(policy.memory_a.rnn.hidden_size),
        "recurrent_num_layers": int(policy.memory_a.rnn.num_layers),
        "observation_normalization": bool(policy.actor_obs_normalization),
        "layer_norm": isinstance(
            getattr(policy, "actor_layer_norm", None), nn.LayerNorm
        ),
        "action_clip": [-1.0, 1.0],
    }
    metadata_path = output_path.with_suffix(".metadata.json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata_path
