from __future__ import annotations

import copy
import math

import torch
from tensordict import TensorDict
from torch import nn

from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.models.rnn_model import RNNModel
from rsl_rl.modules import HiddenState


class LayerNormRNNModel(RNNModel):
    """Native RSL-RL recurrent model with the task's required LayerNorm."""

    def __init__(
        self,
        *args,
        layer_norm_enabled: bool = True,
        output_init_gain: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.layer_norm = (
            nn.LayerNorm(self.latent_dim) if layer_norm_enabled else nn.Identity()
        )
        linear_layers = [
            module for module in self.mlp if isinstance(module, nn.Linear)
        ]
        for layer in linear_layers[:-1]:
            nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(layer.bias)
        output_layer = linear_layers[-1]
        nn.init.orthogonal_(output_layer.weight, gain=float(output_init_gain))
        nn.init.zeros_(output_layer.bias)

    def get_latent(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
    ) -> torch.Tensor:
        latent = MLPModel.get_latent(self, obs)
        latent = self.rnn(latent, masks, hidden_state).squeeze(0)
        return self.layer_norm(latent)

    def as_jit(self) -> nn.Module:
        return _ExportableLayerNormLSTM(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        return _ExportableLayerNormLSTM(self, onnx=True, verbose=verbose)


class _ExportableLayerNormLSTM(nn.Module):
    is_recurrent = True

    def __init__(
        self,
        model: LayerNormRNNModel,
        *,
        onnx: bool = False,
        verbose: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(model.rnn.rnn, nn.LSTM):
            raise NotImplementedError("ForceBench exports currently require an LSTM")
        self.onnx = onnx
        self.verbose = verbose
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.rnn = copy.deepcopy(model.rnn.rnn)
        self.layer_norm = copy.deepcopy(model.layer_norm)
        self.mlp = copy.deepcopy(model.mlp)
        self.deterministic_output = (
            model.distribution.as_deterministic_output_module()
            if model.distribution is not None
            else nn.Identity()
        )
        self.input_size = model.obs_dim
        self.hidden_size = self.rnn.hidden_size
        self.num_layers = self.rnn.num_layers
        self.register_buffer(
            "hidden_state", torch.zeros(self.num_layers, 1, self.hidden_size)
        )
        self.register_buffer(
            "cell_state", torch.zeros(self.num_layers, 1, self.hidden_size)
        )

    def forward(
        self,
        obs: torch.Tensor,
        h_in: torch.Tensor | None = None,
        c_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | torch.Tensor:
        value = self.obs_normalizer(obs)
        if self.onnx:
            assert h_in is not None and c_in is not None
            value, (hidden, cell) = self.rnn(value.unsqueeze(0), (h_in, c_in))
            output = self.deterministic_output(
                self.mlp(self.layer_norm(value.squeeze(0)))
            )
            return output, hidden, cell
        value, (hidden, cell) = self.rnn(
            value.unsqueeze(0), (self.hidden_state, self.cell_state)
        )
        self.hidden_state[:] = hidden
        self.cell_state[:] = cell
        return self.deterministic_output(self.mlp(self.layer_norm(value.squeeze(0))))

    @torch.jit.export
    def reset(self) -> None:
        self.hidden_state.zero_()
        self.cell_state.zero_()

    def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
        return (
            torch.zeros(1, self.input_size),
            torch.zeros(self.num_layers, 1, self.hidden_size),
            torch.zeros(self.num_layers, 1, self.hidden_size),
        )

    @property
    def input_names(self) -> list[str]:
        return ["obs", "h_in", "c_in"]

    @property
    def output_names(self) -> list[str]:
        return ["actions", "h_out", "c_out"]
