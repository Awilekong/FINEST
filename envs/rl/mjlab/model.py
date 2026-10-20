from __future__ import annotations

import copy
import math
from collections.abc import Sequence

import torch
from tensordict import TensorDict
from torch import nn

from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.models.rnn_model import RNNModel
from rsl_rl.modules import HiddenState, RNN
from rsl_rl.utils import unpad_trajectories


class LayerNormRNNModel(RNNModel):
    """Native RSL-RL recurrent model with the task's required LayerNorm."""

    def __init__(
        self,
        *args,
        layer_norm_enabled: bool = True,
        output_init_gain: float = 1.0,
        output_init_bias: Sequence[float] | None = None,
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
        if output_init_bias is not None:
            bias = torch.as_tensor(
                output_init_bias,
                device=output_layer.bias.device,
                dtype=output_layer.bias.dtype,
            )
            if bias.shape != output_layer.bias.shape:
                raise ValueError(
                    "output_init_bias must match the model output dimension; "
                    f"expected {tuple(output_layer.bias.shape)}, got {tuple(bias.shape)}"
                )
            with torch.no_grad():
                output_layer.bias.copy_(bias)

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


class ContactGatedResidualRNNModel(LayerNormRNNModel):
    """Frozen-compatible actor with a tactile-only residual action branch.

    The original recurrent actor remains byte-for-byte checkpoint compatible.
    A zero-initialized residual head can therefore be added to an established
    nominal policy without changing its output.  The residual is multiplied by
    a hard observable gate derived from lateral TCP force and moment; below the
    configured thresholds it is exactly zero, rather than merely small.  Tight
    insertion profiles may opt into the axial force component so a symmetric
    rim contact can open the gate when lateral force and moment are small, but
    only while the previous filtered command still requests descent or planar
    correction.  The downward-intent path is essential at the first symmetric
    flat contact, before any planar search command exists.  Healthy aligned
    insertion does not build the blocked axial load needed to open this path.
    """

    def __init__(
        self,
        *args,
        contact_residual_hidden_dim: int = 128,
        contact_residual_action_scale: Sequence[float] = (
            1.0,
            1.0,
            0.5,
            0.5,
            0.5,
            0.5,
        ),
        contact_residual_include_axial_force_in_gate: bool = False,
        contact_residual_wrench_tip_offset_m: float = 0.0,
        contact_residual_force_threshold_n: float = 1.0,
        contact_residual_force_width_n: float = 2.0,
        contact_residual_torque_threshold_nm: float = 0.01,
        contact_residual_torque_width_nm: float = 0.03,
        contact_residual_hold_action_threshold: float = 0.03,
        contact_residual_hold_action_width: float = 0.10,
        contact_residual_axial_hold_action_threshold: float = 1.0,
        contact_residual_axial_hold_action_width: float = 0.10,
        contact_residual_blocked_downward_action_threshold: float = -0.25,
        contact_residual_blocked_downward_action_width: float = 0.10,
        contact_residual_blocked_vertical_velocity_threshold_m_s: float = -0.008,
        contact_residual_blocked_vertical_velocity_width_m_s: float = 0.004,
        contact_residual_hold_max_relative_z_m: float = 0.065,
        contact_residual_analytic_tip_guidance_enabled: bool = False,
        contact_residual_analytic_tip_guidance_override_planar: bool = False,
        contact_residual_analytic_tip_guidance_offset_m: float = 0.06,
        contact_residual_analytic_tip_guidance_threshold_nm: float = 0.005,
        contact_residual_analytic_tip_guidance_width_nm: float = 0.01,
        contact_residual_analytic_tip_guidance_action_magnitude: float = 0.25,
        contact_axial_branch_enabled: bool = False,
        contact_axial_branch_hidden_dim: int = 32,
        contact_axial_branch_action_scale: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if self.obs_dim != 25:
            raise ValueError("Contact-gated residual actor requires the 25D contract")
        if len(contact_residual_action_scale) != 6:
            raise ValueError("Contact residual action scale must contain six values")
        if contact_residual_hidden_dim <= 0:
            raise ValueError("Contact residual hidden dimension must be positive")
        if contact_axial_branch_hidden_dim <= 0:
            raise ValueError("Contact axial branch hidden dimension must be positive")
        if not 0.0 < contact_axial_branch_action_scale <= 2.0:
            raise ValueError("Contact axial branch action scale must be in (0, 2]")
        if min(
            contact_residual_force_threshold_n,
            contact_residual_force_width_n,
            contact_residual_torque_threshold_nm,
            contact_residual_torque_width_nm,
            contact_residual_hold_action_width,
            contact_residual_axial_hold_action_width,
            contact_residual_blocked_downward_action_width,
            contact_residual_blocked_vertical_velocity_width_m_s,
            contact_residual_hold_max_relative_z_m,
            contact_residual_analytic_tip_guidance_offset_m,
            contact_residual_analytic_tip_guidance_width_nm,
        ) <= 0.0:
            raise ValueError("Contact residual gate values must be positive")
        if not 0.0 <= contact_residual_wrench_tip_offset_m <= 0.2:
            raise ValueError("Contact residual wrench tip offset must be in [0, 0.2]")
        if contact_residual_hold_action_threshold < 0.0:
            raise ValueError("Contact residual hold threshold must be non-negative")
        if not -1.0 <= contact_residual_axial_hold_action_threshold <= 1.0:
            raise ValueError("Contact residual axial hold threshold must be in [-1, 1]")
        if not -1.0 <= contact_residual_blocked_downward_action_threshold < 0.0:
            raise ValueError(
                "Contact residual blocked downward threshold must be in [-1, 0)"
            )
        if contact_residual_analytic_tip_guidance_threshold_nm < 0.0:
            raise ValueError("Analytic tip guidance threshold must be non-negative")
        if not 0.0 <= contact_residual_analytic_tip_guidance_action_magnitude <= 1.0:
            raise ValueError("Analytic tip guidance magnitude must be in [0, 1]")
        self.contact_residual_rnn = RNN(
            self.obs_dim,
            contact_residual_hidden_dim,
            self.rnn.rnn.num_layers,
            "lstm",
        )
        self.contact_residual = nn.Sequential(
            nn.Linear(
                contact_residual_hidden_dim + self.obs_dim,
                contact_residual_hidden_dim,
            ),
            nn.ELU(),
            nn.Linear(contact_residual_hidden_dim, 6),
        )
        output = self.contact_residual[-1]
        assert isinstance(output, nn.Linear)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        self.contact_axial_branch = nn.Sequential(
            nn.Linear(self.obs_dim, contact_axial_branch_hidden_dim),
            nn.ELU(),
            nn.Linear(contact_axial_branch_hidden_dim, 1),
        )
        axial_output = self.contact_axial_branch[-1]
        assert isinstance(axial_output, nn.Linear)
        nn.init.zeros_(axial_output.weight)
        nn.init.zeros_(axial_output.bias)
        axial_scale = torch.zeros(6, dtype=torch.float32)
        if contact_axial_branch_enabled:
            axial_scale[2] = float(contact_axial_branch_action_scale)
        self.register_buffer("contact_axial_action_scale", axial_scale)
        self.contact_axial_branch_enabled = bool(contact_axial_branch_enabled)
        self.register_buffer(
            "contact_residual_action_scale",
            torch.as_tensor(contact_residual_action_scale, dtype=torch.float32),
        )
        self.register_buffer("contact_gate_observation_mean", torch.zeros(6))
        self.register_buffer("contact_gate_observation_variance", torch.ones(6))
        self.register_buffer("contact_gate_action_mean", torch.zeros(2))
        self.register_buffer("contact_gate_action_variance", torch.ones(2))
        self.register_buffer(
            "contact_gate_axial_action_mean", torch.zeros(()), persistent=False
        )
        self.register_buffer(
            "contact_gate_axial_action_variance", torch.ones(()), persistent=False
        )
        self.register_buffer("contact_gate_relative_z_mean", torch.zeros(()))
        self.register_buffer("contact_gate_relative_z_variance", torch.ones(()))
        self.register_buffer(
            "contact_gate_vertical_velocity_mean",
            torch.zeros(()),
            persistent=False,
        )
        self.register_buffer(
            "contact_gate_vertical_velocity_variance",
            torch.ones(()),
            persistent=False,
        )
        self.contact_gate_normalization_epsilon = 1.0e-8
        self.contact_residual_include_axial_force_in_gate = bool(
            contact_residual_include_axial_force_in_gate
        )
        self.contact_residual_wrench_tip_offset_m = float(
            contact_residual_wrench_tip_offset_m
        )
        self.contact_residual_force_threshold_n = float(
            contact_residual_force_threshold_n
        )
        self.contact_residual_force_width_n = float(contact_residual_force_width_n)
        self.contact_residual_torque_threshold_nm = float(
            contact_residual_torque_threshold_nm
        )
        self.contact_residual_torque_width_nm = float(
            contact_residual_torque_width_nm
        )
        self.contact_residual_hold_action_threshold = float(
            contact_residual_hold_action_threshold
        )
        self.contact_residual_hold_action_width = float(
            contact_residual_hold_action_width
        )
        self.contact_residual_axial_hold_action_threshold = float(
            contact_residual_axial_hold_action_threshold
        )
        self.contact_residual_axial_hold_action_width = float(
            contact_residual_axial_hold_action_width
        )
        self.contact_residual_blocked_downward_action_threshold = float(
            contact_residual_blocked_downward_action_threshold
        )
        self.contact_residual_blocked_downward_action_width = float(
            contact_residual_blocked_downward_action_width
        )
        self.contact_residual_blocked_vertical_velocity_threshold_m_s = float(
            contact_residual_blocked_vertical_velocity_threshold_m_s
        )
        self.contact_residual_blocked_vertical_velocity_width_m_s = float(
            contact_residual_blocked_vertical_velocity_width_m_s
        )
        self.contact_residual_hold_max_relative_z_m = float(
            contact_residual_hold_max_relative_z_m
        )
        self.contact_residual_analytic_tip_guidance_enabled = bool(
            contact_residual_analytic_tip_guidance_enabled
        )
        self.contact_residual_analytic_tip_guidance_override_planar = bool(
            contact_residual_analytic_tip_guidance_override_planar
        )
        self.contact_residual_analytic_tip_guidance_offset_m = float(
            contact_residual_analytic_tip_guidance_offset_m
        )
        self.contact_residual_analytic_tip_guidance_threshold_nm = float(
            contact_residual_analytic_tip_guidance_threshold_nm
        )
        self.contact_residual_analytic_tip_guidance_width_nm = float(
            contact_residual_analytic_tip_guidance_width_nm
        )
        self.contact_residual_analytic_tip_guidance_action_magnitude = float(
            contact_residual_analytic_tip_guidance_action_magnitude
        )

    def configure_contact_gate_normalization(
        self,
        mean: torch.Tensor,
        variance: torch.Tensor,
        *,
        epsilon: float,
    ) -> None:
        """Synchronize the external VecNormalize state used by the actor."""
        if mean.shape != (25,) or variance.shape != (25,):
            raise ValueError("Contact gate normalization requires 25D statistics")
        with torch.no_grad():
            self.contact_gate_observation_mean.copy_(
                mean[13:19].to(self.contact_gate_observation_mean)
            )
            self.contact_gate_observation_variance.copy_(
                variance[13:19].to(self.contact_gate_observation_variance)
            )
            self.contact_gate_action_mean.copy_(
                mean[19:21].to(self.contact_gate_action_mean)
            )
            self.contact_gate_action_variance.copy_(
                variance[19:21].to(self.contact_gate_action_variance)
            )
            self.contact_gate_axial_action_mean.copy_(
                mean[21].to(self.contact_gate_axial_action_mean)
            )
            self.contact_gate_axial_action_variance.copy_(
                variance[21].to(self.contact_gate_axial_action_variance)
            )
            self.contact_gate_relative_z_mean.copy_(
                mean[2].to(self.contact_gate_relative_z_mean)
            )
            self.contact_gate_relative_z_variance.copy_(
                variance[2].to(self.contact_gate_relative_z_variance)
            )
            self.contact_gate_vertical_velocity_mean.copy_(
                mean[9].to(self.contact_gate_vertical_velocity_mean)
            )
            self.contact_gate_vertical_velocity_variance.copy_(
                variance[9].to(self.contact_gate_vertical_velocity_variance)
            )
        self.contact_gate_normalization_epsilon = float(epsilon)

    def contact_residual_parameters(self) -> list[nn.Parameter]:
        return [
            *self.contact_residual_rnn.parameters(),
            *self.contact_residual.parameters(),
        ]

    def contact_residual_output_parameters(self) -> list[nn.Parameter]:
        """Return the projection whose update cannot perturb recurrent dynamics."""
        output = self.contact_residual[-1]
        if not isinstance(output, nn.Linear):
            raise TypeError("Contact residual output must be a linear layer")
        return list(output.parameters())

    def contact_axial_branch_parameters(self) -> list[nn.Parameter]:
        if not self.contact_axial_branch_enabled:
            return []
        return list(self.contact_axial_branch.parameters())

    def contact_axial_branch_output_parameters(self) -> list[nn.Parameter]:
        if not self.contact_axial_branch_enabled:
            return []
        output = self.contact_axial_branch[-1]
        if not isinstance(output, nn.Linear):
            raise TypeError("Contact axial output must be a linear layer")
        return list(output.parameters())

    def reset_contact_residual_output(
        self, *, initial_axial_output: float = 0.0
    ) -> None:
        """Make a transferred contact adapter start as an exact no-op.

        A warm-start checkpoint may contain an adapter learned under a different
        wrench transform.  Clearing only the final projections preserves the
        recurrent feature extractor while guaranteeing that the first action is
        identical to the validated nominal policy.
        """
        residual_output = self.contact_residual[-1]
        axial_output = self.contact_axial_branch[-1]
        if not isinstance(residual_output, nn.Linear) or not isinstance(
            axial_output, nn.Linear
        ):
            raise TypeError("Contact residual outputs must be linear layers")
        if not -0.95 <= float(initial_axial_output) <= 0.95:
            raise ValueError("Initial axial output must be within [-0.95, 0.95]")
        with torch.no_grad():
            residual_output.weight.zero_()
            residual_output.bias.zero_()
            axial_output.weight.zero_()
            axial_output.bias.fill_(math.atanh(float(initial_axial_output)))

    def reset_contact_axial_output(self, initial_axial_output: float) -> None:
        """Initialize only the observable contact-unload branch.

        This preserves a transferred planar/rotational tactile adapter while
        giving the axial branch a diagnosed lift prior that later PPO and
        teacher updates can refine.
        """
        axial_output = self.contact_axial_branch[-1]
        if not isinstance(axial_output, nn.Linear):
            raise TypeError("Contact axial output must be a linear layer")
        if not -0.95 <= float(initial_axial_output) <= 0.95:
            raise ValueError("Initial axial output must be within [-0.95, 0.95]")
        with torch.no_grad():
            axial_output.weight.zero_()
            axial_output.bias.fill_(math.atanh(float(initial_axial_output)))

    def reset_contact_residual_tilt_output(self) -> tuple[nn.Parameter, ...]:
        """Clear only roll/pitch rows before opening a legacy circle head."""
        residual_output = self.contact_residual[-1]
        if not isinstance(residual_output, nn.Linear):
            raise TypeError("Contact residual output must be a linear layer")
        with torch.no_grad():
            residual_output.weight[3:5].zero_()
            residual_output.bias[3:5].zero_()
        return residual_output.weight, residual_output.bias

    def freeze_nominal_actor(self, *, residual_trainable: bool) -> None:
        residual_ids = {
            id(parameter)
            for parameter in (
                self.contact_residual_parameters()
                + self.contact_axial_branch_parameters()
            )
        }
        for parameter in self.parameters():
            parameter.requires_grad_(
                residual_trainable and id(parameter) in residual_ids
            )

    def _normalized_observation(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None,
    ) -> torch.Tensor:
        value = torch.cat([obs[group] for group in self.obs_groups], dim=-1)
        value = self.obs_normalizer(value)
        return unpad_trajectories(value, masks) if masks is not None else value

    def _split_hidden_state(
        self,
        hidden_state: HiddenState,
    ) -> tuple[HiddenState, HiddenState]:
        if hidden_state is None:
            return None, None
        if not isinstance(hidden_state, (tuple, list)) or len(hidden_state) != 2:
            raise ValueError("Contact residual actor requires an LSTM hidden state")
        base = tuple(
            value[..., : self.latent_dim].contiguous() for value in hidden_state
        )
        residual = tuple(
            value[..., self.latent_dim :].contiguous() for value in hidden_state
        )
        return base, residual

    def get_hidden_state(self) -> HiddenState:
        base = self.rnn.hidden_state
        residual = self.contact_residual_rnn.hidden_state
        if base is None or residual is None:
            return None
        if not isinstance(base, tuple) or not isinstance(residual, tuple):
            raise RuntimeError("Contact residual actor requires LSTM recurrent modules")
        return tuple(
            torch.cat((base_value, residual_value), dim=-1)
            for base_value, residual_value in zip(base, residual, strict=True)
        )

    def reset(
        self,
        dones: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
    ) -> None:
        base_hidden, residual_hidden = self._split_hidden_state(hidden_state)
        self.rnn.reset(dones, base_hidden)
        self.contact_residual_rnn.reset(dones, residual_hidden)

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        self.rnn.detach_hidden_state(dones)
        self.contact_residual_rnn.detach_hidden_state(dones)

    def _contact_gate(self, normalized_observation: torch.Tensor) -> torch.Tensor:
        normalized_wrench = normalized_observation[..., 13:19]
        raw_wrench = normalized_wrench * torch.sqrt(
            self.contact_gate_observation_variance.to(normalized_wrench)
            + self.contact_gate_normalization_epsilon
        ) + self.contact_gate_observation_mean.to(normalized_wrench)
        lateral_force = torch.linalg.vector_norm(raw_wrench[..., :2], dim=-1)
        lateral_torque = torch.linalg.vector_norm(raw_wrench[..., 3:5], dim=-1)
        lateral_force_gate = (
            (lateral_force - self.contact_residual_force_threshold_n)
            / self.contact_residual_force_width_n
        ).clamp(0.0, 1.0)
        torque_gate = (
            (lateral_torque - self.contact_residual_torque_threshold_nm)
            / self.contact_residual_torque_width_nm
        ).clamp(0.0, 1.0)
        normalized_action = normalized_observation[..., 19:21]
        raw_action = normalized_action * torch.sqrt(
            self.contact_gate_action_variance.to(normalized_action)
            + self.contact_gate_normalization_epsilon
        ) + self.contact_gate_action_mean.to(normalized_action)
        action_gate = (
            (
                torch.linalg.vector_norm(raw_action, dim=-1)
                - self.contact_residual_hold_action_threshold
            )
            / self.contact_residual_hold_action_width
        ).clamp(0.0, 1.0)
        normalized_axial_action = normalized_observation[..., 21]
        raw_axial_action = normalized_axial_action * torch.sqrt(
            self.contact_gate_axial_action_variance.to(normalized_axial_action)
            + self.contact_gate_normalization_epsilon
        ) + self.contact_gate_axial_action_mean.to(normalized_axial_action)
        axial_hold_gate = (
            (
                raw_axial_action
                - self.contact_residual_axial_hold_action_threshold
            )
            / self.contact_residual_axial_hold_action_width
        ).clamp(0.0, 1.0)
        downward_intent_gate = (
            (
                self.contact_residual_blocked_downward_action_threshold
                - raw_axial_action
            )
            / self.contact_residual_blocked_downward_action_width
        ).clamp(0.0, 1.0)
        normalized_vertical_velocity = normalized_observation[..., 9]
        raw_vertical_velocity = normalized_vertical_velocity * torch.sqrt(
            self.contact_gate_vertical_velocity_variance.to(
                normalized_vertical_velocity
            )
            + self.contact_gate_normalization_epsilon
        ) + self.contact_gate_vertical_velocity_mean.to(
            normalized_vertical_velocity
        )
        blocked_velocity_gate = (
            (
                raw_vertical_velocity
                - self.contact_residual_blocked_vertical_velocity_threshold_m_s
            )
            / self.contact_residual_blocked_vertical_velocity_width_m_s
        ).clamp(0.0, 1.0)
        force_gate = lateral_force_gate
        if self.contact_residual_include_axial_force_in_gate:
            axial_force_gate = (
                (raw_wrench[..., 2].abs() - self.contact_residual_force_threshold_n)
                / self.contact_residual_force_width_n
            ).clamp(0.0, 1.0)
        normalized_relative_z = normalized_observation[..., 2]
        raw_relative_z = normalized_relative_z * torch.sqrt(
            self.contact_gate_relative_z_variance.to(normalized_relative_z)
            + self.contact_gate_normalization_epsilon
        ) + self.contact_gate_relative_z_mean.to(normalized_relative_z)
        near_contact = (
            raw_relative_z <= self.contact_residual_hold_max_relative_z_m
        ).to(action_gate)
        hold_gate = action_gate * near_contact
        if self.contact_residual_include_axial_force_in_gate:
            # A previous lift/hold action is deployable one-step memory.  It
            # keeps the tactile branch open after force unloads.  A blocked
            # downward command opens the same branch at the first symmetric
            # flat contact, before a planar correction has been requested.
            force_gate = torch.maximum(
                lateral_force_gate,
                axial_force_gate * torch.maximum(action_gate, downward_intent_gate),
            )
            hold_gate = torch.maximum(hold_gate, axial_hold_gate * near_contact)
        contact_entry_gate = (
            torch.maximum(force_gate, torque_gate) * blocked_velocity_gate
        )
        return torch.maximum(contact_entry_gate, hold_gate).unsqueeze(-1)

    def _contact_residual_observation(
        self, normalized_observation: torch.Tensor
    ) -> torch.Tensor:
        """Shift the residual branch's wrench moment to the peg-tip plane."""
        offset = self.contact_residual_wrench_tip_offset_m
        if offset == 0.0:
            return normalized_observation
        normalized_wrench = normalized_observation[..., 13:19]
        std = torch.sqrt(
            self.contact_gate_observation_variance.to(normalized_wrench)
            + self.contact_gate_normalization_epsilon
        )
        mean = self.contact_gate_observation_mean.to(normalized_wrench)
        raw_wrench = normalized_wrench * std + mean
        shifted = normalized_observation.clone()
        # The insertion TCP's local +z axis points from the flange toward the
        # peg tip, which is base -z in the nominal downward tool pose.  The
        # actor consumes a base-frame wrench, so translating the moment by a
        # positive local tip offset must therefore use r_base=[0, 0, -offset]:
        # tau_tip = tau_tcp - r_base x force_base.
        shifted[..., 16] = (
            raw_wrench[..., 3] - offset * raw_wrench[..., 1] - mean[..., 3]
        ) / std[..., 3]
        shifted[..., 17] = (
            raw_wrench[..., 4] + offset * raw_wrench[..., 0] - mean[..., 4]
        ) / std[..., 4]
        return shifted

    def _analytic_tip_guidance(
        self, normalized_observation: torch.Tensor
    ) -> torch.Tensor:
        """Map the TCP wrench to the peg-tip missing-support direction."""
        guidance = torch.zeros(
            *normalized_observation.shape[:-1],
            6,
            device=normalized_observation.device,
            dtype=normalized_observation.dtype,
        )
        if not self.contact_residual_analytic_tip_guidance_enabled:
            return guidance
        normalized_wrench = normalized_observation[..., 13:19]
        raw_wrench = normalized_wrench * torch.sqrt(
            self.contact_gate_observation_variance.to(normalized_wrench)
            + self.contact_gate_normalization_epsilon
        ) + self.contact_gate_observation_mean.to(normalized_wrench)
        offset = self.contact_residual_analytic_tip_guidance_offset_m
        tip_tx = raw_wrench[..., 3] - offset * raw_wrench[..., 1]
        tip_ty = raw_wrench[..., 4] + offset * raw_wrench[..., 0]
        # Once the TCP reaction moment is translated to the peg tip, empirical
        # first-contact sweeps show that [-Ty_tip, Tx_tip] points toward the
        # bore (mean cosine >0.92 for both shapes).  The uncompensated TCP
        # moment uses a different apparent sign because its force lever arm
        # dominates at the 60 mm tool offset.
        direction = torch.stack((-tip_ty, tip_tx), dim=-1)
        moment_norm = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        unit_direction = direction / moment_norm.clamp_min(1.0e-9)
        strength = (
            (
                moment_norm
                - self.contact_residual_analytic_tip_guidance_threshold_nm
            )
            / self.contact_residual_analytic_tip_guidance_width_nm
        ).clamp(0.0, 1.0)
        normalized_relative_z = normalized_observation[..., 2]
        raw_relative_z = normalized_relative_z * torch.sqrt(
            self.contact_gate_relative_z_variance.to(normalized_relative_z)
            + self.contact_gate_normalization_epsilon
        ) + self.contact_gate_relative_z_mean.to(normalized_relative_z)
        near_contact = (
            raw_relative_z <= self.contact_residual_hold_max_relative_z_m
        ).to(strength)
        guidance[..., :2] = (
            unit_direction
            * strength
            * near_contact.unsqueeze(-1)
            * self.contact_residual_analytic_tip_guidance_action_magnitude
        )
        return guidance

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        base_hidden, residual_hidden = self._split_hidden_state(hidden_state)
        latent = self.get_latent(obs, masks, base_hidden)
        padded_observation = torch.cat(
            [obs[group] for group in self.obs_groups], dim=-1
        )
        padded_observation = self.obs_normalizer(padded_observation)
        normalized_observation = self._normalized_observation(obs, masks)
        residual_padded_observation = self._contact_residual_observation(
            padded_observation
        )
        residual_normalized_observation = (
            unpad_trajectories(residual_padded_observation, masks)
            if masks is not None
            else residual_padded_observation
        )
        base_output = self.mlp(latent)
        residual_latent = self.contact_residual_rnn(
            residual_padded_observation,
            masks,
            residual_hidden,
        ).squeeze(0)
        residual_input = torch.cat(
            (residual_latent, residual_normalized_observation), dim=-1
        )
        residual = torch.tanh(self.contact_residual(residual_input))
        # The teacher-only optimizer supervises this unit-scale direction head
        # before the deliberately small hardware action scale is applied.  If
        # it were trained through the scaled combined action, reducing a 0.5 mm
        # command to a 0.025 mm contact correction would also reduce the useful
        # direction gradient by 20x.  Execution remains gated and scaled below.
        contact_teacher_output = residual
        # Keep the frozen actor's output from this exact recurrent batch so
        # the privileged teacher can anchor the *residual* to zero.  Replacing
        # it with a generic zero/descent target changes an already qualified
        # nominal policy whenever contact also opens the residual gate.
        self._last_nominal_output = base_output.detach()
        # A scale above one is intentional for the axial channel: the frozen
        # nominal policy commands full descent, so unloading a rim contact must
        # first cancel that -1 command before it can request a positive lift.
        # The environment and deployment safety layer still clamp the final
        # normalized action to [-1, 1].
        gate = self._contact_gate(normalized_observation)
        axial_residual = torch.tanh(
            self.contact_axial_branch(normalized_observation)
        )
        if self.contact_axial_branch_enabled:
            contact_teacher_output = contact_teacher_output.clone()
            contact_teacher_output[..., 2] = axial_residual[..., 0]
        self._last_contact_teacher_output = contact_teacher_output
        analytic_guidance = self._analytic_tip_guidance(normalized_observation)
        if self.contact_residual_analytic_tip_guidance_override_planar:
            # Once the moment clears the configured noise floor, its direction
            # is the observable contact estimate and the noisy-hole command is
            # no longer trustworthy.  Keep the guidance magnitude smooth, but
            # switch authority completely so a weak correct cue cannot be
            # overwhelmed by a saturated nominal action in the wrong direction.
            planar_override = (
                torch.linalg.vector_norm(
                    analytic_guidance[..., :2], dim=-1, keepdim=True
                )
                > 0.0
            ).to(base_output)
            base_output = base_output.clone()
            base_output[..., :2] = (
                base_output[..., :2] * (1.0 - planar_override)
            )
        combined_output = (
            base_output
            + gate * self.contact_residual_action_scale.to(residual) * residual
            + gate
            * self.contact_axial_action_scale.to(axial_residual)
            * axial_residual
            + analytic_guidance
        )
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(combined_output)
                return self.distribution.sample()
            return self.distribution.deterministic_output(combined_output)
        return combined_output

    def last_nominal_output(self) -> torch.Tensor:
        """Return the frozen actor output produced by the latest forward call."""
        output = getattr(self, "_last_nominal_output", None)
        if output is None:
            raise RuntimeError("Nominal actor output is unavailable before forward")
        return output

    def last_contact_teacher_output(self) -> torch.Tensor:
        """Return the unscaled adapter direction from the latest forward call."""
        output = getattr(self, "_last_contact_teacher_output", None)
        if output is None:
            raise RuntimeError("Contact teacher output is unavailable before forward")
        return output

    def as_jit(self) -> nn.Module:
        return _ExportableContactGatedResidualLSTM(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        raise NotImplementedError("Contact-gated residual actor exports TorchScript")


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


class _ExportableContactGatedResidualLSTM(_ExportableLayerNormLSTM):
    def __init__(self, model: ContactGatedResidualRNNModel) -> None:
        super().__init__(model)
        self.contact_residual = copy.deepcopy(model.contact_residual)
        self.contact_axial_branch = copy.deepcopy(model.contact_axial_branch)
        self.contact_residual_rnn = copy.deepcopy(model.contact_residual_rnn.rnn)
        self.register_buffer(
            "contact_hidden_state",
            torch.zeros(
                self.contact_residual_rnn.num_layers,
                1,
                self.contact_residual_rnn.hidden_size,
            ),
        )
        self.register_buffer(
            "contact_cell_state",
            torch.zeros(
                self.contact_residual_rnn.num_layers,
                1,
                self.contact_residual_rnn.hidden_size,
            ),
        )
        self.register_buffer(
            "contact_residual_action_scale",
            model.contact_residual_action_scale.detach().clone(),
        )
        self.register_buffer(
            "contact_axial_action_scale",
            model.contact_axial_action_scale.detach().clone(),
        )
        self.register_buffer(
            "contact_gate_observation_mean",
            model.contact_gate_observation_mean.detach().clone(),
        )
        self.register_buffer(
            "contact_gate_observation_variance",
            model.contact_gate_observation_variance.detach().clone(),
        )
        self.register_buffer(
            "contact_gate_action_mean",
            model.contact_gate_action_mean.detach().clone(),
        )
        self.register_buffer(
            "contact_gate_action_variance",
            model.contact_gate_action_variance.detach().clone(),
        )
        self.register_buffer(
            "contact_gate_axial_action_mean",
            model.contact_gate_axial_action_mean.detach().clone(),
        )
        self.register_buffer(
            "contact_gate_axial_action_variance",
            model.contact_gate_axial_action_variance.detach().clone(),
        )
        self.register_buffer(
            "contact_gate_relative_z_mean",
            model.contact_gate_relative_z_mean.detach().clone(),
        )
        self.register_buffer(
            "contact_gate_relative_z_variance",
            model.contact_gate_relative_z_variance.detach().clone(),
        )
        self.register_buffer(
            "contact_gate_vertical_velocity_mean",
            model.contact_gate_vertical_velocity_mean.detach().clone(),
        )
        self.register_buffer(
            "contact_gate_vertical_velocity_variance",
            model.contact_gate_vertical_velocity_variance.detach().clone(),
        )
        self.contact_gate_normalization_epsilon = float(
            model.contact_gate_normalization_epsilon
        )
        self.contact_residual_include_axial_force_in_gate = bool(
            model.contact_residual_include_axial_force_in_gate
        )
        self.contact_residual_wrench_tip_offset_m = float(
            model.contact_residual_wrench_tip_offset_m
        )
        self.contact_residual_force_threshold_n = float(
            model.contact_residual_force_threshold_n
        )
        self.contact_residual_force_width_n = float(
            model.contact_residual_force_width_n
        )
        self.contact_residual_torque_threshold_nm = float(
            model.contact_residual_torque_threshold_nm
        )
        self.contact_residual_torque_width_nm = float(
            model.contact_residual_torque_width_nm
        )
        self.contact_residual_hold_action_threshold = float(
            model.contact_residual_hold_action_threshold
        )
        self.contact_residual_hold_action_width = float(
            model.contact_residual_hold_action_width
        )
        self.contact_residual_axial_hold_action_threshold = float(
            model.contact_residual_axial_hold_action_threshold
        )
        self.contact_residual_axial_hold_action_width = float(
            model.contact_residual_axial_hold_action_width
        )
        self.contact_residual_blocked_downward_action_threshold = float(
            model.contact_residual_blocked_downward_action_threshold
        )
        self.contact_residual_blocked_downward_action_width = float(
            model.contact_residual_blocked_downward_action_width
        )
        self.contact_residual_blocked_vertical_velocity_threshold_m_s = float(
            model.contact_residual_blocked_vertical_velocity_threshold_m_s
        )
        self.contact_residual_blocked_vertical_velocity_width_m_s = float(
            model.contact_residual_blocked_vertical_velocity_width_m_s
        )
        self.contact_residual_hold_max_relative_z_m = float(
            model.contact_residual_hold_max_relative_z_m
        )
        self.contact_residual_analytic_tip_guidance_enabled = bool(
            model.contact_residual_analytic_tip_guidance_enabled
        )
        self.contact_residual_analytic_tip_guidance_override_planar = bool(
            model.contact_residual_analytic_tip_guidance_override_planar
        )
        self.contact_residual_analytic_tip_guidance_offset_m = float(
            model.contact_residual_analytic_tip_guidance_offset_m
        )
        self.contact_residual_analytic_tip_guidance_threshold_nm = float(
            model.contact_residual_analytic_tip_guidance_threshold_nm
        )
        self.contact_residual_analytic_tip_guidance_width_nm = float(
            model.contact_residual_analytic_tip_guidance_width_nm
        )
        self.contact_residual_analytic_tip_guidance_action_magnitude = float(
            model.contact_residual_analytic_tip_guidance_action_magnitude
        )

    def forward(
        self,
        obs: torch.Tensor,
        h_in: torch.Tensor | None = None,
        c_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | torch.Tensor:
        value = self.obs_normalizer(obs)
        contact_value = value
        if self.contact_residual_wrench_tip_offset_m != 0.0:
            normalized_wrench = value[..., 13:19]
            wrench_std = torch.sqrt(
                self.contact_gate_observation_variance.to(normalized_wrench)
                + self.contact_gate_normalization_epsilon
            )
            wrench_mean = self.contact_gate_observation_mean.to(normalized_wrench)
            raw_wrench = normalized_wrench * wrench_std + wrench_mean
            contact_value = value.clone()
            contact_value[..., 16] = (
                raw_wrench[..., 3]
                - self.contact_residual_wrench_tip_offset_m * raw_wrench[..., 1]
                - wrench_mean[..., 3]
            ) / wrench_std[..., 3]
            contact_value[..., 17] = (
                raw_wrench[..., 4]
                + self.contact_residual_wrench_tip_offset_m * raw_wrench[..., 0]
                - wrench_mean[..., 4]
            ) / wrench_std[..., 4]
        if self.onnx:
            assert h_in is not None and c_in is not None
            recurrent, (hidden, cell) = self.rnn(
                value.unsqueeze(0), (h_in, c_in)
            )
        else:
            recurrent, (hidden, cell) = self.rnn(
                value.unsqueeze(0), (self.hidden_state, self.cell_state)
            )
            self.hidden_state[:] = hidden
            self.cell_state[:] = cell
        contact_recurrent, (contact_hidden, contact_cell) = (
            self.contact_residual_rnn(
                contact_value.unsqueeze(0),
                (self.contact_hidden_state, self.contact_cell_state),
            )
        )
        self.contact_hidden_state[:] = contact_hidden
        self.contact_cell_state[:] = contact_cell
        latent = self.layer_norm(recurrent.squeeze(0))
        contact_latent = contact_recurrent.squeeze(0)
        base_output = self.mlp(latent)
        normalized_wrench = value[..., 13:19]
        raw_wrench = normalized_wrench * torch.sqrt(
            self.contact_gate_observation_variance.to(normalized_wrench)
            + self.contact_gate_normalization_epsilon
        ) + self.contact_gate_observation_mean.to(normalized_wrench)
        lateral_force = torch.linalg.vector_norm(raw_wrench[..., :2], dim=-1)
        lateral_torque = torch.linalg.vector_norm(raw_wrench[..., 3:5], dim=-1)
        lateral_force_gate = (
            (lateral_force - self.contact_residual_force_threshold_n)
            / self.contact_residual_force_width_n
        ).clamp(0.0, 1.0)
        torque_gate = (
            (lateral_torque - self.contact_residual_torque_threshold_nm)
            / self.contact_residual_torque_width_nm
        ).clamp(0.0, 1.0)
        normalized_action = value[..., 19:21]
        raw_action = normalized_action * torch.sqrt(
            self.contact_gate_action_variance.to(normalized_action)
            + self.contact_gate_normalization_epsilon
        ) + self.contact_gate_action_mean.to(normalized_action)
        action_gate = (
            (
                torch.linalg.vector_norm(raw_action, dim=-1)
                - self.contact_residual_hold_action_threshold
            )
            / self.contact_residual_hold_action_width
        ).clamp(0.0, 1.0)
        normalized_axial_action = value[..., 21]
        raw_axial_action = normalized_axial_action * torch.sqrt(
            self.contact_gate_axial_action_variance.to(normalized_axial_action)
            + self.contact_gate_normalization_epsilon
        ) + self.contact_gate_axial_action_mean.to(normalized_axial_action)
        axial_hold_gate = (
            (
                raw_axial_action
                - self.contact_residual_axial_hold_action_threshold
            )
            / self.contact_residual_axial_hold_action_width
        ).clamp(0.0, 1.0)
        downward_intent_gate = (
            (
                self.contact_residual_blocked_downward_action_threshold
                - raw_axial_action
            )
            / self.contact_residual_blocked_downward_action_width
        ).clamp(0.0, 1.0)
        normalized_vertical_velocity = value[..., 9]
        raw_vertical_velocity = normalized_vertical_velocity * torch.sqrt(
            self.contact_gate_vertical_velocity_variance.to(
                normalized_vertical_velocity
            )
            + self.contact_gate_normalization_epsilon
        ) + self.contact_gate_vertical_velocity_mean.to(
            normalized_vertical_velocity
        )
        blocked_velocity_gate = (
            (
                raw_vertical_velocity
                - self.contact_residual_blocked_vertical_velocity_threshold_m_s
            )
            / self.contact_residual_blocked_vertical_velocity_width_m_s
        ).clamp(0.0, 1.0)
        force_gate = lateral_force_gate
        if self.contact_residual_include_axial_force_in_gate:
            axial_force_gate = (
                (raw_wrench[..., 2].abs() - self.contact_residual_force_threshold_n)
                / self.contact_residual_force_width_n
            ).clamp(0.0, 1.0)
            force_gate = torch.maximum(
                lateral_force_gate,
                axial_force_gate * torch.maximum(action_gate, downward_intent_gate),
            )
        normalized_relative_z = value[..., 2]
        raw_relative_z = normalized_relative_z * torch.sqrt(
            self.contact_gate_relative_z_variance.to(normalized_relative_z)
            + self.contact_gate_normalization_epsilon
        ) + self.contact_gate_relative_z_mean.to(normalized_relative_z)
        near_contact = (
            raw_relative_z <= self.contact_residual_hold_max_relative_z_m
        ).to(action_gate)
        hold_gate = action_gate * near_contact
        if self.contact_residual_include_axial_force_in_gate:
            hold_gate = torch.maximum(hold_gate, axial_hold_gate * near_contact)
        contact_entry_gate = (
            torch.maximum(force_gate, torque_gate) * blocked_velocity_gate
        )
        gate = torch.maximum(contact_entry_gate, hold_gate).unsqueeze(-1)
        analytic_guidance = torch.zeros_like(base_output)
        if self.contact_residual_analytic_tip_guidance_enabled:
            offset = self.contact_residual_analytic_tip_guidance_offset_m
            tip_tx = raw_wrench[..., 3] - offset * raw_wrench[..., 1]
            tip_ty = raw_wrench[..., 4] + offset * raw_wrench[..., 0]
            direction = torch.stack((-tip_ty, tip_tx), dim=-1)
            moment_norm = torch.linalg.vector_norm(
                direction, dim=-1, keepdim=True
            )
            unit_direction = direction / moment_norm.clamp_min(1.0e-9)
            strength = (
                (
                    moment_norm
                    - self.contact_residual_analytic_tip_guidance_threshold_nm
                )
                / self.contact_residual_analytic_tip_guidance_width_nm
            ).clamp(0.0, 1.0)
            analytic_guidance[..., :2] = (
                unit_direction
                * strength
                * near_contact.unsqueeze(-1)
                * self.contact_residual_analytic_tip_guidance_action_magnitude
            )
        residual = torch.tanh(
            self.contact_residual(torch.cat((contact_latent, contact_value), -1))
        )
        axial_residual = torch.tanh(self.contact_axial_branch(value))
        if self.contact_residual_analytic_tip_guidance_override_planar:
            planar_override = (
                torch.linalg.vector_norm(
                    analytic_guidance[..., :2], dim=-1, keepdim=True
                )
                > 0.0
            ).to(base_output)
            base_output = base_output.clone()
            base_output[..., :2] = (
                base_output[..., :2] * (1.0 - planar_override)
            )
        output = self.deterministic_output(
            base_output
            + gate * self.contact_residual_action_scale.to(residual) * residual
            + gate
            * self.contact_axial_action_scale.to(axial_residual)
            * axial_residual
            + analytic_guidance
        )
        if self.onnx:
            return output, hidden, cell
        return output

    @torch.jit.export
    def reset(self) -> None:
        self.hidden_state.zero_()
        self.cell_state.zero_()
        self.contact_hidden_state.zero_()
        self.contact_cell_state.zero_()
