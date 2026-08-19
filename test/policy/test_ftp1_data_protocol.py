from __future__ import annotations

import numpy as np
import torch

from openpi.dataset_zarr import _apply_uas_dimension_contract
from openpi.normalization import calculate_norm_stats
from policy.FTP.contract import FTP1_ACTION_UAS_INDICES
from policy.FTP.contract import FTP1_STATE_UAS_INDICES


def test_uas_dimension_contract_masks_state_and_action_values() -> None:
    states = np.zeros((1, 120), dtype=np.float32)
    states[0, :9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    states[0, 9:16] = np.arange(7, dtype=np.float32) + 0.5
    states[0, 44] = 0.012
    actions = np.full((3, 120), 7.0, dtype=np.float32)
    actions[:, :9] = np.arange(27, dtype=np.float32).reshape(3, 9)
    action_mask = np.ones_like(actions)

    masked_state, state_dim_mask, masked_actions, masked_action_mask = (
        _apply_uas_dimension_contract(
            states,
            np.asarray([True]),
            actions,
            action_mask,
            state_uas_indices=FTP1_STATE_UAS_INDICES,
            action_uas_indices=FTP1_ACTION_UAS_INDICES,
        )
    )

    expected_state_mask = np.zeros((1, 120), dtype=np.bool_)
    expected_state_mask[..., list(FTP1_STATE_UAS_INDICES)] = True
    np.testing.assert_array_equal(state_dim_mask, expected_state_mask)
    np.testing.assert_array_equal(masked_state[..., 9:16], states[..., 9:16])
    np.testing.assert_array_equal(masked_state[..., 44], states[..., 44])
    np.testing.assert_array_equal(masked_state[..., :9], 0.0)
    np.testing.assert_array_equal(masked_actions[..., :9], actions[..., :9])
    np.testing.assert_array_equal(masked_actions[..., 9:], 0.0)
    np.testing.assert_array_equal(masked_action_mask[..., :9], 1.0)
    np.testing.assert_array_equal(masked_action_mask[..., 9:], 0.0)


def test_norm_stats_use_state_and_action_dimension_masks() -> None:
    state = torch.zeros((2, 1, 120), dtype=torch.float32)
    state[:, 0, 9] = torch.tensor([1.0, 3.0])
    state[:, 0, 44] = torch.tensor([0.01, 0.03])
    state_mask = torch.zeros_like(state, dtype=torch.bool)
    state_mask[..., list(FTP1_STATE_UAS_INDICES)] = True

    actions = torch.zeros((2, 2, 120), dtype=torch.float32)
    actions[..., 0] = torch.tensor([[0.0, 2.0], [4.0, 6.0]])
    action_mask = torch.zeros_like(actions, dtype=torch.bool)
    action_mask[..., list(FTP1_ACTION_UAS_INDICES)] = True

    stats = calculate_norm_stats(
        {
            "norm_time_dim": False,
            "norm_type": "zscore",
            "data_cache": {"state": [state], "actions": [actions]},
            "data_norm_dim": {
                "state": list(FTP1_STATE_UAS_INDICES),
                "actions": list(FTP1_ACTION_UAS_INDICES),
            },
        },
        data_cache_action_mask=[action_mask],
        data_cache_state_mask=[state_mask],
    )

    assert stats["norm_dim"]["state"] == list(FTP1_STATE_UAS_INDICES)
    assert stats["norm_dim"]["actions"] == list(FTP1_ACTION_UAS_INDICES)
    np.testing.assert_allclose(stats["params"]["state"]["mean"][0], 2.0)
    np.testing.assert_allclose(stats["params"]["state"]["mean"][-1], 0.02)
    np.testing.assert_allclose(stats["params"]["actions"]["mean"][0], 3.0)

