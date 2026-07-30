from __future__ import annotations

import numpy as np

from benchmark.action_execution import RecedingHorizonActionChunkExecutor
from benchmark.contract import SINGLE_ARM_DELTA_POSE_6D
from envs.assets import load_insert_asset
from policy.DP.contract import DP_CONTRACT_V2, dp_state, validate_action_chunk
from policy.RDP.contract import RDP_CONTRACT_V2, rdp_contract_for_task_mode
from policy.ViTacFormer.contract import VITACFORMER_CONTRACT_V2
from policy.pi05.contract import (
    PI05_LEROBOT_CONTRACT_V2,
    validate_state_action,
)


def test_every_grasp_then_insert_policy_contract_has_gripper_io() -> None:
    assert (PI05_LEROBOT_CONTRACT_V2.state_dim, PI05_LEROBOT_CONTRACT_V2.action_dim) == (
        14,
        7,
    )
    assert (
        VITACFORMER_CONTRACT_V2.proprio_dim,
        VITACFORMER_CONTRACT_V2.action_dim,
    ) == (8, 7)
    assert (DP_CONTRACT_V2.state_dim, DP_CONTRACT_V2.action_dim) == (14, 7)
    assert PI05_LEROBOT_CONTRACT_V2.training_action_target == "demonstration_action"
    assert VITACFORMER_CONTRACT_V2.action_source == "demonstration_action"
    assert DP_CONTRACT_V2.training_action_target == "demonstration_action"
    assert RDP_CONTRACT_V2.model_action_dim == 10
    assert RDP_CONTRACT_V2.benchmark_action_dim == 7
    assert RDP_CONTRACT_V2.gripper_action_source == "demonstration_action[6]"
    assert rdp_contract_for_task_mode("grasp_then_insert") is RDP_CONTRACT_V2


def test_grasp_then_insert_state_and_action_validators_accept_7d_data() -> None:
    validate_state_action(
        np.zeros((3, 14), dtype=np.float32),
        np.zeros((3, 7), dtype=np.float32),
        length=3,
        contract=PI05_LEROBOT_CONTRACT_V2,
    )
    assert dp_state(
        np.zeros(7),
        np.zeros(6),
        0.04,
        contract=DP_CONTRACT_V2,
    ).shape == (14,)
    assert validate_action_chunk(
        np.zeros((6, 7)),
        chunk_size=6,
        contract=DP_CONTRACT_V2,
    ).shape == (6, 7)


def test_receding_horizon_discards_the_unexecuted_chunk_tail() -> None:
    executor = RecedingHorizonActionChunkExecutor(
        SINGLE_ARM_DELTA_POSE_6D,
        chunk_size=4,
        execution_horizon=2,
    )
    query_count = 0

    def infer(_observation):
        nonlocal query_count
        query_count += 1
        actions = np.full((4, 6), query_count, dtype=np.float32)
        actions[:, 0] += np.arange(4)
        return {
            "data": {
                "actions": actions,
                "server_inference_ms": 1.0,
                "diagnostics": {},
            },
            "transport": {"round_trip_ms": 2.0},
        }

    steps = [executor.next_action({}, infer) for _ in range(4)]
    assert [step.queried for step in steps] == [True, False, True, False]
    assert [float(step.action[0]) for step in steps] == [1.0, 2.0, 2.0, 3.0]
    assert query_count == 2
    assert all(step.diagnostics["discarded_actions"] == 2 for step in steps)


def test_generated_asset_identity_has_a_content_fingerprint() -> None:
    asset = load_insert_asset("circle_clearance_2mm_rect_fixture_rlscale1p5_v2")
    assert len(asset.sha256) == 64
    assert asset.sha256 == load_insert_asset(asset.asset_id).sha256
