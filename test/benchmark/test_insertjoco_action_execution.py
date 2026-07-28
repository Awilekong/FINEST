from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.action_execution import (  # noqa: E402
    RecedingHorizonActionChunkExecutor,
    TemporalEnsembleActionChunkExecutor,
    make_action_chunk_executor,
)
from benchmark.contract import SINGLE_ARM_DELTA_POSE_6D  # noqa: E402


def test_temporal_ensemble_blends_overlapping_chunks_without_changing_default() -> None:
    chunks = iter(
        [
            np.asarray([[0.0] * 6, [10.0] * 6, [20.0] * 6], dtype=np.float32),
            np.asarray([[100.0] * 6, [110.0] * 6, [120.0] * 6], dtype=np.float32),
        ]
    )

    def infer(_observation):
        return {
            "data": {
                "actions": next(chunks),
                "server_inference_ms": 2.0,
                "diagnostics": {},
            },
            "transport": {"round_trip_ms": 3.0},
        }

    executor = TemporalEnsembleActionChunkExecutor(
        SINGLE_ARM_DELTA_POSE_6D,
        chunk_size=3,
        decay=math.log(2.0),
        query_interval=1,
    )
    first = executor.next_action({}, infer)
    second = executor.next_action({}, infer)

    np.testing.assert_allclose(first.action, np.zeros(6, dtype=np.float32))
    np.testing.assert_allclose(second.action, np.full(6, 70.0, dtype=np.float32))
    assert first.queried is True
    assert second.queried is True
    assert second.diagnostics["contributing_chunks"] == 2
    np.testing.assert_allclose(second.diagnostics["weights"], [1 / 3, 2 / 3])


def test_receding_horizon_discards_unused_actions_before_requerying() -> None:
    chunks = iter(
        [
            np.asarray([[0.0] * 6, [10.0] * 6, [20.0] * 6], dtype=np.float32),
            np.asarray([[100.0] * 6, [110.0] * 6, [120.0] * 6], dtype=np.float32),
        ]
    )

    def infer(_observation):
        return {
            "data": {
                "actions": next(chunks),
                "server_inference_ms": 2.0,
                "diagnostics": {},
            },
            "transport": {"round_trip_ms": 3.0},
        }

    executor = RecedingHorizonActionChunkExecutor(
        SINGLE_ARM_DELTA_POSE_6D,
        chunk_size=3,
        execution_horizon=2,
    )
    first = executor.next_action({}, infer)
    second = executor.next_action({}, infer)
    third = executor.next_action({}, infer)

    np.testing.assert_allclose(first.action, np.zeros(6, dtype=np.float32))
    np.testing.assert_allclose(second.action, np.full(6, 10.0, dtype=np.float32))
    np.testing.assert_allclose(third.action, np.full(6, 100.0, dtype=np.float32))
    assert first.queried is True
    assert second.queried is False
    assert third.queried is True
    assert third.diagnostics["execution_horizon"] == 2
    assert third.diagnostics["discarded_actions"] == 1


def test_receding_horizon_one_executes_only_each_new_chunks_first_action() -> None:
    chunks = iter(
        [
            np.asarray([[0.0] * 6, [10.0] * 6, [20.0] * 6], dtype=np.float32),
            np.asarray([[100.0] * 6, [110.0] * 6, [120.0] * 6], dtype=np.float32),
        ]
    )

    def infer(_observation):
        return {
            "data": {
                "actions": next(chunks),
                "server_inference_ms": 2.0,
                "diagnostics": {},
            },
            "transport": {"round_trip_ms": 3.0},
        }

    executor = RecedingHorizonActionChunkExecutor(
        SINGLE_ARM_DELTA_POSE_6D,
        chunk_size=3,
        execution_horizon=1,
    )
    first = executor.next_action({}, infer)
    second = executor.next_action({}, infer)

    np.testing.assert_allclose(first.action, np.zeros(6, dtype=np.float32))
    np.testing.assert_allclose(second.action, np.full(6, 100.0, dtype=np.float32))
    assert first.queried is True
    assert second.queried is True
    assert first.buffered_actions_remaining == 0
    assert second.buffered_actions_remaining == 0


def test_receding_horizon_rejects_execution_horizon_above_chunk_size() -> None:
    with pytest.raises(ValueError, match="cannot exceed action_chunk_size"):
        RecedingHorizonActionChunkExecutor(
            SINGLE_ARM_DELTA_POSE_6D,
            chunk_size=3,
            execution_horizon=4,
        )


def test_receding_horizon_factory_uses_evaluation_execution_horizon() -> None:
    executor = make_action_chunk_executor(
        {
            "action_execution": {
                "strategy": "receding_horizon",
                "execution_horizon": 1,
            }
        },
        {
            "policy_name": "test",
            "action_chunk_size": 10,
            "chunk_execution": "sequential_non_overlapping",
            "temporal_aggregation": False,
            "capabilities": {
                "action_execution_owner": "evaluation",
                "supported_action_execution": [
                    "sequential_non_overlapping",
                    "receding_horizon",
                ],
            },
        },
        SINGLE_ARM_DELTA_POSE_6D,
    )

    assert isinstance(executor, RecedingHorizonActionChunkExecutor)
