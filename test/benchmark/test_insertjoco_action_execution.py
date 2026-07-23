from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.action_execution import (  # noqa: E402
    TemporalEnsembleActionChunkExecutor,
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
