from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from policy.action_execution import TemporalEnsembleExecutor


def test_temporal_ensemble_default_matches_upstream_vitacformer() -> None:
    executor = TemporalEnsembleExecutor(prediction_horizon=1)

    result = executor.step(
        lambda: np.zeros((1, 6), dtype=np.float32)
    )

    assert result.diagnostics["decay"] == 0.01
    assert result.diagnostics["query_interval"] == 1


def test_policy_server_temporal_ensemble_blends_overlapping_chunks() -> None:
    chunks = iter(
        [
            np.asarray([[0.0] * 7, [10.0] * 7, [20.0] * 7], dtype=np.float32),
            np.asarray([[100.0] * 7, [110.0] * 7, [120.0] * 7], dtype=np.float32),
        ]
    )
    executor = TemporalEnsembleExecutor(
        prediction_horizon=3,
        decay=math.log(2.0),
        query_interval=1,
    )

    first = executor.step(lambda: next(chunks))
    second = executor.step(lambda: next(chunks))

    np.testing.assert_allclose(first.action, np.zeros(7, dtype=np.float32))
    np.testing.assert_allclose(second.action, np.full(7, 70.0, dtype=np.float32))
    assert first.diagnostics["queried_model"] is True
    assert second.diagnostics["ensemble_candidates"] == 2
