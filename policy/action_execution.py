"""Policy-owned temporal execution for model action chunks."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

ChunkPredictor = Callable[[], np.ndarray]


@dataclass(frozen=True)
class ExecutedAction:
    action: np.ndarray
    diagnostics: dict[str, object]


class SequentialChunkExecutor:
    def __init__(self, prediction_horizon: int) -> None:
        if prediction_horizon <= 0:
            raise ValueError("prediction_horizon must be positive")
        self.prediction_horizon = int(prediction_horizon)
        self._pending: deque[np.ndarray] = deque()

    def reset(self) -> None:
        self._pending.clear()

    def step(self, predict_chunk: ChunkPredictor) -> ExecutedAction:
        queried = not self._pending
        if queried:
            chunk = np.asarray(predict_chunk(), dtype=np.float32)
            if chunk.ndim != 2 or chunk.shape[0] != self.prediction_horizon:
                raise ValueError(
                    "Policy chunk shape does not match configured prediction horizon"
                )
            if not np.isfinite(chunk).all():
                raise ValueError("Policy chunk contains NaN or Inf")
            self._pending.extend(action.copy() for action in chunk)
        action = self._pending.popleft()
        return ExecutedAction(
            action=action,
            diagnostics={
                "queried_model": queried,
                "buffered_actions_remaining": len(self._pending),
            },
        )


class RecedingHorizonExecutor:
    def __init__(self, prediction_horizon: int, execution_horizon: int = 1) -> None:
        if not 1 <= execution_horizon <= prediction_horizon:
            raise ValueError(
                "execution_horizon must be within the prediction horizon"
            )
        self.prediction_horizon = int(prediction_horizon)
        self.execution_horizon = int(execution_horizon)
        self._pending: deque[np.ndarray] = deque()

    def reset(self) -> None:
        self._pending.clear()

    def step(self, predict_chunk: ChunkPredictor) -> ExecutedAction:
        queried = not self._pending
        if queried:
            chunk = np.asarray(predict_chunk(), dtype=np.float32)
            if (
                chunk.ndim != 2
                or chunk.shape[0] != self.prediction_horizon
                or not np.isfinite(chunk).all()
            ):
                raise ValueError("Policy returned an invalid receding-horizon chunk")
            self._pending.extend(
                action.copy() for action in chunk[: self.execution_horizon]
            )
        action = self._pending.popleft()
        return ExecutedAction(
            action=action,
            diagnostics={
                "queried_model": queried,
                "execution_horizon": self.execution_horizon,
                "buffered_actions_remaining": len(self._pending),
            },
        )


class TemporalEnsembleExecutor:
    def __init__(
        self,
        prediction_horizon: int,
        *,
        decay: float = 0.01,
        query_interval: int = 1,
    ) -> None:
        if prediction_horizon <= 0 or query_interval <= 0:
            raise ValueError("horizon and query_interval must be positive")
        if decay < 0.0:
            raise ValueError("decay must be non-negative")
        self.prediction_horizon = int(prediction_horizon)
        self.decay = float(decay)
        self.query_interval = int(query_interval)
        self._step = 0
        self._chunks: list[tuple[int, np.ndarray]] = []

    def reset(self) -> None:
        self._step = 0
        self._chunks.clear()

    def step(self, predict_chunk: ChunkPredictor) -> ExecutedAction:
        queried = self._step % self.query_interval == 0
        if queried:
            chunk = np.asarray(predict_chunk(), dtype=np.float32)
            if (
                chunk.ndim != 2
                or chunk.shape[0] != self.prediction_horizon
                or not np.isfinite(chunk).all()
            ):
                raise ValueError("Policy returned an invalid temporal-ensemble chunk")
            self._chunks.append((self._step, chunk.copy()))
        candidates: list[np.ndarray] = []
        ages: list[int] = []
        retained: list[tuple[int, np.ndarray]] = []
        for start, chunk in self._chunks:
            offset = self._step - start
            if 0 <= offset < len(chunk):
                retained.append((start, chunk))
                candidates.append(chunk[offset])
                ages.append(self._step - start)
        self._chunks = retained
        if not candidates:
            raise RuntimeError("Temporal ensemble has no action for the current step")
        weights = np.exp(-self.decay * np.asarray(ages, dtype=np.float64))
        weights /= weights.sum()
        action = np.sum(
            np.stack(candidates, axis=0) * weights[:, None],
            axis=0,
            dtype=np.float64,
        ).astype(np.float32)
        diagnostics = {
            "queried_model": queried,
            "ensemble_candidates": len(candidates),
            "query_interval": self.query_interval,
            "decay": self.decay,
        }
        self._step += 1
        return ExecutedAction(action=action, diagnostics=diagnostics)


__all__ = [
    "ExecutedAction",
    "RecedingHorizonExecutor",
    "SequentialChunkExecutor",
    "TemporalEnsembleExecutor",
]
