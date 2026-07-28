"""Explicit benchmark-side strategies for executing policy action chunks."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import numpy as np

from .contract import ActionSpec
from .contract import validate_action


Infer = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class ActionExecutionStep:
    action: np.ndarray
    queried: bool
    buffered_actions_remaining: int
    server_inference_ms: float
    network_round_trip_ms: float
    diagnostics: dict[str, Any]


class ActionChunkExecutor(Protocol):
    strategy: str

    @property
    def pending_action_count(self) -> int: ...

    def next_action(
        self,
        observation: dict[str, Any],
        infer: Infer,
    ) -> ActionExecutionStep: ...


def _response_values(response: dict[str, Any]) -> tuple[np.ndarray, float, float, dict]:
    data = response["data"]
    return (
        np.asarray(data["actions"], dtype=np.float32),
        float(data["server_inference_ms"]),
        float(response["transport"]["round_trip_ms"]),
        dict(data.get("diagnostics") or {}),
    )


class SequentialActionChunkExecutor:
    """Consume a complete chunk before requesting the next one."""

    strategy = "sequential_non_overlapping"

    def __init__(self, action_spec: ActionSpec) -> None:
        self._action_spec = action_spec
        self._buffer: deque[np.ndarray] = deque()

    @property
    def pending_action_count(self) -> int:
        return len(self._buffer)

    def next_action(
        self,
        observation: dict[str, Any],
        infer: Infer,
    ) -> ActionExecutionStep:
        queried = not self._buffer
        inference_ms = 0.0
        round_trip_ms = 0.0
        diagnostics: dict[str, Any] = {
            "strategy": self.strategy,
            "contributing_chunks": 1,
        }
        if queried:
            actions, inference_ms, round_trip_ms, server_diagnostics = (
                _response_values(infer(observation))
            )
            self._buffer.extend(actions)
            diagnostics["server"] = server_diagnostics
        action = validate_action(self._buffer.popleft(), self._action_spec)
        return ActionExecutionStep(
            action=action,
            queried=queried,
            buffered_actions_remaining=len(self._buffer),
            server_inference_ms=inference_ms,
            network_round_trip_ms=round_trip_ms,
            diagnostics=diagnostics,
        )


class RecedingHorizonActionChunkExecutor:
    """Execute the leading actions of a chunk, then replan from a new observation."""

    strategy = "receding_horizon"

    def __init__(
        self,
        action_spec: ActionSpec,
        *,
        chunk_size: int,
        execution_horizon: int,
    ) -> None:
        if execution_horizon <= 0:
            raise ValueError("receding horizon execution_horizon must be positive")
        if execution_horizon > chunk_size:
            raise ValueError(
                "receding horizon execution_horizon cannot exceed action_chunk_size"
            )
        self._action_spec = action_spec
        self._chunk_size = int(chunk_size)
        self._execution_horizon = int(execution_horizon)
        self._buffer: deque[np.ndarray] = deque()

    @property
    def pending_action_count(self) -> int:
        return len(self._buffer)

    def next_action(
        self,
        observation: dict[str, Any],
        infer: Infer,
    ) -> ActionExecutionStep:
        queried = not self._buffer
        inference_ms = 0.0
        round_trip_ms = 0.0
        diagnostics: dict[str, Any] = {
            "strategy": self.strategy,
            "contributing_chunks": 1,
            "execution_horizon": self._execution_horizon,
            "discarded_actions": self._chunk_size - self._execution_horizon,
        }
        if queried:
            actions, inference_ms, round_trip_ms, server_diagnostics = (
                _response_values(infer(observation))
            )
            if len(actions) != self._chunk_size:
                raise ValueError(
                    "Policy action chunk length changed after the metadata handshake"
                )
            self._buffer.extend(actions[: self._execution_horizon])
            diagnostics["server"] = server_diagnostics
        action = validate_action(self._buffer.popleft(), self._action_spec)
        return ActionExecutionStep(
            action=action,
            queried=queried,
            buffered_actions_remaining=len(self._buffer),
            server_inference_ms=inference_ms,
            network_round_trip_ms=round_trip_ms,
            diagnostics=diagnostics,
        )


@dataclass(frozen=True)
class _PredictionChunk:
    start_step: int
    actions: np.ndarray


class TemporalEnsembleActionChunkExecutor:
    """Blend overlapping predictions with higher weight on newer chunks."""

    strategy = "temporal_ensemble"

    def __init__(
        self,
        action_spec: ActionSpec,
        *,
        chunk_size: int,
        decay: float,
        query_interval: int,
    ) -> None:
        if query_interval > chunk_size:
            raise ValueError(
                "temporal ensemble query_interval cannot exceed action_chunk_size"
            )
        self._action_spec = action_spec
        self._chunk_size = int(chunk_size)
        self._decay = float(decay)
        self._query_interval = int(query_interval)
        self._step = 0
        self._chunks: list[_PredictionChunk] = []

    @property
    def pending_action_count(self) -> int:
        return sum(
            max(0, chunk.start_step + len(chunk.actions) - self._step)
            for chunk in self._chunks
        )

    def next_action(
        self,
        observation: dict[str, Any],
        infer: Infer,
    ) -> ActionExecutionStep:
        self._chunks = [
            chunk
            for chunk in self._chunks
            if chunk.start_step + len(chunk.actions) > self._step
        ]
        queried = self._step % self._query_interval == 0 or not self._chunks
        inference_ms = 0.0
        round_trip_ms = 0.0
        server_diagnostics: dict[str, Any] = {}
        if queried:
            actions, inference_ms, round_trip_ms, server_diagnostics = (
                _response_values(infer(observation))
            )
            if len(actions) != self._chunk_size:
                raise ValueError(
                    "Policy action chunk length changed after the metadata handshake"
                )
            self._chunks.append(_PredictionChunk(self._step, actions.copy()))

        candidates: list[np.ndarray] = []
        ages: list[int] = []
        for chunk in self._chunks:
            offset = self._step - chunk.start_step
            if 0 <= offset < len(chunk.actions):
                candidates.append(chunk.actions[offset])
                ages.append(offset)
        if not candidates:
            raise RuntimeError("Temporal ensemble has no prediction for the current step")

        relative_ages = np.asarray(ages, dtype=np.float64)
        relative_ages -= relative_ages.min()
        weights = np.exp(-self._decay * relative_ages)
        weights /= weights.sum()
        stacked = np.stack(candidates).astype(np.float64, copy=False)
        action = validate_action(
            np.sum(stacked * weights[:, None], axis=0).astype(np.float32),
            self._action_spec,
        )
        self._step += 1
        return ActionExecutionStep(
            action=action,
            queried=queried,
            buffered_actions_remaining=self.pending_action_count,
            server_inference_ms=inference_ms,
            network_round_trip_ms=round_trip_ms,
            diagnostics={
                "strategy": self.strategy,
                "contributing_chunks": len(candidates),
                "prediction_ages": ages,
                "weights": weights.tolist(),
                "server": server_diagnostics,
            },
        )


def make_action_chunk_executor(
    config: dict[str, Any],
    metadata: dict[str, Any],
    action_spec: ActionSpec,
) -> ActionChunkExecutor:
    """Validate the advertised capabilities and construct the selected strategy."""
    if metadata.get("chunk_execution") != "sequential_non_overlapping":
        raise ValueError("Policy metadata declares an unsupported default chunk execution")
    if metadata.get("temporal_aggregation") is not False:
        raise ValueError("Server-side temporal aggregation is not supported")

    capabilities = metadata.get("capabilities")
    if not isinstance(capabilities, dict):
        raise ValueError("Policy metadata is missing capabilities")
    if capabilities.get("action_execution_owner") != "evaluation":
        raise ValueError("Policy metadata must assign action execution to evaluation")

    execution = dict(config.get("action_execution") or {})
    strategy = str(execution.get("strategy", "sequential_non_overlapping"))
    supported = capabilities.get("supported_action_execution")
    if not isinstance(supported, list) or strategy not in supported:
        raise ValueError(
            f"Policy {metadata['policy_name']!r} does not support action execution "
            f"strategy {strategy!r}"
        )
    if strategy == "sequential_non_overlapping":
        return SequentialActionChunkExecutor(action_spec)
    if strategy == "receding_horizon":
        return RecedingHorizonActionChunkExecutor(
            action_spec,
            chunk_size=int(metadata["action_chunk_size"]),
            execution_horizon=int(execution.get("execution_horizon", 1)),
        )
    if strategy == "temporal_ensemble":
        return TemporalEnsembleActionChunkExecutor(
            action_spec,
            chunk_size=int(metadata["action_chunk_size"]),
            decay=float(execution.get("temporal_ensemble_decay", 0.25)),
            query_interval=int(execution.get("query_interval", 1)),
        )
    raise ValueError(f"Unknown action execution strategy {strategy!r}")


__all__ = [
    "ActionChunkExecutor",
    "ActionExecutionStep",
    "RecedingHorizonActionChunkExecutor",
    "SequentialActionChunkExecutor",
    "TemporalEnsembleActionChunkExecutor",
    "make_action_chunk_executor",
]
