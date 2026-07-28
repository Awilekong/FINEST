"""Versioned WebSocket transport shared by every InsertJoco policy."""

from __future__ import annotations

import asyncio
import os
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from loguru import logger
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import msgpack_numpy
from .contract import ActionSpec
from .contract import BENCHMARK_OBSERVATION_CONTRACT_ID
from .contract import validate_action


PROTOCOL_VERSION = "insertjoco.policy.msgpack.v1"
POLICY_METADATA_VERSION = "insertjoco.policy.metadata.v2"
MAX_MESSAGE_BYTES = 64 * 1024 * 1024


def _environment_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _observation_trace_summary(observation: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key, value in observation.items():
        if isinstance(value, dict):
            summary[key] = {
                child_key: list(np.asarray(child_value).shape)
                for child_key, child_value in value.items()
            }
        elif isinstance(value, np.ndarray):
            summary[key] = list(value.shape)
        else:
            summary[key] = type(value).__name__
    return summary


class _MetadataModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class _ActionSpecMetadata(_MetadataModel):
    spec_id: str = Field(min_length=1)
    shape: list[int] = Field(min_length=1)
    order: list[str]
    semantics: str

    @model_validator(mode="after")
    def _positive_shape(self) -> "_ActionSpecMetadata":
        if any(value <= 0 for value in self.shape):
            raise ValueError("shape must contain positive dimensions")
        return self


class _PolicyCapabilities(_MetadataModel):
    observation_contract: Literal["benchmark_observation.v1"]
    preprocessing_owner: Literal["policy_server"]
    action_normalization: Literal["server_denormalized"]
    session_reset: Literal["required"]
    action_execution_owner: Literal["evaluation"]
    supported_action_execution: list[
        Literal["sequential_non_overlapping", "temporal_ensemble"]
    ] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_execution_strategies(self) -> "_PolicyCapabilities":
        if len(self.supported_action_execution) != len(
            set(self.supported_action_execution)
        ):
            raise ValueError("supported_action_execution must not contain duplicates")
        return self


class _PolicyMetadata(_MetadataModel):
    protocol: str
    metadata_version: str
    policy_name: str = Field(min_length=1)
    supported_task_ids: list[str] = Field(min_length=1)
    action_spec: _ActionSpecMetadata
    action_chunk_size: int = Field(gt=0)
    chunk_execution: Literal["sequential_non_overlapping"]
    temporal_aggregation: Literal[False]
    capabilities: _PolicyCapabilities

    @model_validator(mode="after")
    def _protocol_and_tasks(self) -> "_PolicyMetadata":
        if self.protocol != PROTOCOL_VERSION:
            raise ValueError(f"protocol must be {PROTOCOL_VERSION}")
        if self.metadata_version != POLICY_METADATA_VERSION:
            raise ValueError(f"metadata_version must be {POLICY_METADATA_VERSION}")
        if any(not task_id for task_id in self.supported_task_ids):
            raise ValueError("supported_task_ids must contain non-empty names")
        if len(self.supported_task_ids) != len(set(self.supported_task_ids)):
            raise ValueError("supported_task_ids must not contain duplicates")
        if (
            self.capabilities.observation_contract
            != BENCHMARK_OBSERVATION_CONTRACT_ID
        ):
            raise ValueError("Unsupported benchmark observation contract")
        if (
            self.chunk_execution
            not in self.capabilities.supported_action_execution
        ):
            raise ValueError(
                "chunk_execution must appear in supported_action_execution"
            )
        return self


@dataclass(frozen=True)
class PolicyPrediction:
    actions: np.ndarray
    action_spec_id: str
    diagnostics: dict[str, Any] | None = None


class PolicyAdapter(Protocol):
    @property
    def metadata(self) -> dict[str, Any]: ...

    def reset(self, episode_context: dict[str, Any]) -> dict[str, Any]: ...

    def predict(self, observation: dict[str, Any]) -> PolicyPrediction: ...


def validate_policy_metadata(metadata: dict[str, Any]) -> None:
    _PolicyMetadata.model_validate(metadata)


def action_spec_from_metadata(metadata: dict[str, Any]) -> ActionSpec:
    value = _PolicyMetadata.model_validate(metadata).action_spec
    return ActionSpec(
        spec_id=value.spec_id,
        shape=tuple(value.shape),
        order=tuple(value.order),
        semantics=value.semantics,
    )


class WebSocketPolicyServer:
    """Async WebSocket transport for a policy adapter."""

    def __init__(self, adapter: PolicyAdapter, *, host: str, port: int) -> None:
        self.adapter = adapter
        self.host = str(host)
        self.port = int(port)
        if not 1 <= self.port <= 65535:
            raise ValueError("Policy server port must be in [1, 65535]")
        validate_policy_metadata(adapter.metadata)
        self._inference_lock: asyncio.Lock | None = None
        self._trace_policy_io = _environment_flag("INSERTJOCO_TRACE_POLICY_IO")

    @property
    def metadata(self) -> dict[str, Any]:
        return self.adapter.metadata

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    def serve_until(self, stop_event: threading.Event) -> None:
        asyncio.run(self.run(stop_event))

    async def run(self, stop_event: threading.Event | None = None) -> None:
        import websockets.asyncio.server

        self._inference_lock = asyncio.Lock()
        async with websockets.asyncio.server.serve(
            self._handler,
            self.host,
            self.port,
            compression=None,
            max_size=MAX_MESSAGE_BYTES,
        ) as server:
            logger.info("Policy server listening on {}:{}", self.host, self.port)
            if self._trace_policy_io:
                logger.info("Policy I/O tracing enabled")
            if stop_event is None:
                await server.serve_forever()
            else:
                while not stop_event.is_set():
                    await asyncio.sleep(0.05)

    async def _handler(self, websocket) -> None:
        import websockets

        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self.adapter.metadata))
        active_session_id: str | None = None
        try:
            async for encoded in websocket:
                request = msgpack_numpy.unpackb(encoded)
                request_id = str(request.get("request_id", ""))
                message_type = request.get("type")
                try:
                    if message_type == "ping":
                        data = {"pong": True}
                    elif message_type == "reset":
                        active_session_id = str(request.get("session_id") or "")
                        if not active_session_id:
                            raise ValueError("reset requires a non-empty session_id")
                        data = self.adapter.reset(dict(request.get("payload") or {}))
                    elif message_type == "infer":
                        if request.get("session_id") != active_session_id:
                            raise ValueError("infer requires the active reset session_id")
                        observation = request.get("payload", {}).get("observation")
                        if not isinstance(observation, dict):
                            raise ValueError("infer requires payload.observation")
                        if self._trace_policy_io:
                            logger.info(
                                "Policy I/O receive session={} request={} observation={}",
                                active_session_id,
                                request_id,
                                _observation_trace_summary(observation),
                            )
                        started = time.perf_counter()
                        assert self._inference_lock is not None
                        async with self._inference_lock:
                            prediction = await asyncio.to_thread(self.adapter.predict, observation)
                        data = self._prediction_data(prediction)
                        data["server_inference_ms"] = (time.perf_counter() - started) * 1000.0
                        if self._trace_policy_io:
                            logger.info(
                                "Policy I/O send session={} request={} actions={} inference_ms={:.3f}",
                                active_session_id,
                                request_id,
                                list(np.asarray(data["actions"]).shape),
                                data["server_inference_ms"],
                            )
                    else:
                        raise ValueError(f"Unsupported request type {message_type!r}")
                    response = {
                        "status": "ok",
                        "request_id": request_id,
                        "type": message_type,
                        "data": data,
                    }
                except Exception as error:
                    logger.exception("Policy request failed: {}", message_type)
                    response = {
                        "status": "error",
                        "request_id": request_id,
                        "type": message_type,
                        "error": {"type": type(error).__name__, "message": str(error)},
                    }
                await websocket.send(packer.pack(response))
        except websockets.ConnectionClosed:
            return

    def _prediction_data(self, prediction: PolicyPrediction) -> dict[str, Any]:
        spec = action_spec_from_metadata(self.adapter.metadata)
        if prediction.action_spec_id != spec.spec_id:
            raise ValueError("Policy prediction action spec differs from handshake metadata")
        actions = np.asarray(prediction.actions, dtype=np.float32)
        expected_tail = spec.shape
        if actions.ndim != len(expected_tail) + 1 or tuple(actions.shape[1:]) != expected_tail:
            raise ValueError(
                f"Policy action chunk must have shape [T, {expected_tail}], got {actions.shape}"
            )
        if actions.shape[0] <= 0 or not np.isfinite(actions).all():
            raise ValueError("Policy action chunk must be non-empty and finite")
        if actions.shape[0] != int(self.adapter.metadata["action_chunk_size"]):
            raise ValueError("Policy action chunk length differs from handshake metadata")
        return {
            "actions": actions,
            "action_spec_id": spec.spec_id,
            "diagnostics": prediction.diagnostics or {},
        }


class WebSocketPolicyClient:
    """Synchronous transport proxy for a remote policy service."""

    def __init__(self, host: str, port: int, *, connect_timeout_s: float = 300.0) -> None:
        import websockets.sync.client

        self.uri = f"ws://{host}:{int(port)}"
        self._packer = msgpack_numpy.Packer()
        self._sequence = 0
        self._session_id: str | None = None
        started = time.monotonic()
        while True:
            try:
                self._connection = websockets.sync.client.connect(
                    self.uri,
                    compression=None,
                    max_size=MAX_MESSAGE_BYTES,
                    open_timeout=min(30.0, connect_timeout_s),
                    ping_interval=None,
                    proxy=None,
                )
                self.metadata = msgpack_numpy.unpackb(self._connection.recv())
                validate_policy_metadata(self.metadata)
                break
            except OSError:
                if time.monotonic() - started >= connect_timeout_s:
                    raise TimeoutError(f"Policy server unavailable: {self.uri}") from None
                time.sleep(0.25)

    def close(self) -> None:
        self._connection.close()

    def _request(self, message_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        self._sequence += 1
        request_id = f"{self._sequence:08d}"
        request = {
            "type": message_type,
            "request_id": request_id,
            "session_id": self._session_id,
            "payload": payload,
        }
        round_trip_started = time.perf_counter()
        self._connection.send(self._packer.pack(request))
        response = msgpack_numpy.unpackb(self._connection.recv())
        round_trip_ms = (time.perf_counter() - round_trip_started) * 1000.0
        if response.get("request_id") != request_id:
            raise RuntimeError("Policy server response request_id mismatch")
        if response.get("status") != "ok":
            error = response.get("error", {})
            raise RuntimeError(f"Policy server {error.get('type')}: {error.get('message')}")
        return {**response, "transport": {"round_trip_ms": round_trip_ms}}

    def reset(self, *, session_id: str | None = None, context: dict[str, Any] | None = None) -> dict:
        self._session_id = session_id or str(uuid.uuid4())
        return self._request("reset", context or {})["data"]

    def ping(self) -> dict[str, Any]:
        """Verify that the connected policy service is responsive."""
        return self._request("ping", {})["transport"]

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        if self._session_id is None:
            raise RuntimeError(
                "WebSocketPolicyClient.reset() is required before infer()"
            )
        response = self._request("infer", {"observation": observation})
        data = response["data"]
        spec = action_spec_from_metadata(self.metadata)
        actions = np.asarray(data["actions"], dtype=np.float32)
        for action in actions:
            validate_action(action, spec)
        if data.get("action_spec_id") != spec.spec_id:
            raise RuntimeError("Policy response action_spec_id mismatch")
        data["actions"] = actions
        return response


# Compatibility aliases for integrations using the former transport names.
PolicyClient = WebSocketPolicyClient
PolicyServer = WebSocketPolicyServer


__all__ = [
    "MAX_MESSAGE_BYTES",
    "POLICY_METADATA_VERSION",
    "PROTOCOL_VERSION",
    "PolicyAdapter",
    "PolicyClient",
    "PolicyPrediction",
    "PolicyServer",
    "WebSocketPolicyClient",
    "WebSocketPolicyServer",
    "action_spec_from_metadata",
    "validate_policy_metadata",
]
