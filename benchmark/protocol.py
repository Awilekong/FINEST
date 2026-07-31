"""Versioned WebSocket transport shared by every InsertJoco policy."""

from __future__ import annotations

import asyncio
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
from .contract import ObservationRequirements
from .contract import validate_action
from .contract import validate_benchmark_observation


PROTOCOL_VERSION = "insertjoco.policy.msgpack.v2"
POLICY_METADATA_VERSION = "insertjoco.policy.metadata.v4"
MAX_MESSAGE_BYTES = 64 * 1024 * 1024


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
    observation_contract: Literal["benchmark_observation.v3"]
    preprocessing_owner: Literal["policy_server"]
    action_normalization: Literal["server_denormalized"]
    session_reset: Literal["required"]
    action_execution_owner: Literal["policy_server"]
    requires_observation_every_step: Literal[True] = True


class _PolicyExecution(_MetadataModel):
    strategy: Literal[
        "sequential_non_overlapping",
        "receding_horizon",
        "temporal_ensemble",
        "reactive",
    ]
    prediction_horizon: int = Field(gt=0)
    response_horizon: Literal[1] = 1


class _PolicyMetadata(_MetadataModel):
    protocol: str
    metadata_version: str
    policy_name: str = Field(min_length=1)
    policy_revision: str = Field(min_length=1)
    supported_task_ids: list[str] = Field(min_length=1)
    task_mode: Literal["insert_only", "grasp_then_insert"]
    action_spec: _ActionSpecMetadata
    execution: _PolicyExecution
    capabilities: _PolicyCapabilities
    observation_requirements: ObservationRequirements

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
        return self


@dataclass(frozen=True)
class PolicyPrediction:
    action: np.ndarray
    action_spec_id: str
    diagnostics: dict[str, Any] | None = None


class PolicyProtocolError(RuntimeError):
    """A stable, machine-readable protocol failure."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = str(code)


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
        validated_metadata = _PolicyMetadata.model_validate(adapter.metadata)
        self._observation_requirements = validated_metadata.observation_requirements
        self._inference_lock: asyncio.Lock | None = None
        self._active_session_id: str | None = None
        self._active_connection_id: str | None = None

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
        self._active_session_id = None
        self._active_connection_id = None
        async with websockets.asyncio.server.serve(
            self._handler,
            self.host,
            self.port,
            compression=None,
            max_size=MAX_MESSAGE_BYTES,
        ) as server:
            logger.info("Policy server listening on {}:{}", self.host, self.port)
            if stop_event is None:
                await server.serve_forever()
            else:
                while not stop_event.is_set():
                    await asyncio.sleep(0.05)

    async def _handler(self, websocket) -> None:
        import websockets

        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self.adapter.metadata))
        connection_id = str(uuid.uuid4())
        active_session_id: str | None = None
        try:
            async for encoded in websocket:
                request = msgpack_numpy.unpackb(encoded)
                request_id = str(request.get("request_id", ""))
                message_type = request.get("type")
                try:
                    if message_type == "ping":
                        data = {"pong": True}
                    elif message_type == "start_session":
                        requested_session_id = str(
                            request.get("session_id") or ""
                        )
                        if not requested_session_id:
                            raise PolicyProtocolError(
                                "INVALID_REQUEST",
                                "start_session requires a non-empty session_id",
                            )
                        assert self._inference_lock is not None
                        async with self._inference_lock:
                            if (
                                self._active_connection_id is not None
                                and self._active_connection_id != connection_id
                            ):
                                raise PolicyProtocolError(
                                    "BUSY",
                                    "policy server already has an active session",
                                )
                            data = await asyncio.to_thread(
                                self.adapter.reset,
                                dict(request.get("payload") or {}),
                            )
                            self._active_session_id = requested_session_id
                            self._active_connection_id = connection_id
                            active_session_id = requested_session_id
                    elif message_type == "end_session":
                        requested_session_id = str(request.get("session_id") or "")
                        if requested_session_id != active_session_id:
                            raise PolicyProtocolError(
                                "SESSION_MISMATCH",
                                "end_session requires this connection's active session",
                            )
                        assert self._inference_lock is not None
                        async with self._inference_lock:
                            if (
                                self._active_session_id == requested_session_id
                                and self._active_connection_id == connection_id
                            ):
                                self._active_session_id = None
                                self._active_connection_id = None
                        active_session_id = None
                        data = {"ended": True}
                    elif message_type == "infer":
                        requested_session_id = str(
                            request.get("session_id") or ""
                        )
                        if requested_session_id != active_session_id:
                            raise PolicyProtocolError(
                                "SESSION_REQUIRED",
                                "infer requires this connection's active session",
                            )
                        observation = request.get("payload", {}).get("observation")
                        if not isinstance(observation, dict):
                            raise PolicyProtocolError(
                                "INVALID_REQUEST",
                                "infer requires payload.observation",
                            )
                        try:
                            validate_benchmark_observation(
                                observation,
                                self._observation_requirements,
                            )
                        except (TypeError, ValueError) as error:
                            raise PolicyProtocolError(
                                "INVALID_OBSERVATION", str(error)
                            ) from error
                        started = time.perf_counter()
                        assert self._inference_lock is not None
                        async with self._inference_lock:
                            if (
                                requested_session_id != self._active_session_id
                                or connection_id != self._active_connection_id
                            ):
                                raise PolicyProtocolError(
                                    "SESSION_MISMATCH",
                                    "infer session lease is no longer active",
                                )
                            prediction = await asyncio.to_thread(
                                self.adapter.predict, observation
                            )
                        data = self._prediction_data(prediction)
                        data["server_inference_ms"] = (
                            time.perf_counter() - started
                        ) * 1000.0
                    else:
                        raise PolicyProtocolError(
                            "INVALID_REQUEST",
                            f"Unsupported request type {message_type!r}",
                        )
                    response = {
                        "status": "ok",
                        "request_id": request_id,
                        "type": message_type,
                        "data": data,
                    }
                except PolicyProtocolError as error:
                    response = {
                        "status": "error",
                        "request_id": request_id,
                        "type": message_type,
                        "error": {"code": error.code, "message": str(error)},
                    }
                except Exception as error:
                    logger.exception("Policy request failed: {}", message_type)
                    response = {
                        "status": "error",
                        "request_id": request_id,
                        "type": message_type,
                        "error": {
                            "code": "INFERENCE_ERROR"
                            if message_type == "infer"
                            else "INTERNAL_ERROR",
                            "message": str(error),
                        },
                    }
                await websocket.send(packer.pack(response))
        except websockets.ConnectionClosed:
            pass
        finally:
            if active_session_id is not None:
                assert self._inference_lock is not None
                async with self._inference_lock:
                    if self._active_connection_id == connection_id:
                        self._active_session_id = None
                        self._active_connection_id = None

    def _prediction_data(self, prediction: PolicyPrediction) -> dict[str, Any]:
        spec = action_spec_from_metadata(self.adapter.metadata)
        if prediction.action_spec_id != spec.spec_id:
            raise ValueError("Policy prediction action spec differs from handshake metadata")
        action = validate_action(prediction.action, spec)
        return {
            "action": action,
            "action_spec_id": spec.spec_id,
            "diagnostics": prediction.diagnostics or {},
        }


class WebSocketPolicyClient:
    """Synchronous transport proxy for a remote policy service."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        connect_timeout_s: float = 300.0,
        request_timeout_s: float = 10.0,
        inference_timeout_s: float = 30.0,
    ) -> None:
        import websockets.sync.client

        self.uri = f"ws://{host}:{int(port)}"
        self.request_timeout_s = float(request_timeout_s)
        self.inference_timeout_s = float(inference_timeout_s)
        if self.request_timeout_s <= 0.0 or self.inference_timeout_s <= 0.0:
            raise ValueError("Policy client timeouts must be positive")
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
                self.metadata = msgpack_numpy.unpackb(
                    self._connection.recv(timeout=self.request_timeout_s)
                )
                validate_policy_metadata(self.metadata)
                break
            except OSError:
                if time.monotonic() - started >= connect_timeout_s:
                    raise TimeoutError(f"Policy server unavailable: {self.uri}") from None
                time.sleep(0.25)

    def close(self) -> None:
        if self._session_id is not None:
            try:
                self.end_session()
            except Exception:
                logger.warning("Failed to end policy session during client close")
        self._connection.close()

    def _request(
        self,
        message_type: str,
        payload: dict[str, Any],
        *,
        timeout_s: float,
    ) -> dict[str, Any]:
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
        try:
            response = msgpack_numpy.unpackb(
                self._connection.recv(timeout=timeout_s)
            )
        except TimeoutError as error:
            raise TimeoutError(
                f"Policy request timed out: type={message_type} "
                f"timeout_s={timeout_s}"
            ) from error
        round_trip_ms = (time.perf_counter() - round_trip_started) * 1000.0
        if response.get("request_id") != request_id:
            raise RuntimeError("Policy server response request_id mismatch")
        if response.get("status") != "ok":
            error = response.get("error", {})
            raise PolicyProtocolError(
                str(error.get("code") or "UNKNOWN"),
                str(error.get("message") or "policy request failed"),
            )
        return {**response, "transport": {"round_trip_ms": round_trip_ms}}

    def start_session(
        self,
        *,
        session_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._session_id is not None:
            self.end_session()
        self._session_id = session_id or str(uuid.uuid4())
        try:
            return self._request(
                "start_session",
                context or {},
                timeout_s=self.request_timeout_s,
            )["data"]
        except Exception:
            self._session_id = None
            raise

    def end_session(self) -> dict[str, Any]:
        if self._session_id is None:
            return {"ended": False}
        try:
            return self._request(
                "end_session",
                {},
                timeout_s=self.request_timeout_s,
            )["data"]
        finally:
            self._session_id = None

    def ping(self) -> dict[str, Any]:
        """Verify that the connected policy service is responsive."""
        return self._request(
            "ping",
            {},
            timeout_s=self.request_timeout_s,
        )["transport"]

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        if self._session_id is None:
            raise RuntimeError(
                "WebSocketPolicyClient.start_session() is required before infer()"
            )
        response = self._request(
            "infer",
            {"observation": observation},
            timeout_s=self.inference_timeout_s,
        )
        data = response["data"]
        spec = action_spec_from_metadata(self.metadata)
        action = validate_action(data["action"], spec)
        if data.get("action_spec_id") != spec.spec_id:
            raise RuntimeError("Policy response action_spec_id mismatch")
        data["action"] = action
        return response


__all__ = [
    "MAX_MESSAGE_BYTES",
    "POLICY_METADATA_VERSION",
    "PROTOCOL_VERSION",
    "PolicyAdapter",
    "PolicyPrediction",
    "PolicyProtocolError",
    "WebSocketPolicyClient",
    "WebSocketPolicyServer",
    "action_spec_from_metadata",
    "validate_policy_metadata",
]
