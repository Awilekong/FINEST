"""Synchronous client for the single-arm insertion policy server."""

from __future__ import annotations

import os
import time
import uuid

import websockets.sync.client

from . import msgpack_numpy


class WebsocketPolicyClient:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 10093,
        *,
        connect_timeout_s: float = 300.0,
    ) -> None:
        self._uri = f"ws://{host}:{int(port)}"
        self._packer = msgpack_numpy.Packer()
        self._sequence = 0
        self._session_id: str | None = None
        self._connection, self._metadata = self._connect(connect_timeout_s)

    def _connect(self, timeout_s: float):
        for key in (
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
        ):
            os.environ.pop(key, None)
        started = time.monotonic()
        while True:
            try:
                connection = websockets.sync.client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    open_timeout=min(30.0, timeout_s),
                    ping_interval=None,
                )
                metadata = msgpack_numpy.unpackb(connection.recv())
                return connection, metadata
            except OSError:
                if time.monotonic() - started >= timeout_s:
                    raise TimeoutError(f"Policy server did not start within {timeout_s}s: {self._uri}")
                time.sleep(0.25)

    @property
    def metadata(self) -> dict:
        return self._metadata

    def close(self) -> None:
        self._connection.close()

    def ping(self) -> dict:
        return self._request("ping", payload={})["data"]

    def reset(self, *, session_id: str | None = None, seed: int | None = None) -> dict:
        self._session_id = session_id or uuid.uuid4().hex
        return self._request("reset", payload={"seed": seed})["data"]

    def infer(self, payload: dict) -> dict:
        if self._session_id is None:
            raise RuntimeError("reset() must be called before infer()")
        return self._request("infer", payload=payload)

    def _request(self, message_type: str, *, payload: dict) -> dict:
        self._sequence += 1
        request_id = f"{self._sequence:08d}"
        request = {
            "type": message_type,
            "request_id": request_id,
            "session_id": self._session_id,
            "payload": payload,
        }
        serialization_started = time.perf_counter()
        encoded = self._packer.pack(request)
        serialization_ms = (time.perf_counter() - serialization_started) * 1000.0
        round_trip_started = time.perf_counter()
        self._connection.send(encoded)
        response = self._connection.recv()
        round_trip_ms = (time.perf_counter() - round_trip_started) * 1000.0
        if isinstance(response, str):
            raise RuntimeError(f"Policy server failed:\n{response}")
        decoded = msgpack_numpy.unpackb(response)
        if decoded.get("request_id") != request_id:
            raise RuntimeError("Policy response request_id mismatch")
        if decoded.get("status") != "ok":
            error = decoded.get("error", {})
            raise RuntimeError(f"{error.get('type', 'ServerError')}: {error.get('message', error)}")
        decoded["transport"] = {
            "request_serialization_ms": serialization_ms,
            "round_trip_ms": round_trip_ms,
        }
        return decoded
