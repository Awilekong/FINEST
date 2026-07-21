"""StarVLA-style websocket policy transport with reset semantics."""

from __future__ import annotations

import asyncio
import logging
import threading
import traceback

import websockets
import websockets.asyncio.server

from . import msgpack_numpy


class WebsocketPolicyServer:
    def __init__(
        self,
        policy,
        *,
        host: str = "0.0.0.0",
        port: int = 10093,
        metadata: dict | None = None,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = int(port)
        self._metadata = metadata or {}

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    def serve_until(self, stop_event: threading.Event) -> None:
        asyncio.run(self.run(stop_event))

    async def run(self, stop_event: threading.Event | None = None) -> None:
        async with websockets.asyncio.server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
        ) as server:
            logging.info("Policy server listening on %s:%d", self._host, self._port)
            if stop_event is None:
                await server.serve_forever()
            else:
                while not stop_event.is_set():
                    await asyncio.sleep(0.05)

    async def _handler(self, websocket: websockets.asyncio.server.ServerConnection) -> None:
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self._metadata))
        try:
            async for encoded in websocket:
                request = msgpack_numpy.unpackb(encoded)
                response = self._route_message(request)
                await websocket.send(packer.pack(response))
        except websockets.ConnectionClosed:
            return
        except Exception:
            logging.exception("Policy websocket handler failed")
            await websocket.send(traceback.format_exc())

    def _route_message(self, request: dict) -> dict:
        request_id = request.get("request_id", "")
        message_type = request.get("type")
        session_id = request.get("session_id")
        try:
            if message_type == "ping":
                data = {"pong": True}
            elif message_type == "reset":
                payload = request.get("payload") or {}
                data = self._policy.reset(session_id=session_id, seed=payload.get("seed"))
            elif message_type == "infer":
                data = self._policy.infer(
                    session_id=session_id,
                    payload=request.get("payload"),
                )
            else:
                raise ValueError(f"Unsupported request type {message_type!r}")
            return {
                "status": "ok",
                "request_id": request_id,
                "type": message_type,
                "data": data,
            }
        except Exception as error:
            logging.exception("Policy request failed: type=%s request_id=%s", message_type, request_id)
            return {
                "status": "error",
                "request_id": request_id,
                "type": message_type,
                "error": {"type": type(error).__name__, "message": str(error)},
            }
