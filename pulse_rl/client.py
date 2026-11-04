"""
Protocol v3 TCP Client for PULSE's ``AIGymServer``.

Connects to the standalone PULSE AI Training Worker over TCP (default port 5555),
verifies the Protocol v3 ``hello`` handshake (newline-delimited JSON), receives
per-step state payloads, sends RL actions (including ``duty_cycle_period`` and
``imu_only_percentage``) plus reward telemetry, and triggers episode resets.
"""

from __future__ import annotations

import json
import socket
import time
from typing import Any, Dict, List, Optional, Union

from src.api.ai_gym_server import PROTOCOL_VERSION, _MAX_LINE_BYTES


class PulseTCPClient:
    """Client for the newline-delimited JSON Protocol v3 exposed by ``AIGymServer``."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5555,
        timeout: float = 15.0,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.timeout = float(timeout)
        self._sock: Optional[socket.socket] = None
        self._rx_buffer: bytes = b""
        self.hello_info: Dict[str, Any] = {}

    @property
    def connected(self) -> bool:
        return self._sock is not None

    def connect(self, retries: int = 20, retry_delay: float = 0.25) -> Dict[str, Any]:
        """Connect to ``AIGymServer`` and validate the Protocol v3 ``hello`` frame."""
        self.close()
        last_err: Optional[Exception] = None
        for attempt in range(max(1, int(retries))):
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(self.timeout)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.connect((self.host, self.port))
                self._sock = sock
                self._rx_buffer = b""
                hello = self._recv_frame()
                if not isinstance(hello, dict) or hello.get("type") != "hello":
                    raise RuntimeError(f"Expected 'hello' frame, got: {hello!r}")
                version = hello.get("protocol_version")
                if version != PROTOCOL_VERSION:
                    raise RuntimeError(
                        f"Protocol mismatch: client={PROTOCOL_VERSION}, server={version}"
                    )
                self.hello_info = hello
                return hello
            except Exception as exc:
                last_err = exc
                self.close()
                if attempt + 1 < retries:
                    time.sleep(retry_delay)
        raise ConnectionError(
            f"Could not connect to PULSE AIGymServer at {self.host}:{self.port}: {last_err}"
        )

    def receive_states(self) -> List[Dict[str, Any]]:
        """Block until the next state message arrives and return its per-agent state list."""
        while True:
            msg = self._recv_frame()
            if isinstance(msg, list):
                return msg
            if isinstance(msg, dict):
                msg_type = msg.get("type")
                if msg_type == "error":
                    raise RuntimeError(f"Server error ({msg.get('code')}): {msg.get('message')}")
                if msg_type in ("hello", "ack"):
                    continue
                if msg_type == "state" and "states" in msg:
                    states = msg.get("states")
                    return list(states) if isinstance(states, list) else []
                # Single-agent state dict
                if "agent_id" in msg or "tag_position_gt" in msg:
                    return [msg]

    def send_action(
        self,
        action: Union[Dict[str, Any], List[Dict[str, Any]]],
        step_rewards: Optional[List[float]] = None,
        cumulative_rewards: Optional[List[float]] = None,
    ) -> None:
        """Send an ``action`` frame to ``AIGymServer`` with optional reward telemetry."""
        payload: Dict[str, Any] = {
            "protocol_version": PROTOCOL_VERSION,
            "action": action,
        }
        if step_rewards is not None or cumulative_rewards is not None:
            payload["metrics"] = {
                "step_rewards": list(step_rewards or []),
                "cumulative_rewards": list(cumulative_rewards or []),
            }
        self._send_frame(payload)

    def reset(self) -> List[Dict[str, Any]]:
        """Send a ``{"command": "reset"}`` frame and return the first post-reset state list."""
        self._send_frame({
            "command": "reset",
            "protocol_version": PROTOCOL_VERSION,
        })
        return self.receive_states()

    def close(self) -> None:
        """Close the underlying TCP socket."""
        sock = self._sock
        self._sock = None
        self._rx_buffer = b""
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    # ── newline-delimited JSON framing helpers ─────────────────────────────

    def _send_frame(self, payload: Dict[str, Any]) -> None:
        if self._sock is None:
            raise ConnectionError("PulseTCPClient is not connected.")
        raw = (json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        if len(raw) > _MAX_LINE_BYTES:
            raise ValueError(f"Frame exceeds _MAX_LINE_BYTES ({len(raw)} > {_MAX_LINE_BYTES})")
        self._sock.sendall(raw)

    def _recv_frame(self) -> Any:
        if self._sock is None:
            raise ConnectionError("PulseTCPClient is not connected.")
        while True:
            while b"\n" in self._rx_buffer:
                line, self._rx_buffer = self._rx_buffer.split(b"\n", 1)
                line = line.strip()
                if not line:
                    continue
                return json.loads(line.decode("utf-8"))
            chunk = self._sock.recv(65536)
            if not chunk:
                raise EOFError("PULSE AIGymServer closed the connection.")
            self._rx_buffer += chunk
            if len(self._rx_buffer) > _MAX_LINE_BYTES:
                raise RuntimeError("Incoming frame exceeded _MAX_LINE_BYTES")
