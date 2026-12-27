"""Blender <-> Engine Live-Link newline-delimited JSON TCP client (`Phase 4`)."""

import json
import socket
import time
from typing import Any, Dict, Tuple


def push_livelink_event(
    host: str,
    port: int,
    payload: Dict[str, Any],
    timeout_sec: float = 2.0,
) -> Tuple[Dict[str, Any], float]:
    """Sends one JSON line to `engine_runtime::LiveLinkServer` and returns `(ack, roundtrip_ms)`."""
    raw = (json.dumps(payload) + "\n").encode("utf-8")
    t0 = time.perf_counter()
    with socket.create_connection((host, int(port)), timeout=timeout_sec) as sock:
        sock.settimeout(timeout_sec)
        sock.sendall(raw)
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
    rt_ms = (time.perf_counter() - t0) * 1000.0
    line = buf.split(b"\n", 1)[0].decode("utf-8").strip()
    ack = json.loads(line) if line else {"ok": False, "error": "empty ack"}
    return ack, rt_ms
