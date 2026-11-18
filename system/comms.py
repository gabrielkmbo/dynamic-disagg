"""
Control plane: length-prefixed JSON over TCP.

PROVIDED -- do not modify.

This is the CPU-side channel that carries request metadata, handoff notices,
and completion reports. It is deliberately separate from the NCCL data plane
that carries KV tensors; see the handout, Appendix A.1, for why.

Topology is a star. The controller runs a server; every worker connects to it
as a client. Worker-to-worker control messages (specifically HANDOFF) are
relayed through the controller, which keeps the connection count linear
instead of quadratic.

We use plain sockets and JSON rather than torch.distributed.rpc because it is
transparent, you can print-debug it, and the split between this channel and
NCCL is visible in the code rather than hidden behind an abstraction.
"""

from __future__ import annotations

import json
import socket
import struct
import threading
from queue import Empty, Queue
from typing import Any, Callable, Dict, List, Optional

from constants import SOCKET_TIMEOUT_S

_HEADER = struct.Struct("!I")  # 4-byte big-endian length prefix


# ---------------------------------------------------------------------------
# Framing
# ---------------------------------------------------------------------------

def _send_msg(sock: socket.socket, obj: Dict[str, Any]) -> None:
    payload = json.dumps(obj).encode("utf-8")
    sock.sendall(_HEADER.pack(len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(sock: socket.socket) -> Optional[Dict[str, Any]]:
    header = _recv_exact(sock, _HEADER.size)
    if header is None:
        return None
    (length,) = _HEADER.unpack(header)
    payload = _recv_exact(sock, length)
    if payload is None:
        return None
    return json.loads(payload.decode("utf-8"))


# ---------------------------------------------------------------------------
# Server side (controller)
# ---------------------------------------------------------------------------

class ControlServer:
    """Accepts one connection per worker and demultiplexes their messages.

    Every message received from any worker is pushed onto a single inbox
    queue, annotated with the sending rank. The controller drains that queue
    in its main loop.
    """

    def __init__(self, host: str, port: int, expected_workers: int):
        self.host = host
        self.port = port
        self.expected = expected_workers
        self.inbox: "Queue[Dict[str, Any]]" = Queue()

        self._conns: Dict[int, socket.socket] = {}
        # One lock per connection, held for a whole send: the dispatcher and
        # the main loop both send, and interleaved writes to one socket would
        # corrupt the length-prefixed framing.
        self._send_locks: Dict[int, threading.Lock] = {}
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._stop = threading.Event()

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(expected_workers + 4)

        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    def _accept_loop(self) -> None:
        while not self._stop.is_set() and len(self._conns) < self.expected:
            try:
                self._sock.settimeout(1.0)
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            conn.settimeout(SOCKET_TIMEOUT_S)
            hello = _recv_msg(conn)
            if hello is None or hello.get("type") != "HELLO":
                conn.close()
                continue
            rank = int(hello["rank"])
            with self._lock:
                self._conns[rank] = conn
                self._send_locks[rank] = threading.Lock()
            threading.Thread(
                target=self._reader_loop, args=(rank, conn), daemon=True
            ).start()
            if len(self._conns) == self.expected:
                self._ready.set()

    def _reader_loop(self, rank: int, conn: socket.socket) -> None:
        while not self._stop.is_set():
            try:
                msg = _recv_msg(conn)
            except socket.timeout:
                continue            # idle, not dead
            except OSError:
                return
            if msg is None:
                return
            msg["_from"] = rank
            self.inbox.put(msg)

    def wait_ready(self, timeout: float = 600.0) -> None:
        if not self._ready.wait(timeout):
            raise RuntimeError(
                f"only {len(self._conns)}/{self.expected} workers connected"
            )

    def send_to(self, rank: int, obj: Dict[str, Any]) -> None:
        with self._lock:
            conn = self._conns.get(rank)
            send_lock = self._send_locks.get(rank)
        if conn is None:
            raise RuntimeError(f"no connection to rank {rank}")
        with send_lock:
            _send_msg(conn, obj)

    def broadcast(self, obj: Dict[str, Any]) -> None:
        with self._lock:
            ranks = list(self._conns.keys())
        for r in ranks:
            try:
                self.send_to(r, obj)
            except OSError:
                pass

    def poll(self, timeout: float = 0.01) -> Optional[Dict[str, Any]]:
        try:
            return self.inbox.get(timeout=timeout)
        except Empty:
            return None

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            for conn in self._conns.values():
                try:
                    conn.close()
                except OSError:
                    pass
            self._conns.clear()
        try:
            self._sock.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Client side (workers)
# ---------------------------------------------------------------------------

class ControlClient:
    """A worker's connection to the controller.

    Incoming messages are read by a background thread into a queue so that the
    worker's main loop can poll without blocking on the socket while it is
    busy running GPU work.
    """

    def __init__(self, host: str, port: int, rank: int, retries: int = 120):
        self.rank = rank
        self.inbox: "Queue[Dict[str, Any]]" = Queue()
        self._stop = threading.Event()

        last_err: Optional[Exception] = None
        for _ in range(retries):
            try:
                self._sock = socket.create_connection((host, port), timeout=5.0)
                break
            except OSError as exc:  # controller may not be up yet
                last_err = exc
                self._stop.wait(0.5)
        else:
            raise RuntimeError(f"rank {rank} could not reach controller: {last_err}")

        self._sock.settimeout(SOCKET_TIMEOUT_S)
        _send_msg(self._sock, {"type": "HELLO", "rank": rank})

        self._reader = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader.start()

    def _reader_loop(self) -> None:
        while not self._stop.is_set():
            try:
                msg = _recv_msg(self._sock)
            except socket.timeout:
                continue            # idle, not dead
            except OSError:
                return
            if msg is None:
                return
            self.inbox.put(msg)

    def send(self, obj: Dict[str, Any]) -> None:
        _send_msg(self._sock, obj)

    def poll(self) -> Optional[Dict[str, Any]]:
        """Non-blocking. Returns None if no message is waiting."""
        try:
            return self.inbox.get_nowait()
        except Empty:
            return None

    def poll_blocking(self, timeout: float) -> Optional[Dict[str, Any]]:
        try:
            return self.inbox.get(timeout=timeout)
        except Empty:
            return None

    def drain(self) -> List[Dict[str, Any]]:
        """Return every message currently queued, without blocking."""
        out: List[Dict[str, Any]] = []
        while True:
            msg = self.poll()
            if msg is None:
                return out
            out.append(msg)

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
