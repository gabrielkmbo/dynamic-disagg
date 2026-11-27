"""The simulator's two faces toward a worker: its control client and its KV transport.

A worker in simulation mode is handed one SimClient in place of both the
ControlClient and the `transfer` module. Nothing else about the worker changes.

Control side. Every message carries `deliver_t`, the time at which it takes
effect, and is withheld from the worker until the worker's clock reaches it.
The real delay of the link between hosts therefore never shows up in the
results, provided the message physically arrives before it is due. A message
that arrives after `deliver_t` is delivered at once and reported to the
controller as SIM_LATE.

Transport side. No KV bytes move. A transfer is ready when both the send and
the receive are posted; between hosts it then waits its turn for the link.
Its handles complete when the clock passes the instant it is delivered. The decode worker admits a
synthetic cache of the right shape.

Decode workers read a clock that runs `lag_s` behind, so that messages from
prefill workers always arrive early. See docs/kv-sim/DESIGN.md, section 5.
"""

from __future__ import annotations

import heapq
import itertools
import time
from queue import Queue
from typing import Any, Callable, Dict, List, Tuple

from sim.link import KV_BYTES_PER_TOKEN, SimConfig


class _StampedQueue(Queue):
    """Records when each message physically arrived, in wall time."""

    def put(self, msg, *args, **kwargs):
        msg["_recv_t"] = time.time()
        super().put(msg, *args, **kwargs)


class _Handle:
    """Stands in for an NCCL Work handle."""

    def __init__(self, completed: Callable[[], bool]):
        self.is_completed = completed


class GpuKv:
    """What is device-specific about a handoff, on a GPU (DESIGN.md, D10).

    Packing is real: a real sender pays for it and holds the payload. The
    cache a receiver admits is a view of one random buffer of the right size.
    """

    def __init__(self):
        self._pool = None

    def pack_kv(self, cache, request_id: int, seq_len: int):
        import transfer
        return transfer.pack_kv(cache, request_id, seq_len)

    def synthetic(self, seq_len: int, device):
        import torch
        n = KV_BYTES_PER_TOKEN * seq_len // 2
        if self._pool is None or self._pool.numel() < n:
            self._pool = torch.empty(n, dtype=torch.bfloat16, device=device).normal_()
        return self._pool[:n]

    def finish_recv_kv(self, buffer, seq_len: int):
        import transfer
        return transfer.finish_recv_kv(buffer, seq_len)


class SimClient:
    def __init__(self, inner, rank: int, role: str, cfg: SimConfig, kv=None):
        self.inner = inner
        self.rank = rank
        self.cfg = cfg
        self.kv = GpuKv() if kv is None else kv
        self.lag = cfg.lag_s if role == "decode" else 0.0
        inner.inbox = _StampedQueue()

        self._held: List[Tuple[float, int, Dict[str, Any]]] = []   # by deliver_t
        self._order = itertools.count()
        self._send_t: Dict[int, float] = {}    # rid -> when its send was posted
        self._done_t: Dict[int, float] = {}    # rid -> when its transfer completes

    def now(self) -> float:
        return time.time() - self.lag

    # -- control client -----------------------------------------------------

    def send(self, obj: Dict[str, Any]) -> None:
        obj.setdefault("deliver_t", self.now())
        self.inner.send(obj)

    def drain(self) -> List[Dict[str, Any]]:
        """Every message that is due, in the order it takes effect."""
        self._ingest()
        now, out = self.now(), []
        while self._held and self._held[0][0] <= now:
            out.append(heapq.heappop(self._held)[2])
        return out

    def close(self) -> None:
        self.inner.close()

    def _ingest(self) -> None:
        for msg in self.inner.drain():
            due = msg.get("deliver_t", 0.0)
            late = msg.pop("_recv_t") - self.lag - due
            if "deliver_t" in msg and late > 0:
                self.inner.send({"type": "SIM_LATE", "of": msg["type"], "late_s": late})
            if msg["type"] == "KV_DONE":
                self._done_t[msg["rid"]] = msg["done_t"]
                continue
            if msg["type"] == "HANDOFF":
                # HANDOFF leaves the prefill worker as it posts the send.
                self._send_t[msg["rid"]] = due
            heapq.heappush(self._held, (due, next(self._order), msg))

    # -- KV transport (same interface as transfer.py) -----------------------

    def pack_kv(self, cache, request_id: int, seq_len: int):
        return self.kv.pack_kv(cache, request_id, seq_len)

    def send_kv_async(self, payload, request_id: int, dst_rank: int) -> List[_Handle]:
        def completed() -> bool:
            self._ingest()   # the worker does not drain while it waits on sends
            return self._done_t.get(request_id, float("inf")) <= self.now()
        return [_Handle(completed)]

    def recv_kv_async(self, request_id: int, seq_len: int, src_rank: int, device):
        ready = max(self._send_t.pop(request_id), self.now())
        done = self.cfg.kv_done_t(src_rank, self.rank, seq_len, ready)
        self.inner.send({"type": "KV_DONE", "to": src_rank, "rid": request_id,
                         "done_t": done, "deliver_t": done})
        return [_Handle(lambda: done <= self.now())], self.kv.synthetic(seq_len, device)

    def finish_recv_kv(self, buffer, seq_len: int):
        return self.kv.finish_recv_kv(buffer, seq_len)
