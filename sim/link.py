"""Link model: how long a KV handoff takes, and which link a pair of ranks uses."""

from __future__ import annotations

import fcntl
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict

from constants import HEAD_DIM, NUM_KV_HEADS, NUM_LAYERS

# One key and one value tensor per layer, BF16.
KV_BYTES_PER_TOKEN = NUM_LAYERS * 2 * NUM_KV_HEADS * HEAD_DIM * 2

PIPE_DIR = tempfile.gettempdir()


@dataclass(frozen=True)
class Link:
    """A transfer that has the link to itself takes `latency_s + bytes / bandwidth`."""

    bandwidth_gbps: float
    latency_s: float = 0.0

    def transfer_s(self, nbytes: int) -> float:
        return self.latency_s + nbytes * 8 / (self.bandwidth_gbps * 1e9)


class Pipe:
    """One direction of the link between two hosts (DESIGN.md, D3).

    Transfers hold the pipe one at a time, first come first served. Every receiver
    of a direction runs on the destination host, so the time at which the pipe
    frees is kept there, in a file the decode workers lock. A time left by an
    earlier run is in the past and changes nothing; two simulated runs of one
    user on one host at the same time would share their pipes.
    """

    def __init__(self, name: str):
        self.path = Path(PIPE_DIR) / f"kvsim-pipe-{os.getuid()}-{name}"

    def reserve(self, ready_t: float, seconds: float) -> float:
        """Hold the pipe for `seconds` from `ready_t` or when it frees; when it frees again."""
        with open(self.path, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            free_t = max(ready_t, float(f.read() or 0.0)) + seconds
            f.seek(0)
            f.truncate()
            f.write(repr(free_t))
        return free_t


@dataclass(frozen=True)
class SimConfig:
    """Everything that parameterises a simulated run.

    intra     link between two ranks on the same host; transfers do not share it
    inter     link between ranks on different hosts; transfers queue for it
    lag_s     how far decode workers' clocks run behind prefill workers'
    lead_s    how far ahead of its arrival the controller dispatches a request
    hosts     rank -> host name; ranks missing from the map share one host
    """

    intra: Link
    inter: Link
    lag_s: float = 0.040
    lead_s: float = 0.100
    hosts: Dict[int, str] = field(default_factory=dict)

    def link(self, src: int, dst: int) -> Link:
        same = self.hosts.get(src) == self.hosts.get(dst)
        return self.intra if same else self.inter

    def kv_transfer_s(self, src: int, dst: int, seq_len: int) -> float:
        return self.link(src, dst).transfer_s(KV_BYTES_PER_TOKEN * seq_len)

    def kv_done_t(self, src: int, dst: int, seq_len: int, ready_t: float) -> float:
        """When a transfer both sides are ready for at `ready_t` is delivered."""
        link = self.link(src, dst)
        seconds = link.transfer_s(KV_BYTES_PER_TOKEN * seq_len) - link.latency_s
        a, b = self.hosts.get(src), self.hosts.get(dst)
        sent_t = ready_t + seconds if a == b else Pipe(f"{a}-{b}").reserve(ready_t, seconds)
        return sent_t + link.latency_s

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)
