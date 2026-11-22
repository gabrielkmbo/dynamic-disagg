"""Link model: how long a KV handoff takes, and which link a pair of ranks uses."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict

from constants import HEAD_DIM, NUM_KV_HEADS, NUM_LAYERS

# One key and one value tensor per layer, BF16.
KV_BYTES_PER_TOKEN = NUM_LAYERS * 2 * NUM_KV_HEADS * HEAD_DIM * 2


@dataclass(frozen=True)
class Link:
    """A transfer takes `latency_s + bytes / bandwidth`; transfers do not contend."""

    bandwidth_gbps: float
    latency_s: float = 0.0

    def transfer_s(self, nbytes: int) -> float:
        return self.latency_s + nbytes * 8 / (self.bandwidth_gbps * 1e9)


@dataclass(frozen=True)
class SimConfig:
    """Everything that parameterises a simulated run.

    intra     link between two ranks on the same host
    inter     link between ranks on different hosts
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

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)
