"""
Per-request metric collection and SLO attainment.

Everything the figures consume comes from here. The per-token timestamp
array is recorded in full (not just its mean) because the interference figure
needs the individual inter-token gaps.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class RequestRecord:
    """One request's complete timeline."""

    rid: int
    prompt_len: int
    output_len: int

    arrival_t: float = 0.0
    dispatch_t: float = 0.0          # controller handed it to a prefill worker
    prefill_start_t: float = 0.0
    prefill_end_t: float = 0.0       # first token exists at this instant
    transfer_start_t: float = 0.0
    transfer_end_t: float = 0.0
    admit_t: float = 0.0             # entered the decode batch
    done_t: float = 0.0

    prefill_rank: int = -1
    decode_rank: int = -1

    token_times: List[float] = field(default_factory=list)
    tokens: List[int] = field(default_factory=list)

    # -- derived ------------------------------------------------------------

    @property
    def ttft(self) -> float:
        """Time to first token, measured from arrival."""
        if not self.token_times:
            return float("inf")
        return self.token_times[0] - self.arrival_t

    @property
    def tpot(self) -> float:
        """Mean time per output token, excluding the first.

        This is the definition DistServe uses: the average gap between
        successive generated tokens. A request that produced only one token
        has no meaningful TPOT and reports 0.0.
        """
        if len(self.token_times) < 2:
            return 0.0
        span = self.token_times[-1] - self.token_times[0]
        return span / (len(self.token_times) - 1)

    @property
    def max_gap(self) -> float:
        """Largest single inter-token gap. Used by the interference figure."""
        if len(self.token_times) < 2:
            return 0.0
        return max(
            b - a for a, b in zip(self.token_times[:-1], self.token_times[1:])
        )

    @property
    def transfer_s(self) -> float:
        if self.transfer_start_t <= 0.0 or self.transfer_end_t <= 0.0:
            return 0.0
        return self.transfer_end_t - self.transfer_start_t

    def meets_slo(self, ttft_slo: float, tpot_slo: float) -> bool:
        """A request counts only if it meets BOTH targets.

        This conjunction is the crux of the assignment. A colocated system can
        pass every TTFT and still score badly, because prefill interruptions
        wreck TPOT for requests already in flight.
        """
        return self.ttft <= ttft_slo and self.tpot <= tpot_slo

    def to_json(self) -> Dict[str, Any]:
        d = asdict(self)
        d["ttft"] = self.ttft
        d["tpot"] = self.tpot
        d["max_gap"] = self.max_gap
        d["transfer_s"] = self.transfer_s
        return d


class MetricStore:
    """Accumulates RequestRecords and writes them out as JSONL."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.records: Dict[int, RequestRecord] = {}

    def create(self, rid: int, prompt_len: int, output_len: int, arrival_t: float
               ) -> RequestRecord:
        rec = RequestRecord(
            rid=rid, prompt_len=prompt_len, output_len=output_len,
            arrival_t=arrival_t,
        )
        self.records[rid] = rec
        return rec

    def get(self, rid: int) -> Optional[RequestRecord]:
        return self.records.get(rid)

    def completed(self) -> List[RequestRecord]:
        return [r for r in self.records.values()
                if r.done_t > 0 and len(r.tokens) == r.output_len
                and len(r.token_times) == r.output_len]

    # -- reporting ----------------------------------------------------------

    def attainment(self, ttft_slo: float, tpot_slo: float) -> float:
        """Fraction of dispatched requests meeting both SLOs, in percent.

        The denominator is every request handed to the system (`self.records`),
        not just the ones that finished. A request stuck in queue when the run
        ends never completed and never met its SLO either -- excluding it from
        the denominator would silently forgive the worst failures (stuck
        forever) while still penalizing the merely slow ones. Under any rate
        the system actually keeps up with, nothing is stuck, so this matches
        the completed-only count exactly; it only diverges once requests are
        piling up faster than they drain, which is precisely when it should.
        """
        if not self.records:
            return 0.0
        ok = sum(r.meets_slo(ttft_slo, tpot_slo) for r in self.completed())
        return 100.0 * ok / len(self.records)

    def summary(self, ttft_slo: float, tpot_slo: float) -> Dict[str, Any]:
        done = self.completed()
        if not done:
            return {"n_completed": 0}

        ttfts = sorted(r.ttft for r in done)
        tpots = sorted(r.tpot for r in done)
        total_tokens = sum(len(r.token_times) for r in done)
        span = max(r.done_t for r in done) - min(r.arrival_t for r in done)

        def pct(xs: List[float], p: float) -> float:
            if not xs:
                return 0.0
            idx = min(len(xs) - 1, int(p * len(xs)))
            return xs[idx]

        return {
            "n_completed": len(done),
            "attainment_pct": self.attainment(ttft_slo, tpot_slo),
            "ttft_p50": pct(ttfts, 0.50),
            "ttft_p90": pct(ttfts, 0.90),
            "tpot_p50": pct(tpots, 0.50),
            "tpot_p90": pct(tpots, 0.90),
            "ttft_slo": ttft_slo,
            "tpot_slo": tpot_slo,
            "total_tokens": total_tokens,
            "wall_s": span,
            "throughput_tok_s": total_tokens / span if span > 0 else 0.0,
            "mean_transfer_s": (
                sum(r.transfer_s for r in done) / len(done)
            ),
        }

    def write(self, path: str, ttft_slo: float, tpot_slo: float) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        temporary = path + ".tmp"
        with open(temporary, "w") as fh:
            fh.write(json.dumps({
                "_type": "header",
                "config": self.config,
                "summary": self.summary(ttft_slo, tpot_slo),
            }) + "\n")
            for rec in sorted(self.records.values(), key=lambda r: r.rid):
                fh.write(json.dumps({"_type": "record", **rec.to_json()}) + "\n")
        os.replace(temporary, path)
        return path


def load_run(path: str) -> Dict[str, Any]:
    """Read a JSONL run file back into {config, summary, records}."""
    header: Dict[str, Any] = {}
    records: List[Dict[str, Any]] = []
    with open(path) as fh:
        for line in fh:
            obj = json.loads(line)
            if obj.get("_type") == "header":
                header = obj
            else:
                records.append(obj)
    return {
        "config": header.get("config", {}),
        "summary": header.get("summary", {}),
        "records": records,
    }
