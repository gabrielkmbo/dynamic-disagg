"""Calculator: merge separately measured prefill and decode into one run.

    python -m sim.calc --trace chat --rate 16 --n-requests 128 --max-slots 16 \
        --prefill a100_prefill.jsonl a100_prefill.jsonl \
        --decode a100_decode.jsonl tpu_decode.jsonl@tpu \
        --intra 674 0.145 --inter 100 0.05

Each worker is a measurement log (sim.measure), optionally `@host`. Nothing
runs on a device here: compute durations are looked up, the KV transfer is
`sim.link`, and the rules that join them are the worker loops' own. Output is
the usual results file. See docs/kv-sim/CALCULATOR.md.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
import statistics
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from constants import MAX_PENDING_SENDS, RESULTS_DIR
from scripts.jan_workload import add_trace_arguments, apply_workload, workload_metadata
from sim.link import Link, SimConfig
from system.controller import arrival_times, recorded_arrivals
from system.metrics import MetricStore, RequestRecord

INF = float("inf")


# -- measurement logs ---------------------------------------------------------

def load_workload(name: str, count: int) -> List[Dict[str, Any]]:
    """The requests the driver would run for this trace and --n-requests."""
    from scripts.run_experiment import load_trace, prepare_trace
    source = load_trace(name)
    # Which requests run does not depend on the rate; prepare_trace only wants one.
    return prepare_trace(source, count, None if recorded_arrivals(source) else [None])[0]


def trace_hash(trace: List[Dict[str, Any]]) -> str:
    """The driver's `trace_sha256`: identifies the workload a log was measured on."""
    return hashlib.sha256(
        json.dumps(trace, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_log(path: str, role: str, workload: str) -> Tuple[Dict[str, Any], Any]:
    """A log's header and its costs: {rid: (prefill_s, pack_s)} for prefill,
    {(kind, b): median seconds} for decode."""
    with open(path) as fh:
        header, *rows = [json.loads(line) for line in fh]
    if header["role"] != role:
        raise ValueError(f"{path}: a {header['role']} log given as a {role} worker")
    if header["trace_sha256"] != workload:
        raise ValueError(f"{path}: measured on a different workload")
    if role == "prefill":
        return header, {r["rid"]: (r["prefill_s"], r["pack_s"]) for r in rows}
    cells = defaultdict(list)
    for r in rows:
        cells[r["kind"], r["b"]].append(r["s"])
    return header, {cell: statistics.median(v) for cell, v in cells.items()}


# -- the merge ------------------------------------------------------------------

class _Prefill:
    """One request at a time, in arrival order; stalls at MAX_PENDING_SENDS."""

    def __init__(self, cost: Dict[int, Tuple[float, float]], cap: int):
        self.cost, self.cap = cost, cap
        self.queue: deque = deque()          # records, in arrival order
        self.free_t = 0.0                    # when the previous send was posted
        self.sent: List[RequestRecord] = []  # sends that may still be pending

    def next_t(self, done: Dict[int, float]) -> float:
        if not self.queue:
            return INF
        t = max(self.queue[0].arrival_t, self.free_t)
        pending = sorted(d for d in (done.get(r.rid, INF) for r in self.sent) if d > t)
        # Room for one more send once all but cap-1 of the pending have completed.
        return t if len(pending) < self.cap else pending[len(pending) - self.cap]

    def act(self, t: float, done: Dict[int, float], decoders: List["_Decode"]) -> None:
        rec = self.queue.popleft()
        self.sent = [r for r in self.sent if done.get(r.rid, INF) > t]
        prefill_s, pack_s = self.cost[rec.rid]
        rec.prefill_start_t = t
        rec.prefill_end_t = self.free_t = t + prefill_s
        rec.token_times, rec.tokens = [rec.prefill_end_t], [0] * rec.output_len
        if rec.output_len == 1:              # finishes on prefill, no handoff
            rec.done_t, rec.decode_rank = rec.prefill_end_t, -1
            return
        rec.transfer_start_t = self.free_t = rec.prefill_end_t + pack_s
        self.sent.append(rec)
        # The decoder reads handoffs in the order they were sent.
        bisect.insort(decoders[rec.decode_rank].inbox, rec,
                      key=lambda r: (r.transfer_start_t, r.rid))


class _Decode:
    """Admit, post receives while slots are free, step: the decode loop."""

    def __init__(self, cost: Dict[Tuple[str, int], float], max_slots: int, name: str):
        self.cost, self.max_slots, self.name = cost, max_slots, name
        self.t = 0.0
        self.inbox: List[RequestRecord] = []      # handed off, receive not posted
        self.receiving: List[RequestRecord] = []
        self.active: List[RequestRecord] = []

    def _cost(self, kind: str, b: int) -> float:
        if (kind, b) not in self.cost:
            raise KeyError(f"{self.name}: no measured {kind} at batch size {b}")
        return self.cost[kind, b]

    def next_t(self, done: Dict[int, float]) -> float:
        if self.active:
            return self.t
        wake = [done[r.rid] for r in self.receiving]
        if self.inbox and len(self.receiving) < self.max_slots:
            wake.append(self.inbox[0].transfer_start_t)
        return max(self.t, min(wake, default=INF))

    def act(self, t: float, done: Dict[int, float],
            transfer_done: Callable[[RequestRecord, float], float]) -> None:
        self.t = t
        for rec in list(self.receiving):
            if done[rec.rid] <= self.t:
                rec.transfer_end_t = self.t          # when the worker sees it
                self.t += self._cost("admit", len(self.active))
                rec.admit_t = self.t
                self.receiving.remove(rec)
                self.active.append(rec)
        # Handoffs are read at the top of the loop, receives posted after admission.
        while (self.inbox and self.inbox[0].transfer_start_t <= t
               and len(self.active) + len(self.receiving) < self.max_slots):
            rec = self.inbox.pop(0)
            done[rec.rid] = transfer_done(rec, self.t)
            self.receiving.append(rec)
        if not self.active:
            return
        self.t += self._cost("step", len(self.active))
        for rec in self.active:
            rec.token_times.append(self.t)
        for rec in [r for r in self.active if len(r.token_times) == r.output_len]:
            self.t += self._cost("evict", len(self.active))
            self.active.remove(rec)
            rec.done_t = self.t


def merge(trace: List[Dict[str, Any]], arrivals: List[float],
          prefill: List[Dict[int, Tuple[float, float]]],
          decode: List[Dict[Tuple[str, int], float]],
          transfer_s: Callable[[int, int, int], float],
          max_slots: int, max_pending: int = MAX_PENDING_SENDS, *,
          transfer_done: Callable[[int, int, int, float], float] | None = None) -> List[RequestRecord]:
    """Every request's timeline, in seconds from the start of the run.

    prefill[i], decode[j]   measured costs of the i-th prefill and j-th decode worker
    transfer_s(i, j, n)     KV transfer time for an n-token prompt between them

    transfer_done(i, j, n, posted_s) optionally schedules a contended transfer and
    returns its absolute completion time. Otherwise transfers proceed independently.

    Workers act in time order. A prefill worker decides when it starts a
    request; a decode worker decides at the top of each loop iteration. Each
    decision needs only what others decided earlier, so one pass is exact.
    """
    if transfer_done is None:
        def transfer_done(p, d, tokens, posted):
            return posted + transfer_s(p, d, tokens)

    prefills = [_Prefill(cost, max_pending) for cost in prefill]
    decoders = [_Decode(cost, max_slots, f"decode worker {j}") for j, cost in enumerate(decode)]
    records = []
    for rid, (req, arrival) in enumerate(zip(trace, arrivals)):
        rec = RequestRecord(rid, req["prompt_len"], req["output_len"],
                            arrival_t=arrival, dispatch_t=arrival,
                            prefill_rank=rid % len(prefills),      # round robin,
                            decode_rank=rid % len(decoders))       # as the controller
        prefills[rec.prefill_rank].queue.append(rec)
        records.append(rec)

    done: Dict[int, float] = {}      # rid -> when its transfer completes, once posted
    workers = prefills + decoders
    while True:
        t, worker = min(((w.next_t(done), i) for i, w in enumerate(workers)))
        if t == INF:
            break
        if worker < len(prefills):
            prefills[worker].act(t, done, decoders)
        else:
            decoders[worker - len(prefills)].act(
                t, done, lambda r, posted: transfer_done(r.prefill_rank, r.decode_rank, r.prompt_len, posted))
    stuck = [r.rid for r in records if not r.done_t]
    if stuck:
        raise RuntimeError(f"requests never finished: {stuck[:8]}")
    return records


# -- command --------------------------------------------------------------------

def main() -> None:
    from scripts.run_experiment import load_max_slots, load_slos

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_trace_arguments(ap)
    ap.add_argument("--rate", type=float, help="Poisson arrivals per second")
    ap.add_argument("--n-requests", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-slots", type=int, default=None)
    ap.add_argument("--ttft-slo", type=float)
    ap.add_argument("--tpot-slo", type=float)
    ap.add_argument("--prefill", nargs="+", required=True, metavar="LOG[@HOST]")
    ap.add_argument("--decode", nargs="+", required=True, metavar="LOG[@HOST]")
    ap.add_argument("--intra", type=float, nargs=2, required=True, metavar=("GBPS", "MS"),
                    help="link between workers on the same host")
    ap.add_argument("--inter", type=float, nargs=2, metavar=("GBPS", "MS"),
                    help="link between workers on different hosts")
    ap.add_argument("--name", help="results/<name>.jsonl")
    args = ap.parse_args()
    apply_workload(args)

    trace = load_workload(args.trace, args.n_requests)
    if (args.rate is None) == (recorded_arrivals(trace) is None):
        ap.error("give --rate for an untimed trace, and only then")
    workload = trace_hash(trace)
    slos = load_slos(args)
    max_slots = load_max_slots(args)

    workers = [(role, *spec.partition("@")[::2])
               for role in ("prefill", "decode") for spec in getattr(args, role)]
    hosts = {rank: host for rank, (_, _, host) in enumerate(workers)}
    if len(set(hosts.values())) > 1 and not args.inter:
        ap.error("workers on different hosts need --inter")
    link = lambda v: Link(v[0], v[1] / 1e3)
    cfg = SimConfig(link(args.intra), link(args.inter or args.intra), hosts=hosts)

    used, costs = [], {"prefill": [], "decode": []}
    for rank, (role, path, host) in enumerate(workers):
        header, cost = load_log(path, role, workload)
        if role == "decode" and header["max_slots"] != max_slots:
            ap.error(f"{path}: measured with {header['max_slots']} slots, run has {max_slots}")
        costs[role].append(cost)
        used.append({"rank": rank, "role": role, "host": host, "log": path,
                     "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                     **{k: header.get(k) for k in ("hardware", "engine", "max_slots")}})
    n_p = len(costs["prefill"])

    records = merge(trace, arrival_times(trace, args.rate, args.seed),
                    costs["prefill"], costs["decode"],
                    lambda p, d, n: cfg.kv_transfer_s(p, n_p + d, n), max_slots)

    tag = args.name or (f"calc_{n_p}p{len(costs['decode'])}d_"
                        f"{os.path.splitext(os.path.basename(args.trace))[0]}"
                        + (f"_r{args.rate:g}" if args.rate else "_recorded"))
    store = MetricStore({
        **workload_metadata(args.workload),
        "tag": tag, "colocated": False,
        "prefill_ranks": list(range(n_p)), "decode_ranks": list(range(n_p, len(workers))),
        "trace": args.trace, "rate": args.rate,
        "arrivals": "poisson" if args.rate else "recorded",
        "trace_sha256": workload, "n_requests": len(trace), "seed": args.seed,
        "max_slots": max_slots, **slos,
        "calc": {"workers": used, "intra": args.intra, "inter": args.inter,
                 "max_pending_sends": MAX_PENDING_SENDS},
    })
    for rec in records:
        if rec.decode_rank >= 0:
            rec.decode_rank += n_p
        store.records[rec.rid] = rec
    path = store.write(os.path.join(RESULTS_DIR, f"{tag}.jsonl"),
                       slos["ttft_slo_s"], slos["tpot_slo_s"])
    summary = store.summary(slos["ttft_slo_s"], slos["tpot_slo_s"])
    print(f"{path}: " + "  ".join(
        f"{k}={summary[k]:.4g}" for k in ("attainment_pct", "ttft_p50", "ttft_p90",
                                          "tpot_p50", "tpot_p90", "throughput_tok_s")))


if __name__ == "__main__":
    main()
