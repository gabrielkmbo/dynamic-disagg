"""
Controller: request admission, dispatch, handoff relay, and metric collection.

Runs on rank 0 in a thread of its own, alongside that rank's worker. It:

  1. replays recorded arrival offsets or samples seeded Poisson arrivals,
  2. dispatches each arrival to a prefill worker (round robin),
  3. relays HANDOFF messages from prefill workers to the assigned decode
     worker,
  4. collects DONE reports and their per-token timestamps,
  5. shuts everybody down and writes results/<run>.jsonl.

The scheduling policy is plain FCFS with round-robin worker selection.
You do not implement dispatch in this assignment.
"""

from __future__ import annotations

import math
import random
import threading
import time
from typing import Any, Dict, List, Optional

from constants import CONTROLLER_HOST, CONTROLLER_PORT
from system.comms import ControlServer
from system.metrics import MetricStore


def recorded_arrivals(trace: List[Dict[str, Any]]) -> Optional[List[float]]:
    """Read per-request seconds from replay start, preserving simultaneous arrivals."""
    if not any("arrival_s" in row for row in trace):
        return None
    offsets = []
    for row in trace:
        t = row.get("arrival_s")
        if type(t) not in (float, int) or not math.isfinite(t) or t < 0:
            raise ValueError("every timed trace row needs a finite nonnegative arrival_s")
        if offsets and t < offsets[-1]:
            raise ValueError("arrival_s must be nondecreasing in file order")
        offsets.append(t)
    return offsets


def arrival_times(trace: List[Dict[str, Any]], rate: Optional[float], seed: int
                  ) -> List[float]:
    """Replay the supplied schedule or use the assignment's seeded Poisson process."""
    offsets = recorded_arrivals(trace)
    if offsets is not None:
        return offsets
    rng = random.Random(seed)
    t = 0.0
    out = []
    for _ in trace:
        t += rng.expovariate(rate)
        out.append(t)
    return out


class Controller:
    def __init__(
        self,
        trace: List[Dict[str, Any]],
        rate: Optional[float],
        prefill_ranks: List[int],
        decode_ranks: List[int],
        colocated: bool,
        config: Dict[str, Any],
        seed: int = 1234,
        dispatch_lead_s: float = 0.0,
    ):
        self.trace = trace
        self.rate = rate
        self.prefill_ranks = prefill_ranks
        self.decode_ranks = decode_ranks
        self.colocated = colocated
        self.seed = seed
        # Simulation only (docs/kv-sim/DESIGN.md, D7): send each request this
        # long before its arrival; the worker releases it at `deliver_t`.
        self.lead = dispatch_lead_s

        n_workers = len(set(prefill_ranks) | set(decode_ranks))
        self.server = ControlServer(CONTROLLER_HOST, CONTROLLER_PORT, n_workers)
        self.metrics = MetricStore(config)

        self._n_done = 0
        self._rr_prefill = 0
        self._rr_decode = 0

    # -- arrival generation -------------------------------------------------

    def _arrival_times(self) -> List[float]:
        return arrival_times(self.trace, self.rate, self.seed)

    # -- main loop ----------------------------------------------------------

    def run(self, out_path: str, ttft_slo: float, tpot_slo: float,
            drain_timeout: float = 180.0,
            ready_timeout: float = 600.0) -> Dict[str, Any]:
        self.server.wait_ready()

        # Wait for every worker to finish loading its model before starting the
        # clock -- otherwise the first requests see a cold system.
        n_workers = len(set(self.prefill_ranks) | set(self.decode_ranks))
        ready = 0
        deadline = time.time() + ready_timeout
        while ready < n_workers:
            if time.time() > deadline:
                raise RuntimeError(
                    f"only {ready}/{n_workers} workers reported READY within "
                    f"{ready_timeout:.0f}s -- check the other ranks' output "
                    f"for a traceback")
            msg = self.server.poll(timeout=5.0)
            if msg and msg.get("type") == "READY":
                ready += 1

        arrivals = self._arrival_times()
        t0 = time.time() + self.lead
        # An intentionally quiet interval on a recorded trace is not a hung worker.
        drain_after = t0 + arrivals[-1] if self.trace and "arrival_s" in self.trace[0] else t0

        dispatcher = threading.Thread(
            target=self._dispatch_loop, args=(arrivals, t0), daemon=True
        )
        dispatcher.start()

        last_progress = time.time()
        while self._n_done < len(self.trace):
            msg = self.server.poll(timeout=0.05)
            if msg is None:
                if time.time() - max(last_progress, drain_after) > drain_timeout:
                    print(f"[controller] draining timed out with "
                          f"{self._n_done}/{len(self.trace)} complete")
                    break
                continue
            self._handle(msg)
            last_progress = time.time()

        self.server.broadcast({"type": "SHUTDOWN"})
        time.sleep(0.5)
        self.server.close()

        self.metrics.write(out_path, ttft_slo, tpot_slo)
        return self.metrics.summary(ttft_slo, tpot_slo)

    def _dispatch_loop(self, arrivals: List[float], t0: float) -> None:
        for rid, (req, offset) in enumerate(zip(self.trace, arrivals)):
            target = t0 + offset
            now = time.time()
            if target - self.lead > now:
                time.sleep(target - self.lead - now)

            dispatch_t = time.time()
            # Recorded arrivals are offered even if a burst delays this dispatcher.
            arrival_t = target if "arrival_s" in req or self.lead else dispatch_t
            self.metrics.create(
                rid, req["prompt_len"], req["output_len"], arrival_t
            )

            if self.colocated:
                worker = self.prefill_ranks[
                    self._rr_prefill % len(self.prefill_ranks)
                ]
                self._rr_prefill += 1
                decode_rank = worker
            else:
                worker = self.prefill_ranks[
                    self._rr_prefill % len(self.prefill_ranks)
                ]
                self._rr_prefill += 1
                decode_rank = self.decode_ranks[
                    self._rr_decode % len(self.decode_ranks)
                ]
                self._rr_decode += 1

            rec = self.metrics.get(rid)
            rec.dispatch_t = dispatch_t
            rec.prefill_rank = worker
            rec.decode_rank = decode_rank

            self.server.send_to(worker, {
                "type": "REQ_META",
                "rid": rid,
                "prompt_len": req["prompt_len"],
                "max_new": req["output_len"],
                "seed": self.seed + rid,
                "decode_rank": decode_rank,
                "arrival_t": arrival_t,
                "deliver_t": arrival_t,
            })

    def _handle(self, msg: Dict[str, Any]) -> None:
        kind = msg.get("type")
        if "to" in msg:
            # Worker-to-worker message; the star topology routes it through here.
            self.server.send_to(msg["to"], msg)
            return
        if kind == "SIM_LATE":
            # A message reached a simulated worker after it was due.
            late = self.metrics.config["sim"]["late"].setdefault(
                msg["of"], {"count": 0, "max_s": 0.0})
            late["count"] += 1
            late["max_s"] = max(late["max_s"], msg["late_s"])
            return
        rid = msg.get("rid")
        rec = self.metrics.get(rid) if rid is not None else None

        if kind == "HANDOFF":
            if rec is None:
                raise RuntimeError(f"HANDOFF for unknown rid {rid}")
            rec.prefill_start_t = msg.get("prefill_start_t", 0.0)
            rec.prefill_end_t = msg.get("prefill_end_t", 0.0)
            # Relay verbatim to the decode worker chosen at dispatch time.
            self.server.send_to(rec.decode_rank, msg)

        elif kind == "XFER_DONE":
            if rec is not None:
                rec.transfer_start_t = msg.get("transfer_start_t", 0.0)

        elif kind == "ADMITTED":
            if rec is not None:
                rec.admit_t = msg.get("admit_t", 0.0)
                # The receiver owns this timestamp; a late sender report
                # must not replace it. Colocated admissions have no transfer.
                if "transfer_end_t" in msg:
                    rec.transfer_end_t = msg["transfer_end_t"]
                if msg.get("prefill_end_t"):        # colocated path
                    rec.prefill_start_t = msg.get("prefill_start_t", 0.0)
                    rec.prefill_end_t = msg.get("prefill_end_t", 0.0)

        elif kind == "DONE":
            if rec is not None:
                if "prefill_end_t" in msg:
                    rec.prefill_start_t = msg["prefill_start_t"]
                    rec.prefill_end_t = msg["prefill_end_t"]
                rec.token_times = msg.get("token_times", [])
                rec.tokens = msg.get("tokens", [])
                rec.done_t = msg.get("done_t", 0.0)
                rec.decode_rank = msg.get("decode_rank", rec.decode_rank)
            self._n_done += 1
            if self._n_done % 25 == 0:
                print(f"[controller] {self._n_done}/{len(self.trace)} complete")
