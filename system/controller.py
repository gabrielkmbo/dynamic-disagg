"""
Controller: request admission, dispatch, handoff relay, and metric collection.

PROVIDED -- do not modify.

Runs on rank 0 in a thread of its own, alongside that rank's worker. It:

  1. replays a trace as a Poisson arrival process at a target rate,
  2. dispatches each arrival to a prefill worker (round robin),
  3. relays HANDOFF messages from prefill workers to the assigned decode
     worker,
  4. collects DONE reports and their per-token timestamps,
  5. shuts everybody down and writes results/<run>.jsonl.

The scheduling policy is plain FCFS with round-robin worker selection.
You do not implement dispatch in this assignment.
"""

from __future__ import annotations

import random
import threading
import time
from typing import Any, Dict, List, Optional

from constants import CONTROLLER_HOST, CONTROLLER_PORT
from system.comms import ControlServer
from system.metrics import MetricStore


class Controller:
    def __init__(
        self,
        trace: List[Dict[str, Any]],
        rate: float,
        prefill_ranks: List[int],
        decode_ranks: List[int],
        colocated: bool,
        config: Dict[str, Any],
        seed: int = 1234,
    ):
        self.trace = trace
        self.rate = rate
        self.prefill_ranks = prefill_ranks
        self.decode_ranks = decode_ranks
        self.colocated = colocated
        self.seed = seed

        n_workers = len(set(prefill_ranks) | set(decode_ranks))
        self.server = ControlServer(CONTROLLER_HOST, CONTROLLER_PORT, n_workers)
        self.metrics = MetricStore(config)

        self._n_done = 0
        self._rr_prefill = 0
        self._rr_decode = 0

    # -- arrival generation -------------------------------------------------

    def _arrival_times(self) -> List[float]:
        """Poisson process at `self.rate`, independent of the trace's own
        timestamps. Fixed seed so that two configurations see the identical
        arrival pattern and the comparison is apples to apples."""
        rng = random.Random(self.seed)
        t = 0.0
        out = []
        for _ in self.trace:
            t += rng.expovariate(self.rate)
            out.append(t)
        return out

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
        t0 = time.time()

        dispatcher = threading.Thread(
            target=self._dispatch_loop, args=(arrivals, t0), daemon=True
        )
        dispatcher.start()

        last_progress = time.time()
        while self._n_done < len(self.trace):
            msg = self.server.poll(timeout=0.05)
            if msg is None:
                if time.time() - last_progress > drain_timeout:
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
            if target > now:
                time.sleep(target - now)

            arrival_t = time.time()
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
            rec.dispatch_t = arrival_t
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
            })

    def _handle(self, msg: Dict[str, Any]) -> None:
        kind = msg.get("type")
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
                rec.token_times = msg.get("token_times", [])
                rec.tokens = msg.get("tokens", [])
                rec.done_t = msg.get("done_t", 0.0)
                rec.decode_rank = msg.get("decode_rank", rec.decode_rank)
            self._n_done += 1
            if self._n_done % 25 == 0:
                print(f"[controller] {self._n_done}/{len(self.trace)} complete")
