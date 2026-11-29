"""Multi-turn controller: a subclass of system.controller.Controller.

Differences from the base controller (workload-experiments.md, "Experiment 6"):
- a conversation's first turn arrives at t0 + arrival_s; each later turn arrives a think time after the
  previous turn's DONE. One dispatcher thread serves a time-ordered queue of due turns;
- routing: a conversation gets a home P at its first turn (round robin). BF and PK prefill every turn on it;
  R picks P round robin per turn. D is round robin per turn. Colocated conversations stick to one GPU;
- KV_RETURN (BF) is relayed from D to the home P, like HANDOFF, so P can post the receive;
- per-turn records with conversation, turn, prompt length, tokens prefilled, store hit, transfer times and
  the turn's own TTFT SLO (slo.slos at the whole history's length). TPOT is 26 ms, experiment 4's definition;
- scoring counts only conversations whose first turn arrives in [warmup_s, duration_s]. Unscored turns are
  recorded too;
- early stop as experiment 4: once known failures among scored turns exceed fail_frac of the planned scored
  turns, no further turns are dispatched and in-flight turns drain.
"""

from __future__ import annotations

import heapq
import threading
import time
from dataclasses import dataclass
from typing import Optional

from constants import CONTROLLER_HOST
from system.comms import ControlServer
from system.controller import Controller
from system.metrics import MetricStore, RequestRecord
import conversations as cv
import slo


@dataclass
class TurnRecord(RequestRecord):
    conv: int = -1
    turn: int = -1
    scored: bool = False
    ttft_slo_s: float = 0.0
    prefilled: int = 0
    hit: Optional[bool] = None     # None: no lookup (first turn, or R)
    home_rank: int = -1
    ret_start_t: float = 0.0
    ret_end_t: float = 0.0

    @property
    def complete(self):
        return self.done_t > 0 and len(self.token_times) == self.output_len

    @property
    def ok(self):
        return self.complete and self.meets_slo(self.ttft_slo_s, slo.TPOT_SLO)

    def to_json(self):
        d = super().to_json()
        d.update(ok=self.ok, ret_s=self.ret_end_t - self.ret_start_t if self.ret_end_t > 0 else 0.0)
        return d


class TurnStore(MetricStore):
    def create(self, rid, prompt_len, output_len, arrival_t):
        rec = TurnRecord(rid=rid, prompt_len=prompt_len, output_len=output_len, arrival_t=arrival_t)
        self.records[rid] = rec
        return rec


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


class MultiTurnController(Controller):
    def __init__(self, convs, policy, prefill_ranks, decode_ranks, colocated, config, port,
                 warmup_s=30.0, duration_s=240.0, fail_frac=0.1):
        # Controller.__init__ binds constants.CONTROLLER_PORT; here the port is a parameter, so set the
        # fields the base class uses directly.
        self.convs, self.policy, self.colocated = convs, policy, colocated
        self.prefill_ranks, self.decode_ranks = prefill_ranks, decode_ranks
        self.trace = [cv.rid(c["conv"], t) for c in convs for t in range(cv.TURNS)]   # planned turns
        self.server = ControlServer(CONTROLLER_HOST, port, len(set(prefill_ranks) | set(decode_ranks)))
        self.metrics = TurnStore(config)
        self._n_done = self._rr_prefill = self._rr_decode = 0
        self.scored = {c["conv"] for c in convs if warmup_s <= c["arrival_s"] <= duration_s}
        self.n_scored_planned = cv.TURNS * len(self.scored)
        self.fail_limit = None if fail_frac is None else fail_frac * self.n_scored_planned
        self.home, self.failed = {}, set()
        self.due, self.cond = [], threading.Condition()   # heap of (arrival time, rid)
        self.stop = threading.Event()
        self.n_dispatched, self.stop_t, self.timed_out, self.t0 = 0, None, False, None

    # -- dispatch -------------------------------------------------------------

    def _schedule(self, t, rid):
        with self.cond:
            heapq.heappush(self.due, (t, rid))
            self.cond.notify()

    def _dispatch_loop(self):
        while not self.stop.is_set() and self.n_dispatched < len(self.trace):
            with self.cond:
                delay = self.due[0][0] - time.time() if self.due else 0.05
                if not self.due or delay > 0:
                    self.cond.wait(min(delay, 0.05))
                    continue
                t, rid = heapq.heappop(self.due)
            self._dispatch(t, rid)

    def _dispatch(self, arrival_t, rid):
        conv, turn = divmod(rid, cv.TURNS)
        if turn == 0 or (self.policy == "R" and not self.colocated):
            p = self.prefill_ranks[self._rr_prefill % len(self.prefill_ranks)]
            self._rr_prefill += 1
            if turn == 0:
                self.home[conv] = p
        else:
            p = self.home[conv]
        if self.colocated:
            d = p
        else:
            d = self.decode_ranks[self._rr_decode % len(self.decode_ranks)]
            self._rr_decode += 1
        length = cv.prompt_len(turn)
        rec = self.metrics.create(rid, length, cv.OUT, arrival_t)
        rec.conv, rec.turn, rec.scored = conv, turn, conv in self.scored
        rec.ttft_slo_s = slo.slos(length)["ttft_slo_s"]
        rec.dispatch_t, rec.prefill_rank, rec.decode_rank, rec.home_rank = time.time(), p, d, self.home[conv]
        self.n_dispatched += 1
        self.server.send_to(p, {"type": "REQ_META", "rid": rid, "conv": conv, "turn": turn,
                                "last": turn == cv.TURNS - 1, "prompt_len": length, "max_new": cv.OUT,
                                "decode_rank": d, "home": self.home[conv], "arrival_t": arrival_t})

    # -- messages ---------------------------------------------------------------

    def _handle(self, msg):
        kind, rid = msg.get("type"), msg.get("rid")
        rec = self.metrics.get(rid) if rid is not None else None
        if kind == "KV_RETURN":
            rec.ret_start_t = msg["ret_start_t"]
            self.server.send_to(msg["dst_rank"], msg)   # relayed in D's send order, as HANDOFF
            return
        if kind == "RET_DONE":
            rec.ret_end_t = msg["ret_end_t"]
            return
        super()._handle(msg)
        if rec is None:
            return
        if "prefilled" in msg:   # HANDOFF from P, or ADMITTED from a colocated rank
            rec.prefilled, rec.hit = msg["prefilled"], msg["hit"]
            if rec.prefill_end_t - rec.arrival_t > rec.ttft_slo_s:
                self._fail(rec)
        if kind == "DONE":
            if not rec.ok:
                self._fail(rec)
            if rec.turn < cv.TURNS - 1 and not self.stop.is_set():
                self._schedule(rec.done_t + self.convs[rec.conv]["think_s"][rec.turn], rid + 1)

    def _fail(self, rec):
        if not rec.scored or self.fail_limit is None:
            return
        self.failed.add(rec.rid)
        if len(self.failed) > self.fail_limit and not self.stop.is_set():
            self.stop_t = time.time()
            self.stop.set()
            print(f"[controller] early stop: {len(self.failed)} failures, {self.n_dispatched} dispatched",
                  flush=True)

    # -- main loop --------------------------------------------------------------

    def run(self, drain_timeout=180.0, ready_timeout=600.0):
        self.server.wait_ready()
        n_workers, ready, deadline = len(set(self.prefill_ranks) | set(self.decode_ranks)), 0, time.time() + ready_timeout
        while ready < n_workers:
            if time.time() > deadline:
                raise RuntimeError(f"only {ready}/{n_workers} workers READY")
            msg = self.server.poll(timeout=5.0)
            if msg and msg.get("type") == "READY":
                ready += 1
        self.t0 = time.time()
        for c in self.convs:
            self._schedule(self.t0 + c["arrival_s"], cv.rid(c["conv"], 0))
        threading.Thread(target=self._dispatch_loop, daemon=True).start()
        last_progress = time.time()
        while not ((self.stop.is_set() or self.n_dispatched == len(self.trace))
                   and self._n_done >= self.n_dispatched):
            msg = self.server.poll(timeout=0.05)
            if msg is None:
                # A hang detector only: think times and sparse arrivals leave quiet gaps with nothing in flight.
                if self._n_done < self.n_dispatched and time.time() - last_progress > drain_timeout:
                    print(f"[controller] drain timed out at {self._n_done}/{self.n_dispatched}", flush=True)
                    self.timed_out = True
                    break
                continue
            self._handle(msg)
            last_progress = time.time()
        self.stop.set()
        self.server.broadcast({"type": "SHUTDOWN"})
        time.sleep(0.5)
        self.server.close()
        return self.summary()

    def summary(self):
        recs = list(self.metrics.records.values())
        done = [r for r in recs if r.complete]
        scored = [r for r in recs if r.scored]
        ok = {(r.conv, r.turn) for r in scored if r.ok}
        n = self.n_scored_planned
        span = max((r.done_t for r in done), default=self.t0) - self.t0
        looked = [r for r in done if r.hit is not None]
        return dict(
            done=True, n_conv=len(self.convs), n_turns_planned=len(self.trace), n_dispatched=self.n_dispatched,
            n_completed=len(done), n_scored_planned=n, n_ok=len(ok), attainment_pct=100 * len(ok) / n if n else 0.0,
            conv_all_pass_pct=100 * sum(all((c, t) in ok for t in range(cv.TURNS)) for c in self.scored)
            / max(len(self.scored), 1),
            turns_per_s=len(done) / span if span > 0 else 0.0,
            out_tok_per_s=sum(len(r.tokens) for r in done) / span if span > 0 else 0.0,
            hits=sum(bool(r.hit) for r in looked), misses=sum(not r.hit for r in looked),
            prefilled_tokens=sum(r.prefilled for r in done),
            ttft_p50=pct([r.ttft for r in scored if r.complete], 0.5),
            ttft_p90=pct([r.ttft for r in scored if r.complete], 0.9),
            tpot_p90=pct([r.tpot for r in scored if r.complete], 0.9),
            early_stopped=self.stop_t is not None, early_stop_t=self.stop_t, drain_timed_out=self.timed_out,
            t0=self.t0, wall_s=span)
