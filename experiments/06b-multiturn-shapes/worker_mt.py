"""Multi-turn worker loops, copied from system/worker.py and trimmed: prefill batch 1, no chunking, no
one-token requests. Policy steps added (workload-experiments.md, "Experiment 6"):

  R   no KV is kept; every turn prefills the whole history.
  BF  when a turn ends, D extracts the KV from its decode batch and sends it back to the conversation's home
      P, which stores it; the next turn prefills only the last output token plus the new message on top of it.
  PK  the home P keeps its own copy after sending; the next turn prefills the previous turn's outputs plus the
      new message on top of it.

Lengths come from conversations.py for the plan's shape (experiment 6b).

Colocated runs R or local cache (BF and PK both mean it): the extracted KV stays in this GPU's store.

Request ids are conversations.rid(conv, turn). A store lookup that finds nothing is a miss and falls back to
a full prefill; a turn never waits for a return transfer.
"""

from __future__ import annotations

import time

import torch
import torch.distributed as dist
from transformers.cache_utils import DynamicCache

from constants import CONTROLLER_HOST, MAX_PENDING_SENDS
from system.comms import ControlClient
import conversations as cv
from kvstore import KVStore, Sampler


class Link:
    """KV transport, passed into the loops so the CPU tests can run them over gloo with CPU tensors.

    Payload layout is transfer.pack_kv's: per layer, key then value, each (heads, length, dim) contiguous.
    The shapes come from the engine rather than constants.py, so a test engine can use small KV.

    Forward sends (P->D) use the default group. Returns (D->P) use `ret`, a second process group created on
    every rank right after the first. All P->D sends share one NCCL communicator, which runs its operations
    in order on one stream per GPU; with returns on it too, D's "send X back" and P's "send Y" can each wait
    on the other's second-queued operation, a deadlock. Prefill sends also routinely sit unmatched while D
    has no free slot. A separate group has its own communicator and stream.
    """

    def __init__(self, ret, layers, heads, dim, dtype, device):
        self.ret, self.shape, self.dtype, self.device = ret, (layers, 2, heads, dim), dtype, device
        self.token_elems = layers * 2 * heads * dim

    def nbytes(self, length):
        return length * self.token_elems * torch.finfo(self.dtype).bits // 8

    def _empty(self, length):
        return torch.empty(length * self.token_elems, dtype=self.dtype, device=self.device)

    def _view(self, buf, length):
        layers, two, heads, dim = self.shape
        return buf.view(layers, two, heads, length, dim)

    def pack(self, legacy, length):
        buf = self._empty(length)
        view = self._view(buf, length)
        for layer, (k, v) in enumerate(legacy):
            view[layer, 0].copy_(k[0])
            view[layer, 1].copy_(v[0])
        return buf

    def unpack(self, buf, length):
        view = self._view(buf, length)
        return tuple((view[i, 0][None], view[i, 1][None]) for i in range(view.shape[0]))

    def extract(self, batch, rid):
        """Copy one row's KV out of the decode storage before its slot is freed: the reverse of
        DecodeBatch.admit in system/fast.py (kv[layer, :, slot, :, :length])."""
        slot, length = batch.requests[rid][:2]
        buf = self._empty(length)
        self._view(buf, length).copy_(batch.kv[:, :, slot, :, :length])
        return buf, length

    def send(self, buf, dst, back=False):
        return [dist.isend(buf, dst, group=self.ret if back else None)]

    def recv(self, length, src, back=False):
        buf = self._empty(length)
        return [dist.irecv(buf, src, group=self.ret if back else None)], buf

    @staticmethod
    def done(handles):
        return all(h.is_completed() for h in handles)


def _sync(engine):
    """Wait for compute only, which keeps the overlap with in-flight NCCL sends (as system/worker.py)."""
    if engine.device.type == "cuda":
        torch.cuda.current_stream(engine.device).synchronize()


def _lookup(store, policy, req):
    """(stored KV or None, hit). BF takes the KV out of the store; PK leaves its copy in."""
    if policy == "R" or req["turn"] == 0:
        return None, None
    cache = store.take(req["conv"]) if policy == "BF" else store.get(req["conv"])
    if cache is not None:
        assert cache.get_seq_length() == cv.cached_len(policy, req["turn"]), (req, cache.get_seq_length())
    return cache, cache is not None


def _prefill(engine, req, cache, stats):
    """Delta prefill on top of the stored cache (in place), or a full prefill when there is none."""
    start = 0 if cache is None else cache.get_seq_length()
    t0 = time.time()
    first, cache = engine.prefill(cv.tokens(req["conv"], start, req["prompt_len"]), cache=cache)
    _sync(engine)
    t1 = time.time()
    stats["prefill_busy_s"] += t1 - t0
    stats["prefills"] += 1
    return first, cache, dict(prefill_start_t=t0, prefill_end_t=t1, prefilled=req["prompt_len"] - start)


def _active_bytes(engine, link):
    return link.nbytes(sum(r[1] for r in engine.batch.requests.values())) if engine.batch is not None else 0


def _decode(engine, log, stats):
    t0 = time.time()
    new = engine.decode_step()
    now = time.time()
    stats["decode_busy_s"] += now - t0
    for rid, tok in new.items():
        log[rid]["token_times"].append(now)
        log[rid]["tokens"].append(tok)


def _done(client, rank, rid, log):
    client.send({"type": "DONE", "rid": rid, "decode_rank": rank, "token_times": log["token_times"],
                 "tokens": log["tokens"], "done_t": time.time()})


def _finish(link, items, timeout=30.0):
    """At SHUTDOWN, let return transfers still on the wire complete before the process group is torn down."""
    deadline = time.time() + timeout
    while any(not link.done(i["handles"]) for i in items) and time.time() < deadline:
        time.sleep(0.001)


def _bytes(bufs):
    return sum(b.numel() * b.element_size() for b in bufs)


# ---------------------------------------------------------------------------
# Prefill-only
# ---------------------------------------------------------------------------

def run_prefill_worker(rank, engine, client, link, policy, store, sampler, stats):
    """Prefill turns (delta on a hit) and hand the KV off to D, as system/worker.py; also receive BF returns.

    A return is announced by KV_RETURN on the control plane before D posts its send, as with HANDOFF. The
    receive is posted between prefills, and the KV enters the store when it completes. If the next turn was
    already prefilled (a miss, because the KV was not back yet), the late KV is dropped.

    Memory: every buffer is reserved against the store budget first (see kvstore.py). A prefill reserves twice
    the history (the grown cache, then the send payload; a delta prefill's old cache is freed before the
    payload exists). A prefill or a return receive that does not fit waits, in order, until sends complete.
    D never waits on P's receives, so this cannot deadlock.
    """
    sends, returns, ret_wait, queue = [], [], [], []
    served = {}   # conv -> turn last prefilled here
    while True:
        for p in [p for p in sends if link.done(p["handles"])]:
            client.send({"type": "XFER_DONE", "rid": p["rid"], "transfer_start_t": p["t"]})
            sends[:] = [x for x in sends if x is not p]  # by identity: == on dicts compares tensors
            store.release(p["nbytes"])
        for r in [r for r in returns if link.done(r["handles"])]:
            returns[:] = [x for x in returns if x is not r]  # by identity: == on dicts compares tensors
            store.release(link.nbytes(r["seq_len"]))
            if served.get(r["conv"]) == r["turn"]:
                kv = DynamicCache.from_legacy_cache(link.unpack(r["buf"], r["seq_len"]))
                store.put(r["conv"], kv, link.nbytes(r["seq_len"]))
            else:
                stats["late_returns"] += 1
            client.send({"type": "RET_DONE", "rid": r["rid"], "ret_end_t": time.time()})
        for msg in client.drain():
            if msg["type"] == "SHUTDOWN":
                return _finish(link, returns)
            if msg["type"] == "REQ_META":
                queue.append(msg)
            elif msg["type"] == "KV_RETURN":
                ret_wait.append(msg)
        # Receives are posted in announcement order (NCCL matches a pair's operations in order).
        while ret_wait and store.reserve(link.nbytes(ret_wait[0]["seq_len"])):
            msg = ret_wait.pop(0)
            handles, buf = link.recv(msg["seq_len"], msg["src_rank"], back=True)
            returns.append(dict(msg, handles=handles, buf=buf))
        now = time.time()
        if sampler.due(now):
            sampler.add(now, 0, store.used, _bytes([p["buf"] for p in sends + returns]))
        # Back-pressure as system/worker.py: at the cap, wait before the next prefill.
        if (not queue or len(sends) >= MAX_PENDING_SENDS
                or not store.reserve(2 * link.nbytes(queue[0]["prompt_len"]))):
            time.sleep(0.001)
            continue

        req = queue.pop(0)
        conv, length = req["conv"], req["prompt_len"]
        nbytes = link.nbytes(length)
        cache, hit = _lookup(store, policy, req)
        first, cache, times = _prefill(engine, req, cache, stats)
        served[conv] = req["turn"]
        payload = link.pack(cache.to_legacy_cache(), length)
        store.release(nbytes)   # the cache's share; the payload's stays reserved until its send completes
        if req["last"]:
            store.drop(conv)
            served.pop(conv)
        elif policy == "PK":
            store.put(conv, cache, link.nbytes(length))
        del cache
        # Metadata must precede the send so the receiver can post irecv.
        client.send({"type": "HANDOFF", "rid": req["rid"], "conv": conv, "turn": req["turn"],
                     "last": req["last"], "home": req["home"], "seq_len": length, "first_token": first,
                     "src_rank": rank, "max_new": req["max_new"], "hit": hit, **times})
        t = time.time()
        sends.append(dict(rid=req["rid"], buf=payload, t=t, nbytes=nbytes,
                          handles=link.send(payload, req["decode_rank"])))
        stats["bytes_fwd"] += _bytes([payload])


# ---------------------------------------------------------------------------
# Decode-only
# ---------------------------------------------------------------------------

def run_decode_worker(rank, engine, client, link, policy, store, sampler, stats):
    """Receive caches, admit them, decode until done, as system/worker.py. Under BF, a finished turn that is
    not the conversation's last is extracted from the batch and sent back to its home P before eviction.

    Memory: `store` holds nothing here; its budget (this rank's free memory after warmup minus 2 GiB) bounds
    receive buffers plus outstanding returns. Receives are posted as before (one per free slot) and always
    reserved. A return that does not fit is skipped rather than waited for: the slot is freed without
    extracting and the conversation's next turn misses (counted as returns_skipped). D never waits on P,
    so holding slots can't block P's sends."""
    pending, receiving, returning, log = [], [], [], {}
    while True:
        for msg in client.drain():
            if msg["type"] == "SHUTDOWN":
                return _finish(link, returning)
            if msg["type"] == "HANDOFF":
                pending.append(msg)

        for r in [r for r in receiving if link.done(r["handles"])]:
            receiving[:] = [x for x in receiving if x is not r]  # by identity: == on dicts compares tensors
            transfer_end_t = time.time()
            engine.admit(r["rid"], link.unpack(r["buf"], r["seq_len"]), r["first_token"], r["max_new"])
            del r["buf"], r["handles"]
            store.release(link.nbytes(r["seq_len"]))
            log[r["rid"]] = dict(r, token_times=[r["prefill_end_t"]], tokens=[r["first_token"]])
            client.send({"type": "ADMITTED", "rid": r["rid"], "admit_t": time.time(), "decode_rank": rank,
                         "transfer_end_t": transfer_end_t})
        for r in [r for r in returning if link.done(r["handles"])]:
            returning[:] = [x for x in returning if x is not r]  # by identity: == on dicts compares tensors
            store.release(r["nbytes"])

        # A receive is posted only when a slot is free, and claims it.
        free = engine.batch.max_slots - len(engine.batch) - len(receiving)
        while pending and free > 0:
            h = pending.pop(0)
            store.reserve(link.nbytes(h["seq_len"]), force=True)
            handles, buf = link.recv(h["seq_len"], h["src_rank"])
            receiving.append(dict(h, handles=handles, buf=buf))
            free -= 1

        now = time.time()
        if sampler.due(now):
            sampler.add(now, _active_bytes(engine, link), 0,
                        _bytes([r["buf"] for r in receiving + returning]))
        if engine.batch.is_empty:
            time.sleep(0.001)
            continue
        _decode(engine, log, stats)

        for rid in engine.batch.finished():
            h = log.pop(rid)
            if policy == "BF" and not h["last"] and not store.reserve(link.nbytes(engine.batch.requests[rid][1])):
                stats["returns_skipped"] += 1
            elif policy == "BF" and not h["last"]:
                buf, length = link.extract(engine.batch, rid)
                client.send({"type": "KV_RETURN", "rid": rid, "conv": h["conv"], "turn": h["turn"],
                             "seq_len": length, "src_rank": rank, "dst_rank": h["home"],
                             "ret_start_t": time.time()})
                returning.append(dict(buf=buf, nbytes=link.nbytes(length),
                                      handles=link.send(buf, h["home"], back=True)))
                stats["bytes_ret"] += _bytes([buf])
            engine.batch.evict(rid)
            _done(client, rank, rid, h)


# ---------------------------------------------------------------------------
# Mixed (colocated)
# ---------------------------------------------------------------------------

def run_mixed_worker(rank, engine, client, link, policy, store, sampler, stats):
    """Prefill and decode on one GPU, alternating one prefill with one decode step (flash2, no chunking).
    Local cache (BF) extracts a finished turn's KV into this GPU's store; nothing leaves the process."""
    policy = "R" if policy == "R" else "BF"   # PK has no remote side either: both mean "keep it local"
    queue, log = [], {}
    while True:
        for msg in client.drain():
            if msg["type"] == "SHUTDOWN":
                return
            if msg["type"] == "REQ_META":
                queue.append(msg)
        now = time.time()
        if sampler.due(now):
            sampler.add(now, _active_bytes(engine, link), store.used, 0)

        if queue and engine.batch.has_room:
            # The prefill transient (old and grown cache) is reserved against the budget: evicts LRU first.
            req = queue.pop(0)
            store.reserve(2 * link.nbytes(req["prompt_len"]), force=True)
            cache, hit = _lookup(store, policy, req)
            first, cache, times = _prefill(engine, req, cache, stats)
            engine.admit(req["rid"], cache.to_legacy_cache(), first, req["max_new"])
            del cache
            store.release(2 * link.nbytes(req["prompt_len"]))
            log[req["rid"]] = dict(req, token_times=[times["prefill_end_t"]], tokens=[first])
            client.send({"type": "ADMITTED", "rid": req["rid"], "admit_t": times["prefill_end_t"],
                         "decode_rank": rank, "hit": hit, **times})

        if engine.batch.is_empty:
            time.sleep(0.001)
            continue
        _decode(engine, log, stats)

        for rid in engine.batch.finished():
            h = log.pop(rid)
            if policy == "BF" and not h["last"]:
                nbytes = link.nbytes(engine.batch.requests[rid][1])
                store.reserve(nbytes, force=True)   # evict LRU before the copy exists
                buf, length = link.extract(engine.batch, rid)
                store.release(nbytes)
                store.put(h["conv"], DynamicCache.from_legacy_cache(link.unpack(buf, length)), nbytes)
            engine.batch.evict(rid)
            _done(client, rank, rid, h)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_worker(rank, role, engine, link, policy, budget, port):
    """Run this rank's loop for one run; returns its stats (store counters, memory samples, bytes moved).
    The store and sampler are fresh per run."""
    client = ControlClient(CONTROLLER_HOST, port, rank)
    store, sampler = KVStore(budget), Sampler()
    stats = dict(prefill_busy_s=0.0, decode_busy_s=0.0, prefills=0, bytes_fwd=0, bytes_ret=0, late_returns=0,
                 returns_skipped=0)
    client.send({"type": "READY", "rank": rank, "role": role})
    try:
        if role == "prefill":
            run_prefill_worker(rank, engine, client, link, policy, store, sampler, stats)
        elif role == "decode":
            run_decode_worker(rank, engine, client, link, policy, store, sampler, stats)
        else:
            run_mixed_worker(rank, engine, client, link, policy, store, sampler, stats)
    finally:
        client.close()
    return dict(rank=rank, role=role, policy=policy, store=store.stats(), memory=sampler.summary(), **stats)
