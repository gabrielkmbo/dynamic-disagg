"""
Worker loops. One of these runs on every rank.

Three loops:

  run_prefill_worker   PREFILL_ONLY. Prefills, then hands the KV cache off.
  run_decode_worker    DECODE_ONLY. Receives caches, admits them, decodes.
  run_mixed_worker     MIXED. Does both on one GPU. This is the baseline whose
                       interference we are trying to demonstrate.

"""

from __future__ import annotations

import time
import os
from typing import Dict, List

import torch

import transfer
from constants import CONTROLLER_HOST, CONTROLLER_PORT, MAX_PENDING_SENDS
from system.comms import ControlClient
from system.engine import Engine, Mode, make_prompt, synthetic_cache


def _finish_after_prefill(client, rid, first_token, start, end):
    """One-token requests finish on P and never occupy a decode slot."""
    client.send({"type": "DONE", "rid": rid, "decode_rank": -1,
                 "tokens": [first_token], "token_times": [end], "done_t": end,
                 "prefill_start_t": start, "prefill_end_t": end})


# ---------------------------------------------------------------------------
# Prefill-only
# ---------------------------------------------------------------------------

def run_prefill_worker(rank: int, engine: Engine, client: ControlClient,
                       transfer=transfer, clock=time.time) -> None:
    """Pull requests, prefill them, ship the KV cache to a decode rank.

    Note the ordering in the handoff below. HANDOFF goes out over the control
    plane BEFORE send_kv_async is called, because an NCCL send cannot complete
    until a matching recv is posted, and the decode rank cannot post that recv
    until it knows the request exists and how big it is. See
    the handout, Appendix A.2.

    Sends are asynchronous so this GPU can start the next prefill while the
    previous cache is still on the wire. pending_sends keeps each payload
    alive until its handles complete (NCCL reads from that memory for the
    whole operation), and _flush_completed() reports XFER_DONE once they do.

    Back-pressure: a send completes only when its decode rank posts the
    receive, which it does only when it has a free slot. While decode is
    behind, this worker keeps prefilling and holds the packed payloads, up to
    MAX_PENDING_SENDS of them. At the cap it waits BEFORE starting the next
    prefill, so the wait counts toward the TTFT of the request whose first
    token does not exist yet and not toward the ones that already have it.
    """
    pending_sends: List[dict] = []

    def _flush_completed() -> None:
        # Called before every request so completed payloads can be released
        # promptly. Report the original send start here; the decode worker
        # records transfer_end_t when it observes receive completion.
        nonlocal pending_sends
        remaining = []
        for p in pending_sends:
            if all(h.is_completed() for h in p["handles"]):
                client.send({
                    "type": "XFER_DONE",
                    "rid": p["rid"],
                    "transfer_start_t": p["t_xfer_start"],
                })
            else:
                remaining.append(p)
        pending_sends = remaining

    prefill_batch = min(int(os.environ.get('DISAGG_PREFILL_BATCH', '1')), MAX_PENDING_SENDS)
    while True:
        _flush_completed()
        msgs = client.drain()
        if any(msg['type'] == 'SHUTDOWN' for msg in msgs):
            return
        requests = [msg for msg in msgs if msg['type'] == 'REQ_META']
        while requests:
            _flush_completed()
            group = [requests.pop(0)]
            while (requests and len(group) < prefill_batch
                   and requests[0]['prompt_len'] == group[0]['prompt_len']):
                group.append(requests.pop(0))
            transfers_needed = sum(r['max_new'] > 1 for r in group)
            while len(pending_sends) + transfers_needed > MAX_PENDING_SENDS:
                time.sleep(0.001)
                _flush_completed()
            prompts = [make_prompt(r['prompt_len'], r['seed']) for r in group]
            t_start = clock()
            outputs = engine.prefill_batch(prompts)
            # Waiting only for compute preserves overlap with older NCCL sends.
            engine.synchronize()
            t_prefill_end = clock()
            for msg, (first_token, cache) in zip(group, outputs):
                rid, seq_len = msg['rid'], msg['prompt_len']
                if msg['max_new'] == 1:
                    _finish_after_prefill(client, rid, first_token, t_start, t_prefill_end)
                    del cache
                    continue
                payload = transfer.pack_kv(cache, rid, seq_len)
                # Metadata must precede the send so the receiver can post irecv.
                client.send({'type': 'HANDOFF', 'rid': rid, 'seq_len': seq_len,
                             'first_token': first_token, 'src_rank': rank,
                             'max_new': msg['max_new'], 'prefill_start_t': t_start,
                             'prefill_end_t': t_prefill_end})
                t_xfer_start = clock()
                handles = transfer.send_kv_async(payload, rid, msg['decode_rank'])
                pending_sends.append({'rid': rid, 'payload': payload,
                    'handles': handles, 't_xfer_start': t_xfer_start})
                del cache
            del outputs
        if not msgs:
            time.sleep(0.001)


# ---------------------------------------------------------------------------
# Decode-only
# ---------------------------------------------------------------------------

def run_decode_worker(rank: int, engine: Engine, client: ControlClient,
                      transfer=transfer, clock=time.time) -> None:
    """Receive KV caches, admit them into the batch, decode until done.

    Handoffs from a given source rank arrive in the order that rank sent
    them (TCP preserves per-connection order), which is exactly the order
    its NCCL sends were issued -- so processing them in arrival order always
    matches correctly.

    Receives are asynchronous so rows already in the batch keep decoding
    while a new cache lands. A receive is posted only when a slot is free,
    and claims that slot immediately: len(batch) + len(receiving) never
    exceeds max_slots. When the batch is full, HANDOFFs wait in `pending`
    and their prefill ranks' sends stay unmatched until a row finishes; the
    prefill ranks keep working until they hit MAX_PENDING_SENDS (see
    run_prefill_worker).

    token_times[0] is prefill_end_t, since the first token's value is known
    once prefill finishes. So for a request that has been prefilled, the
    wait for a slot, the transfer, and admission all count toward its TPOT.
    """
    device = engine.device
    pending: List[dict] = []
    receiving: List[dict] = []
    token_log: Dict[int, dict] = {}

    def _flush_admissions() -> None:
        nonlocal receiving
        remaining = []
        for r in receiving:
            if all(h.is_completed() for h in r["handles"]):
                # Observed transfer completion, before unpacking/admission.
                # The duration includes waiting for a slot and the delay
                # until this worker polls after its previous decode step.
                transfer_end_t = clock()
                # No synchronize() needed: is_completed() is true only once
                # the receive has finished on the GPU (on NCCL's stream), and
                # the work below is launched after that, so it cannot read
                # the buffer before the data is there.
                legacy = transfer.finish_recv_kv(r["buffers"], r["seq_len"])

                engine.admit(r["rid"], legacy, r["first_token"], r["max_new"])
                # Admission has copied the cache or retained its own views.
                # Release both the payload and its Work handles now: keeping
                # all completed receives until this loop ends can duplicate
                # an entire batch's KV storage during admission.
                del legacy
                del r["buffers"], r["handles"]
                now = clock()
                token_log[r["rid"]] = {
                    "token_times": [r["prefill_end_t"]],
                    "tokens": [r["first_token"]],
                    "max_new": r["max_new"],
                }
                client.send({"type": "ADMITTED", "rid": r["rid"],
                             "admit_t": now, "decode_rank": rank,
                             "transfer_end_t": transfer_end_t})
            else:
                remaining.append(r)
        receiving = remaining

    while True:
        for msg in client.drain():
            if msg["type"] == "SHUTDOWN":
                # Every request is DONE, so nothing is still in flight, unless
                # the run timed out, and then its KV caches are not needed.
                return
            if msg["type"] == "HANDOFF":
                pending.append(msg)

        _flush_admissions()

        # Post receives for whatever there is room for.
        free = engine.batch.max_slots - len(engine.batch) - len(receiving)
        while pending and free > 0:
            h = pending.pop(0)

            handles, buffers = transfer.recv_kv_async(
                h["rid"], h["seq_len"], h["src_rank"], device
            )
            receiving.append({
                "rid": h["rid"], "seq_len": h["seq_len"],
                "first_token": h["first_token"], "max_new": h["max_new"],
                "prefill_end_t": h["prefill_end_t"],
                "handles": handles, "buffers": buffers,
            })
            # The receiving entry owns these until admission; loop locals
            # must not keep the last payload alive after it has been copied.
            del handles, buffers
            free -= 1

        if engine.batch.is_empty:
            time.sleep(0.001)
            continue

        new_tokens = engine.decode_step()
        now = clock()
        for rid, tok in new_tokens.items():
            token_log[rid]["token_times"].append(now)
            token_log[rid]["tokens"].append(tok)

        for rid in engine.batch.finished():
            engine.batch.evict(rid)
            log = token_log.pop(rid)
            client.send({
                "type": "DONE",
                "rid": rid,
                "decode_rank": rank,
                "token_times": log["token_times"],
                "tokens": log["tokens"],
                "done_t": clock(),
            })


# ---------------------------------------------------------------------------
# Mixed (the colocated baseline)
# ---------------------------------------------------------------------------

def run_mixed_worker(rank: int, engine: Engine, client: ControlClient,
                     clock=time.time) -> None:
    """Prefill and decode on the same GPU. No KV ever leaves this process.

    This is the conventional architecture and the baseline you are measuring
    against. transfer.py is never called here.
    """
    device = engine.device
    queue: List[dict] = []
    token_log: Dict[int, dict] = {}
    chunk_size = int(os.environ.get('DISAGG_CHUNK_SIZE', '0'))
    prefill_batch = int(os.environ.get('DISAGG_PREFILL_BATCH', '1'))
    prefilling = None
    cache = None

    while True:
        for msg in client.drain():
            if msg["type"] == "SHUTDOWN":
                return
            if msg["type"] == "REQ_META":
                queue.append(msg)

        if prefilling is None and queue and (engine.batch.has_room or queue[0]['max_new'] == 1):
            # A prefill-only request may run even when all decode slots are busy.
            free = engine.batch.max_slots - len(engine.batch)
            count = min(prefill_batch if not chunk_size else 1, max(1, free))
            prefilling = [queue.pop(0)]
            while queue and len(prefilling) < count and queue[0]['prompt_len'] == prefilling[0]['prompt_len']:
                prefilling.append(queue.pop(0))
            prompts = [make_prompt(r['prompt_len'], r['seed']) for r in prefilling]
            prompt = prompts[0]
            offset = 0
            cache = None
            t_start = clock()

        if prefilling is not None:
            end = min(len(prompt), offset + (chunk_size or len(prompt)))
            final = end == len(prompt)
            if len(prefilling) > 1:
                outputs = engine.prefill_batch(prompts)
            else:
                first_token, cache = engine.prefill(prompt[offset:end], cache=cache, final=final)
                outputs = [(first_token, cache)]
            torch.cuda.synchronize()
            t_end = clock()
            offset = end
            if final:
                for req, (first_token, cache) in zip(prefilling, outputs):
                    rid = req['rid']
                    if req['max_new'] == 1:
                        _finish_after_prefill(client, rid, first_token, t_start, t_end)
                        continue
                    engine.admit(rid, cache.to_legacy_cache(), first_token, req["max_new"])
                    token_log[rid] = {'token_times': [t_end], 'tokens': [first_token]}
                    client.send({'type': 'ADMITTED', 'rid': rid, 'admit_t': t_end,
                                 'decode_rank': rank, 'prefill_start_t': t_start,
                                 'prefill_end_t': t_end})
                del outputs
                cache = None
                prefilling = None
            # The historical HF baseline keeps its prefill-priority policy.
            # Optimized colocated serving advances decode after each prefill chunk.
            if engine.runner is None and not chunk_size:
                continue

        if engine.batch.is_empty:
            time.sleep(0.001)
            continue

        new_tokens = engine.decode_step()
        now = clock()
        for rid, tok in new_tokens.items():
            token_log[rid]["token_times"].append(now)
            token_log[rid]["tokens"].append(tok)

        for rid in engine.batch.finished():
            engine.batch.evict(rid)
            log = token_log.pop(rid)
            client.send({
                "type": "DONE",
                "rid": rid,
                "decode_rank": rank,
                "token_times": log["token_times"],
                "tokens": log["tokens"],
                "done_t": clock(),
            })


# ---------------------------------------------------------------------------
# Warm-up
# ---------------------------------------------------------------------------

def _warmup(engine: Engine, mode: Mode) -> None:
    """Throwaway forward pass(es) before this worker reports READY.

    A process's first prefill and first decode step each pay several hundred
    ms of one-time CUDA setup. The controller does not start the clock until
    every worker is READY, so paying it here keeps it off the first real
    request's latency.
    """
    if engine.batch is not None and hasattr(engine.batch, 'warmup'):
        engine.batch.warmup()
    if mode in (Mode.PREFILL_ONLY, Mode.MIXED):
        engine.prefill(make_prompt(8, seed=0))
        torch.cuda.synchronize()

    if mode in (Mode.DECODE_ONLY, Mode.MIXED):
        # rid=-1 cannot collide with a real request; evicting the only row
        # resets the batch completely.
        engine.batch.admit(-1, synthetic_cache(8, engine.device, seed=0), 0, 2)
        engine.batch.step()
        torch.cuda.synchronize()
        engine.batch.evict(-1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_worker(rank: int, role: str, device: torch.device,
               max_slots: int, engine=None, sim=None) -> None:
    """Construct the engine for this rank's role and enter its loop.

    With `sim` (a sim.link.SimConfig) the worker runs unchanged but is handed
    the simulator's control client, KV transport and clock in place of the
    real ones. See docs/kv-sim/DESIGN.md.
    """
    engine_mode = {
        "prefill": Mode.PREFILL_ONLY,
        "decode": Mode.DECODE_ONLY,
        "mixed": Mode.MIXED,
    }[role]

    if engine is None:
        engine = Engine(engine_mode, device, max_slots=max_slots)
        _warmup(engine, engine_mode)
    client = ControlClient(CONTROLLER_HOST, CONTROLLER_PORT, rank)
    kv, clock = transfer, time.time
    if sim is not None:
        from sim.client import SimClient
        client = kv = SimClient(client, rank, role, sim, getattr(engine, "kv", None))
        clock = client.now
    client.send({"type": "READY", "rank": rank, "role": role})

    try:
        if role == "prefill":
            run_prefill_worker(rank, engine, client, kv, clock)
        elif role == "decode":
            run_decode_worker(rank, engine, client, kv, clock)
        else:
            run_mixed_worker(rank, engine, client, clock)
    finally:
        client.close()
