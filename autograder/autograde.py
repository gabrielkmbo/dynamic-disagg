"""
Autograder for transfer.py. Loads no model and runs in seconds.

    torchrun --nproc_per_node=2 -m autograder.autograde

Rank 0 packs and sends KV caches through your code; rank 1 receives and
reassembles them, and checks each against the original: the exact structure
engine.admit() takes, and every key and value bit-for-bit in its own layer.
The caches are random but laid out like a real prefill's (non-contiguous),
at the trace prompt lengths.

Check 1 sends them one at a time. Check 2 posts every send and every receive
before waiting on any of them, which is how system/worker.py drives your code.
"""

from __future__ import annotations

import os
import sys
import time

import torch
import torch.distributed as dist

import transfer
from constants import HEAD_DIM, NUM_KV_HEADS, NUM_LAYERS
from system.engine import synthetic_cache

SEQ_LENS = [128, 722, 1651, 4000]
WAIT_S = 60.0

GREEN, RED, END = "\033[92m", "\033[91m", "\033[0m"


def ok(msg: str) -> None:
    print(f"  {GREEN}PASS{END}  {msg}", flush=True)


def fail(msg: str) -> None:
    print(f"  {RED}FAIL{END}  {msg}", flush=True)
    sys.exit(1)


def as_dynamic(legacy):
    """Wrap (K, V) pairs the way engine.prefill() returns them."""
    from transformers.cache_utils import DynamicCache
    return DynamicCache.from_legacy_cache(legacy)


def wait(handles, what: str) -> None:
    """Poll the handles until they complete, or fail after WAIT_S."""
    deadline = time.time() + WAIT_S
    pending = list(handles)
    while pending:
        pending = [h for h in pending if not h.is_completed()]
        if pending and time.time() > deadline:
            fail(f"{what}: {len(pending)} operation(s) still incomplete after "
                 f"{WAIT_S:.0f} s. This is a hang, not a slow transfer: the "
                 f"two sides posted a different number of operations, or in a "
                 f"different order.")
        time.sleep(0.01)


def where_from(t: torch.Tensor, original) -> str:
    """Name the original tensor that `t` actually is, if any."""
    for layer, pair in enumerate(original):
        for name, o in zip(("key", "value"), pair):
            if torch.equal(t, o):
                return f"it is layer {layer}'s {name}"
    return "it matches no original tensor (an offset or size error?)"


def check(got, original, seq_len: int, label: str) -> None:
    """finish_recv_kv's result must be exactly `original`, in admit()'s format."""
    want = (1, NUM_KV_HEADS, seq_len, HEAD_DIM)
    if not isinstance(got, (tuple, list)) or len(got) != NUM_LAYERS:
        fail(f"{label}: finish_recv_kv must return a tuple of {NUM_LAYERS} "
             f"(key, value) pairs")
    for layer, pair in enumerate(got):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            fail(f"{label}: layer {layer} is not a (key, value) pair")
        for name, t, o in zip(("key", "value"), pair, original[layer]):
            where = f"{label}: layer {layer} {name}"
            if not isinstance(t, torch.Tensor):
                fail(f"{where} is a {type(t).__name__}, not a tensor")
            if tuple(t.shape) != want or t.dtype != torch.bfloat16 \
                    or t.device != o.device:
                fail(f"{where} is {tuple(t.shape)} {t.dtype} on {t.device}; "
                     f"expected {want} torch.bfloat16 on {o.device}")
            if not torch.equal(t, o):
                fail(f"{where} is wrong: {where_from(t, original)}")
    ok(f"{label}: all {2 * NUM_LAYERS} tensors intact, in order, in admit()'s format")


def check_one_at_a_time(rank: int, device: torch.device) -> None:
    if rank == 0:
        print(f"\nCheck 1: one transfer at a time", flush=True)
    for rid, seq_len in enumerate(SEQ_LENS):
        original = synthetic_cache(seq_len, device, seed=seq_len)
        if rank == 0:
            payload = transfer.pack_kv(as_dynamic(original), rid, seq_len)
            wait(transfer.send_kv_async(payload, rid, 1), "send_kv_async")
        else:
            handles, buffer = transfer.recv_kv_async(rid, seq_len, 0, device)
            wait(handles, "recv_kv_async")
            got = transfer.finish_recv_kv(buffer, seq_len)
            check(got, original, seq_len, f"seq_len {seq_len}")
        dist.barrier()


def check_in_flight(rank: int, device: torch.device) -> None:
    if rank == 0:
        print(f"\nCheck 2: {len(SEQ_LENS)} transfers in flight at once", flush=True)
    originals = [synthetic_cache(n, device, seed=n) for n in SEQ_LENS]
    if rank == 0:
        payloads = [transfer.pack_kv(as_dynamic(o), rid, n)
                    for rid, (o, n) in enumerate(zip(originals, SEQ_LENS))]
        handles = [h for rid, p in enumerate(payloads)
                   for h in transfer.send_kv_async(p, rid, 1)]
        wait(handles, "send_kv_async")
    else:
        posted = [transfer.recv_kv_async(rid, n, 0, device)
                  for rid, n in enumerate(SEQ_LENS)]
        wait([h for handles, _ in posted for h in handles], "recv_kv_async")
        for rid, ((_, buffer), o, n) in enumerate(zip(posted, originals, SEQ_LENS)):
            check(transfer.finish_recv_kv(buffer, n), o, n,
                  f"request {rid} (seq_len {n})")
    dist.barrier()


def main() -> None:
    rank = int(os.environ.get("RANK", -1))
    world = int(os.environ.get("WORLD_SIZE", -1))
    if rank < 0 or world != 2:
        sys.exit("Run with two GPUs:\n"
                 "  torchrun --nproc_per_node=2 -m autograder.autograde")

    transfer.init_transfer_group(rank, world)
    if not dist.is_initialized():
        sys.exit("init_transfer_group did not join a process group.")
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', rank))}")

    check_one_at_a_time(rank, device)
    check_in_flight(rank, device)
    if rank == 1:
        print(f"\n{GREEN}All checks passed.{END}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
