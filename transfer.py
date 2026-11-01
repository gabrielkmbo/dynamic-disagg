"""
CS 349E Assignment 2 -- KV cache transfer over NCCL.

THIS IS THE ONLY FILE YOU EDIT.

Replace each NotImplementedError with your implementation and do not change 
the signatures -- system/worker.py and the autograder call these by name.

Every send and receive is NON-BLOCKING: you post the operation, get a handle
back, and the caller waits on it later.

    torchrun --nproc_per_node=2 -m autograder.autograde
"""

import os
from typing import Any, List, Tuple

import torch
import torch.distributed as dist

from constants import HEAD_DIM, NUM_KV_HEADS, NUM_LAYERS

LegacyCache = Tuple[Tuple[torch.Tensor, torch.Tensor], ...]

DTYPE = torch.bfloat16


# =============================================================================
# 1. Setup
# =============================================================================

def init_transfer_group(rank: int, world_size: int) -> None:
    """Bind this process to its GPU and join the NCCL process group.

    Set the CUDA device from LOCAL_RANK *before* initialising NCCL; otherwise
    every rank may bind to device 0.

    Every rank calls this, including colocated ranks that will never transfer
    anything: init_process_group is collective, so one rank skipping it hangs
    all the others.
    """
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    # make processes members of the same comm group
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size,)


# =============================================================================
# 2. Packing
# =============================================================================

def pack_kv(cache: Any, request_id: int, seq_len: int) -> torch.Tensor:
    """Flatten one request's KV cache into a single contiguous 1-D buffer.

    `cache` is the DynamicCache returned by engine.prefill();
    `cache.to_legacy_cache()` gives the tuple of NUM_LAYERS (key, value) pairs
    described in the handout, Appendix A.3. Return one flat bfloat16 tensor holding
    all 72 tensors in a layout finish_recv_kv can undo from seq_len alone.

    Validate before packing: a wrong layer count, or a tensor whose shape is
    not (1, NUM_KV_HEADS, seq_len, HEAD_DIM), should raise here naming the
    request id, rather than fail deep inside NCCL. Do not assume the cache
    tensors are contiguous.
    """
    # gives a tuple w/ 36 entries -> (key, value)
    # returns (key 0, val 0, key 1, val 1, ....)
    legacy = cache.to_legacy_cache()

    # check input before sending anything
    if len(legacy) != NUM_LAYERS:
        raise ValueError(f"request {request_id}: expected {NUM_LAYERS} layers, "
        f"got {len(legacy)}")

    shape = (1, NUM_KV_HEADS, seq_len, HEAD_DIM)

    for layer_id, pair in enumerate(legacy):
        if len(pair) != 2:
            raise ValueError(f"request {request_id}: layer {layer_id} "
            "is not a key/value pair")

        for name, tensor in zip(("key", "value"), pair):
            if tuple(tensor.shape) != shape:
                raise ValueError(
                    f"request {request_id}: layer {layer_id} {name} "
                    f"shape {tuple(tensor.shape)}, expected {shape}"
                )
            if tensor.dtype != DTYPE:
                raise ValueError(
                    f"request {request_id}: layer {layer_id} {name} "
                    f"dtype {tensor.dtype}, expected {DTYPE}"
                )

    chunk = NUM_KV_HEADS * seq_len * HEAD_DIM   # num of elems in one key or value tensor
    payload = torch.empty(NUM_LAYERS * 2 * chunk, dtype=DTYPE, device=legacy[0][0].device)   # allocs room for all 36 x 2

    i = 0
    for key, value in legacy:
        for tensor in (key, value):
            payload[i:i + chunk].copy_(tensor.reshape(-1))
            i += chunk

    return payload


# =============================================================================
# 3. Send
# =============================================================================

def send_kv_async(payload: torch.Tensor, request_id: int,
                  dst_rank: int) -> List[Any]:
    """Post pack_kv's payload to `dst_rank` and return WITHOUT waiting.

    HANDOFF has already gone out on the control plane when this is called;
    see the handout, Appendix A.2, for why that order is not optional.

    Returns a list of Work handles. NCCL ignores tags and matches operations
    by order within a (src, dst) pair, so recv_kv_async must post its
    receives in exactly the order these were sent.

    The caller keeps `payload` alive until every handle reports done:
    NCCL reads from that memory for the whole operation, and Python cannot
    tell that from the handle.
    """
    handle = dist.isend(tensor=payload, dst=dst_rank)
    return [handle]


# =============================================================================
# 4. Receive
# =============================================================================

def recv_kv_async(
    request_id: int,
    seq_len: int,
    src_rank: int,
    device: torch.device,
) -> Tuple[List[Any], torch.Tensor]:
    """Post the receive for one request and return WITHOUT waiting.

    dist.irecv needs a destination buffer of the right size up front, which
    is why seq_len travels in HANDOFF. Allocate it HERE, on every call:
    several receives are in flight at once, and a buffer shared across calls
    means a later receive silently overwrites an earlier one.

    Returns (handles, buffer). Once every handle has completed, the caller
    passes `buffer` to finish_recv_kv(), and keeps it alive until then.
    """
    chunk = NUM_KV_HEADS * seq_len * HEAD_DIM
    buffer = torch.empty(NUM_LAYERS * 2 * chunk, dtype=DTYPE, device=device)

    handle = dist.irecv(tensor=buffer, src=src_rank)
    return [handle], buffer


def finish_recv_kv(buffer: torch.Tensor, seq_len: int) -> LegacyCache:
    """Reassemble a completed receive into the cache engine.admit() wants.

    Call only after every handle from recv_kv_async has completed.

    Returns NUM_LAYERS (key, value) pairs in layer order, each of shape
    (1, NUM_KV_HEADS, seq_len, HEAD_DIM), bfloat16, on the receiving GPU --
    exactly the handout, Appendix A.3. The returned tensors may be views into
    `buffer` rather than copies.
    """
    chunk = NUM_KV_HEADS * seq_len * HEAD_DIM
    expected = NUM_LAYERS * 2 * chunk

    if buffer.numel() != expected:
        raise ValueError(f"received {buffer.numel()} elements, but expected {expected}")

    shape = (1, NUM_KV_HEADS, seq_len, HEAD_DIM)
    pairs = []

    for layer_id in range(NUM_LAYERS):
        key_start = 2 * layer_id * chunk
        value_start = key_start + chunk

        key = buffer[key_start:value_start].view(shape)
        value = buffer[value_start:value_start + chunk].view(shape)

        pairs.append((key, value))

    return tuple(pairs)
