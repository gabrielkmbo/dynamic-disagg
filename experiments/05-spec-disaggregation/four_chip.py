"""Exercise Gimlet's two role placements on four physical A100s or v6e chips, batch one."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import perf_counter

from native_cross import timed
from native_sd import shapes
from system.engine import make_prompt


def tpu_handoff(source, dest, seq, capacity):
    import jax
    from native_tpu import fit_cache, frozen

    # Move valid BF16 KV only. Rebuild the receiver's cache before its first step.
    wire = frozen.pack(source.cache, 0, seq)
    received = jax.device_put(wire, dest.chip)
    dest.cache = jax.block_until_ready(
        fit_cache((received[:, 0, None], received[:, 1, None]), capacity)
    )
    return wire.size * wire.dtype.itemsize


def gpu_pack(source, seq):
    import torch

    if not 0 < seq == source.pos <= source.capacity:
        raise ValueError("prefill KV extent differs from its cursor")
    with torch.inference_mode(), torch.cuda.device(source.device):
        # Flash2 stores [layer, 2, slot, kv_head, capacity, head_dim].
        wire = source.engine.batch.kv[:, :, 0, :, :seq].contiguous()
        source.engine.synchronize()
    return wire


def validate_gpu_wire(dest, shape, capacity):
    layers, pair, _, heads, maximum, dim = dest.engine.batch.kv.shape
    if len(shape) != 5 or any(type(x) is not int or x <= 0 for x in shape):
        raise ValueError("invalid GPU KV shape")
    seq = shape[-2]
    if (
        tuple(shape) != (layers, pair, heads, seq, dim)
        or not seq + 2 <= capacity <= maximum
    ):
        raise ValueError("KV dimensions or capacity differ from the destination")


def gpu_admit(dest, wire, first, capacity):
    import torch

    validate_gpu_wire(dest, list(wire.shape), capacity)
    if wire.dtype != torch.bfloat16:
        raise TypeError("expected BF16 KV")
    with torch.inference_mode(), torch.cuda.device(dest.device):
        wire = wire.to(dest.device)
        legacy = tuple((layer[0].unsqueeze(0), layer[1].unsqueeze(0)) for layer in wire)
        seq = wire.shape[-2]
        dest.engine.batch.evict(0)
        dest.engine.admit(0, legacy, first, capacity - seq)
        dest.engine.synchronize()
        dest.pos, dest.last = seq, first


def gpu_handoff(source, dest, seq, capacity):
    wire = gpu_pack(source, seq)
    gpu_admit(dest, wire, source.last, capacity)
    return wire.numel() * wire.element_size()


def workers(args, capacity):
    if args.hardware == "v6e":
        import jax
        from native_tpu import Runner

        chips = jax.local_devices(backend="tpu")
        make_target = make_draft = Runner
        handoff = tpu_handoff
    else:
        import torch
        from exact_gpu import Draft
        from frozen_gpu import FrozenGPU

        chips = [torch.device("cuda", i) for i in range(torch.cuda.device_count())]
        make_target = partial(FrozenGPU, capacity=capacity)
        make_draft = partial(Draft, capacity=capacity)
        handoff = gpu_handoff
    if len(chips) != 4:
        raise ValueError(f"expected four local chips, found {chips}")
    target_p = [make_target(args.target, c) for c in chips[:2]]
    return (
        target_p,
        make_target(args.target, chips[3]),
        make_draft(args.draft, chips[1]),
        make_draft(args.draft, chips[2]),
        handoff,
    )


def run(target_p, target_v, draft_p, draft_d, prompt, length, capacity, handoff, pool):
    isl = len(prompt)

    def prepare_draft():
        _, prefill = timed(draft_p.start, prompt, capacity)
        if draft_p is draft_d:
            return prefill, 0, 0.0
        size, elapsed = timed(handoff, draft_p, draft_d, isl, capacity)
        return prefill, size, elapsed

    start = perf_counter()
    future = pool.submit(prepare_draft)
    first, prefill = timed(target_p.start, prompt, capacity)
    first_at = perf_counter()
    size, transfer = timed(handoff, target_p, target_v, isl, capacity)
    draft_prefill, draft_size, draft_transfer = future.result()
    tokens, catchup, accepted, proposed = [first], None, 0, 0
    while len(tokens) < length:
        left = length - len(tokens)
        width = min(4, left - 1)
        pos = isl + len(tokens) - 1
        candidates = draft_d.propose(tokens[-1], pos, width, catchup) if width else []
        decisions = target_v.verify([tokens[-1]] + candidates, pos)
        count = len(decisions) - 1
        if decisions[:count] != candidates[:count] or (
            count < width and decisions[-1] == candidates[count]
        ):
            raise ValueError("inconsistent prefix verification")
        tokens.extend(decisions)
        accepted += count
        proposed += width
        catchup = candidates[-1] if width and count == width else None
    return dict(
        token_ids=tokens,
        ttft_ms=1000 * (first_at - start),
        tpot_ms=1000 * (perf_counter() - first_at) / (length - 1),
        target_prefill_ms=prefill,
        target_kv_bytes=size,
        target_kv_ms=transfer,
        draft_prefill_ms=draft_prefill,
        draft_kv_bytes=draft_size,
        draft_kv_ms=draft_transfer,
        accepted=accepted,
        proposed=proposed,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", choices=["v6e", "a100"], required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--workloads", nargs="+", choices=list("ABC"), default=list("ABC")
    )
    parser.add_argument("--rids", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    # The frozen service rounds cache capacity to 128 on TPU. Jan's three totals are 2048.
    cap = max(((sum(shapes(w)) + 127) // 128) * 128 for w in args.workloads)
    target_p, verifier, draft_p, draft_d, handoff = workers(args, cap)
    with (
        args.out.open("x", buffering=1) as out,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        for w in args.workloads:
            isl, osl = shapes(w)
            # Compile tail widths, KV copies and prefill shapes on every participating chip.
            warm = make_prompt(isl, 1233)
            for src in target_p:
                first = src.start(warm, cap)
                for width in range(1, 6):
                    handoff(src, verifier, isl, cap)
                    verifier.verify([first] * width, isl)
            draft_p.start(warm, cap)
            handoff(draft_p, draft_d, isl, cap)
            draft_d.start(warm, cap)
            draft_d.propose(first, isl, 4, None)
            for rid in args.rids:
                layouts = (
                    ("direct", "split-draft")
                    if rid % 2 == 0
                    else ("split-draft", "direct")
                )
                for layout in layouts:
                    direct = layout == "direct"
                    src = target_p[rid % 2] if direct else target_p[0]
                    dp = draft_d if direct else draft_p
                    row = run(
                        src,
                        verifier,
                        dp,
                        draft_d,
                        make_prompt(isl, 1234 + rid),
                        osl,
                        cap,
                        handoff,
                        pool,
                    )
                    print(
                        json.dumps(
                            dict(
                                workload=w,
                                rid=rid,
                                seed=1234 + rid,
                                isl=isl,
                                osl=osl,
                                architecture=layout,
                                slots=("TTTT" if args.hardware == "v6e" else "GGGG"),
                                mode="sd",
                                draft_width=4,
                                role_chip_ids=[
                                    rid % 2 if direct else 0,
                                    2 if direct else 1,
                                    2,
                                    3,
                                ],
                                target_revision=verifier.revision,
                                draft_revision=draft_d.revision,
                                **row,
                            ),
                            separators=(",", ":"),
                        ),
                        file=out,
                    )


if __name__ == "__main__":
    main()
