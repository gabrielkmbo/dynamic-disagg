"""Replay a repository trace on four full vLLM replicas with host-streamed token timestamps.

Run from the checkout in a vLLM environment, e.g. python -m scripts.bench_vllm
--trace chat --rate 8 --n-requests 128 --max-slots 16 --seed 44 --out results/vllm.jsonl
"""

import argparse
import asyncio
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import struct
import tempfile
import time

import constants
from scripts.jan_workload import add_trace_arguments, apply_workload, workload_metadata
from scripts.run_experiment import load_max_slots, load_trace, prepare_trace


def clock_anchor():
    """Bracket the wall-clock read so monotonic token times can be joined to telemetry."""
    before = time.monotonic_ns()
    wall = time.time_ns()
    return before, wall, time.monotonic_ns()


async def run_replica(rank, config, work, gate, start):
    import torch
    import vllm
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    torch.set_num_threads(1)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**config["engine_options"]))

    def prompt(seed, length):
        cpu = torch.Generator().manual_seed(seed)
        return torch.randint(
            10, constants.VOCAB_SIZE - 10, (length,), generator=cpu
        ).tolist()

    async def request(rid, ids, output_len, scheduled):
        params = SamplingParams(
            temperature=0,
            min_tokens=output_len,
            max_tokens=output_len,
            ignore_eos=True,
            detokenize=False,
            output_kind=RequestOutputKind.DELTA,
        )
        await asyncio.sleep(max(0, scheduled - time.monotonic()))
        submitted = time.monotonic()
        tokens, times = [], []
        row = dict(
            _type="record",
            rid=rid,
            replica=rank,
            prompt_len=len(ids),
            output_len=output_len,
            scheduled_t=scheduled,
            submit_t=submitted,
            arrival_t=scheduled if config["arrivals"] == "recorded" else submitted,
            tokens=tokens,
            token_times=times,
            done_t=0.0,
        )
        try:
            async for response in engine.generate(
                {"prompt_token_ids": ids}, params, str(rid)
            ):
                received = time.monotonic()
                chunk = response.outputs[0].token_ids
                tokens.extend(chunk)
                times.extend([received] * len(chunk))
            if len(tokens) == output_len:
                row["done_t"] = times[-1]
            else:
                row["error"] = f"expected {output_len} tokens, received {len(tokens)}"
        except Exception as error:
            row["error"] = str(error)
        return row

    try:
        # Generate all CPU token IDs and warm the engine before starting the shared clock.
        warm_len = config["warmup_prompt_len"]
        warm = await request(
            -1,
            prompt(0, warm_len),
            min(8, config["max_seq_len"] - warm_len),
            time.monotonic(),
        )
        if not warm["done_t"]:
            raise RuntimeError(f"replica {rank} warmup failed: {warm.get('error')}")
        jobs = [
            (rid, prompt(config["seed"] + rid, length), output, offset)
            for rid, length, output, offset in work
        ]
        clock_before = clock_anchor()
        if gate.wait(timeout=900) == 0:
            start.value = time.monotonic() + 1
        gate.wait(timeout=30)
        rows = await asyncio.gather(
            *(
                request(rid, ids, size, start.value + offset)
                for rid, ids, size, offset in jobs
            )
        )
        clock_after = clock_anchor()
        for row, (_, ids, _, _) in zip(rows, jobs):
            row["prompt_i32_sha256"] = hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()
        return dict(vllm=vllm.__version__, device=torch.cuda.get_device_name(0), rows=rows,
                    clocks=[clock_before, clock_after])
    finally:
        engine.shutdown()


def launch_replica(rank, devices, config, work, gate, start, scratch):
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[rank]
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    result = asyncio.run(run_replica(rank, config, work[rank::4], gate, start))
    (scratch / f"{rank}.json").write_text(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_trace_arguments(parser)
    parser.set_defaults(ttft_slo=None, tpot_slo=None)
    parser.add_argument(
        "--rate", type=float, help="Poisson requests/s for untimed traces"
    )
    parser.add_argument("--n-requests", type=int)
    parser.add_argument("--max-slots", type=int)
    parser.add_argument(
        "--kv-cache-slots", type=int,
        help="Reserve KV memory for this many full-length sequences (defaults to --max-slots).",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    apply_workload(args)
    slots = load_max_slots(args)
    cache_slots = slots if args.kv_cache_slots is None else args.kv_cache_slots
    if cache_slots < 1:
        parser.error("--kv-cache-slots must be positive")
    if slots < 1 or (args.n_requests is not None and args.n_requests < 1):
        parser.error("positive slot and request counts required")
    if args.rate is not None and (not math.isfinite(args.rate) or args.rate <= 0):
        parser.error("--rate must be positive and finite")
    try:
        rows, offsets = prepare_trace(
            load_trace(args.trace),
            args.n_requests,
            [] if args.rate is None else [args.rate],
        )
    except ValueError as error:
        parser.error(str(error))
    lengths = [(r["prompt_len"], r["output_len"]) for r in rows]
    if any(type(n) is not int or n < 1 for pair in lengths for n in pair):
        parser.error("trace must contain positive integer input/output lengths")
    capacity = (max(i + o for i, o in lengths) + 255) // 256 * 256
    if capacity > constants.MAX_SEQ_LEN:
        parser.error(
            f"trace exceeds the project's {constants.MAX_SEQ_LEN}-token context limit"
        )
    recorded = offsets is not None
    if not recorded:
        rng = random.Random(args.seed)
        offsets = list(itertools.accumulate(rng.expovariate(args.rate) for _ in rows))
    work = [(rid, i, o, t) for rid, ((i, o), t) in enumerate(zip(lengths, offsets))]
    devices = os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")[:4]
    if len(set(devices)) != 4 or not all(devices):
        parser.error("four distinct visible GPUs are required")
    bytes_per_token = (
        4 * constants.NUM_LAYERS * constants.NUM_KV_HEADS * constants.HEAD_DIM
    )
    options = dict(
        model=constants.MODEL_NAME,
        revision=constants.MODEL_REVISION,
        dtype="bfloat16",
        max_model_len=capacity,
        max_num_seqs=slots,
        kv_cache_memory_bytes=cache_slots * capacity * bytes_per_token,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_num_batched_tokens=2048,
        tensor_parallel_size=1,
        seed=args.seed,
        disable_log_stats=True,
    )
    config = dict(
        engine="vllm",
        world_size=4,
        engine_options=options,
        model_revision=constants.MODEL_REVISION,
        max_seq_len=capacity,
        max_slots=slots,
        kv_cache_slots=cache_slots,
        arrivals="recorded" if recorded else "poisson",
        rate=args.rate,
        seed=args.seed,
        measurement="in-process host stream; TTFT from schedule for recorded, submission for Poisson",
        trace=args.trace,
        n_requests=len(rows),
        warmup_prompt_len=lengths[0][0],
        trace_sha256=hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    )

    if args.workload:
        config.update(workload_metadata(args.workload),
                      ttft_slo_s=args.ttft_slo, tpot_slo_s=args.tpot_slo)

    import torch.multiprocessing as mp

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        scratch = Path(tmp)
        mp.spawn(
            launch_replica,
            args=(devices, config, work, ctx.Barrier(4), ctx.Value("d", 0), scratch),
            nprocs=4,
            join=True,
        )
        ranks = [
            json.loads((scratch / f"{rank}.json").read_text()) for rank in range(4)
        ]
        results = sorted(
            (r for replica in ranks for r in replica["rows"]), key=lambda r: r["rid"]
        )
        config.update(
            vllm_version=ranks[0]["vllm"], devices=[r["device"] for r in ranks],
            replica_clocks=[r["clocks"] for r in ranks],
            runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        output = scratch / "run.jsonl"
        with output.open("w") as stream:
            stream.write(json.dumps(dict(_type="header", config=config)) + "\n")
            for row in results:
                stream.write(json.dumps(row) + "\n")
        output.replace(args.out)
    completed = sum(r["done_t"] > 0 for r in results)
    print(f"{completed}/{len(rows)} completed: {args.out}")
    if completed != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
