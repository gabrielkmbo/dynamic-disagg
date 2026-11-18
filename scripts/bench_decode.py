"""Measure decode latency and memory without arrival/scheduling effects."""

import argparse
import gc
from functools import partial
import json
import os
import time
from pathlib import Path

import torch

from constants import TRACES
from system.engine import Engine, Mode, DecodeBatch, make_prompt
from system.fast import Model, DecodeBatch as FastBatch
from system import kernels


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", choices=list(TRACES), default="chat")
    variants = ["hf", "static", "fused", "graph", "gqa"]
    ap.add_argument("--engine", choices=[*variants, "flash2"], help="benchmark one engine")
    ap.add_argument("--prompt-len", type=int, help="override the workload's input length")
    ap.add_argument("--out-dir", type=Path, default=Path("experiments/01-decode"))
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 24])
    ap.add_argument("--prefill-batches", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--profile", action="store_true")
    tuning = ap.add_mutually_exclusive_group()
    tuning.add_argument(
        "--profile-attention",
        action="store_true",
        help="Mark a scalar/GQA pair for Nsight Compute",
    )
    tuning.add_argument(
        "--attention-tuning",
        nargs="?",
        const="all",
        choices=["all", "split", "grouped"],
    )
    args = ap.parse_args()
    if any(n < 1 for n in [*args.batches, *args.prefill_batches, args.steps]) or (
        args.prompt_len is not None and args.prompt_len < 1
    ):
        ap.error("batch sizes, steps and prompt length must be positive")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    os.environ["DISAGG_ENGINE"] = "hf"
    device = torch.device("cuda:0")
    if args.attention_tuning or args.profile_attention:
        torch.manual_seed(1234)
        rows = []
        candidates = []
        if args.attention_tuning in ("all", "split"):
            candidates += [
                ("split", t, w)
                for t, w in [(128, 4), (128, 8), (256, 4), (256, 8), (512, 8)]
            ]
        if args.attention_tuning in ("all", "grouped"):
            candidates += [
                ("grouped", t, w) for t in [64, 128, 256, 512] for w in [4, 8]
            ]
            candidates += [
                ("pipelined", t, w)
                for t in [64, 128, 256, 512, 1024, 2048]
                for w in [4, 8]
            ]
        workloads = [TRACES[args.trace]] if args.profile_attention else TRACES.values()
        for workload in workloads:
            length = workload["prompt_len"]
            for size in args.batches:
                capacity = (length + workload["output_len"] + 255) // 256 * 256
                q = torch.randn(size, 32, 128, device=device, dtype=torch.bfloat16)
                k = torch.randn(
                    size, 8, capacity, 128, device=device, dtype=torch.bfloat16
                )
                v = torch.randn_like(k)
                pos = torch.full((size,), length - 1, device=device, dtype=torch.long)
                slots = torch.arange(size, device=device)
                reference = kernels.attention(q, k, v, pos, slots)
                if args.profile_attention:
                    for _ in range(20):
                        kernels.attention(q, k, v, pos, slots)
                        kernels.grouped_attention(q, k, v, pos, slots)
                    torch.cuda.synchronize()
                    torch.cuda.profiler.start()
                    reference = kernels.attention(q, k, v, pos, slots)
                    actual = kernels.grouped_attention(q, k, v, pos, slots)
                    torch.cuda.synchronize()
                    torch.cuda.profiler.stop()
                    torch.testing.assert_close(actual, reference, atol=0.004, rtol=0.02)
                    continue
                for kind, tile, warps in candidates:
                    call = (
                        partial(kernels.attention, q, k, v, pos, slots, tile, warps)
                        if kind == "split"
                        else partial(
                            kernels.grouped_attention,
                            q,
                            k,
                            v,
                            pos,
                            slots,
                            chunk=tile,
                            pipeline=kind == "pipelined",
                            warps=warps,
                        )
                    )
                    actual = call()
                    torch.testing.assert_close(actual, reference, atol=0.004, rtol=0.02)
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            for _ in range(10):
                                output = call()
                    torch.cuda.current_stream().wait_stream(stream)
                    graph.replay()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    start.record()
                    for _ in range(20):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    row = dict(
                        length=length,
                        batch=size,
                        kernel=kind,
                        tile=tile,
                        inner_tile=64 if kind == "pipelined" else tile,
                        warps=warps,
                        gpu_us=start.elapsed_time(end) * 1000 / 200,
                    )
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    del graph, output
        if args.attention_tuning:
            Path(
                f"experiments/01-decode/attention_tuning_{args.attention_tuning}.json"
            ).write_text(json.dumps(rows, indent=2) + "\n")
        return
    engine = Engine(Mode.PREFILL_ONLY, device)
    length = args.prompt_len or TRACES[args.trace]["prompt_len"]
    capacity = (
        (length + max(TRACES[args.trace]["output_len"], args.steps + 10) + 255)
        // 256
        * 256
    )
    prompt = make_prompt(length, 1234)
    first, cache = engine.prefill(prompt)
    legacy = cache.to_legacy_cache()
    results = []
    prefills = []
    for variant in [args.engine] if args.engine else variants:
        runner = None if variant == "hf" else Model(engine.model, capacity, variant)
        engine.runner = runner
        if variant in ["hf", "fused", "flash2"]:
            for count in args.prefill_batches:
                prompts = [make_prompt(length, 1234 + i) for i in range(count)]
                outputs = engine.prefill_batch(prompts)
                del outputs
                times = []
                for _ in range(5):
                    start = time.perf_counter()
                    outputs = engine.prefill_batch(prompts)
                    times.append((time.perf_counter() - start) * 1000)
                    del outputs
                times.sort()
                prefills.append(
                    dict(engine=variant, trace=args.trace, prompt_len=length, batch=count, p50_ms=times[2])
                )
                print("prefill", json.dumps(prefills[-1]), flush=True)
        for size in args.batches:
            batch = (
                DecodeBatch(engine.model, device, size)
                if variant == "hf"
                else FastBatch(runner, device, size, capacity, variant)
            )
            if variant in ("graph", "gqa", "flash2"):
                batch.warmup()
            for rid in range(size):
                batch.admit(rid, legacy, first, args.steps + 10)
            for _ in range(3):
                batch.step()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            samples = []
            for _ in range(args.steps):
                start = time.perf_counter()
                batch.step()
                samples.append((time.perf_counter() - start) * 1000)
            samples.sort()
            row = dict(
                engine=variant,
                trace=args.trace,
                prompt_len=length,
                batch=size,
                cache_capacity=capacity,
                p50_ms=samples[len(samples) // 2],
                p90_ms=samples[int(len(samples) * 0.9)],
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
            results.append(row)
            print(json.dumps(row), flush=True)
            if args.profile:
                from collections import defaultdict
                from torch.profiler import profile, ProfilerActivity

                with profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
                ) as prof:
                    batch.step()
                    batch.step()
                grouped = defaultdict(lambda: [0, 0.0])
                for event in prof.events():
                    if event.device_type == torch.autograd.DeviceType.CUDA:
                        grouped[event.name][0] += 1
                        grouped[event.name][1] += event.device_time_total / 2
                kernel_rows = [
                    dict(name=k, count_per_step=v[0] / 2, gpu_us_per_step=v[1])
                    for k, v in sorted(grouped.items(), key=lambda x: -x[1][1])
                ]
                path = args.out_dir / f"profile_{args.trace}_{variant}_b{size}.json"
                path.write_text(json.dumps(kernel_rows, indent=2) + "\n")
            del batch
            gc.collect()
            torch.cuda.empty_cache()
        del runner
    suffix = "_profile" if args.profile else ""
    path = args.out_dir / f"decode_{args.trace}{suffix}.json"
    path.write_text(json.dumps(results, indent=2) + "\n")
    (args.out_dir / f"prefill_{args.trace}.json").write_text(
        json.dumps(prefills, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
