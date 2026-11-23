"""Measure prefill or decode compute alone on a workload, for sim.calc.

    python -m sim.measure prefill --trace chat --n-requests 128 --engine flash2
    python -m sim.measure decode  --trace chat --n-requests 128 --engine flash2 --max-slots 16
    python -m sim.measure decode  --trace chat --n-requests 128 --weights CKPT --max-slots 16   # TPU

One device, one process, no controller and no transport: the engine is driven
with the calls the worker loops make, back to back, and each is timed.

    prefill   one record per request: prefill_s, pack_s
    decode    one record per operation: kind (step, admit, evict), the batch
              size b it ran at, and its duration; every b up to --max-slots

See docs/kv-sim/CALCULATOR.md, section 4.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time

from constants import RESULTS_DIR
from scripts.jan_workload import add_trace_arguments, apply_workload, workload_metadata
from sim.calc import load_workload, trace_hash


def timed(engine, fn) -> float:
    engine.synchronize()
    start = time.perf_counter()
    fn()
    engine.synchronize()
    return time.perf_counter() - start


def measure_prefill(engine, kv, trace, seed):
    from system.engine import make_prompt
    for rid, req in enumerate(trace):
        prompt, out = make_prompt(req["prompt_len"], seed + rid), []
        prefill_s = timed(engine, lambda: out.extend(engine.prefill_batch([prompt])))
        pack_s = timed(engine, lambda: kv.pack_kv(out[0][1], rid, req["prompt_len"]))
        yield {"rid": rid, "prompt_len": req["prompt_len"],
               "prefill_s": prefill_s, "pack_s": pack_s}


def measure_decode(engine, kv, trace, max_slots, steps_per_level):
    batch = engine.batch
    requests = enumerate(itertools.cycle(trace))
    mean_out = sum(r["output_len"] for r in trace) / len(trace)

    def admit():
        rid, req = next(requests)
        n = req["prompt_len"]
        legacy = kv.finish_recv_kv(kv.synthetic(n, engine.device), n)
        engine.admit(rid, legacy, 0, req["output_len"])

    for target in range(1, max_slots + 1):
        # Hold `target` rows, admitted evenly spaced as steady arrivals would be,
        # so rows sit at mixed points of their generation.
        spacing = max(1, int(mean_out / target))
        since = spacing
        for _ in range(steps_per_level):
            if len(batch) < target and since >= spacing:
                yield {"kind": "admit", "b": len(batch), "s": timed(engine, admit)}
                since = 0
            since += 1
            if batch.is_empty:
                continue
            yield {"kind": "step", "b": len(batch), "s": timed(engine, engine.decode_step)}
            for rid in batch.finished():
                yield {"kind": "evict", "b": len(batch),
                       "s": timed(engine, lambda: batch.evict(rid))}
        for rid in batch.rids():
            batch.evict(rid)


def gpu_engine(args, role, trace, max_slots):
    """The GPU engine, set up as the driver sets it up, and its handoff backend."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from sim.client import GpuKv
    max_seq = max(r["prompt_len"] + r["output_len"] for r in trace)
    os.environ["DISAGG_ENGINE"] = args.engine
    os.environ["DISAGG_MAX_SEQ"] = str((max_seq + 255) // 256 * 256)
    from system.engine import Engine, Mode, make_prompt
    from system.worker import _warmup
    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)        # the Triton kernels launch on the current device
    mode = Mode.PREFILL_ONLY if role == "prefill" else Mode.DECODE_ONLY
    engine = Engine(mode, device, max_slots)
    _warmup(engine, mode)
    if role == "prefill":
        for n in sorted({r["prompt_len"] for r in trace}):   # first use of a shape is slow
            engine.prefill_batch([make_prompt(n, seed=0)])
    return engine, GpuKv(), torch.cuda.get_device_name(device).replace(" ", "-"), {
        "engine": args.engine, "model_revision": engine.model.config._commit_hash}


def tpu_engine(args, role, trace, max_slots):
    """Gabe's JAX engine behind the same interface (sim.tpu)."""
    import jax
    from sim import tpu
    chip = jax.devices("tpu")[args.device]
    engine = tpu.TpuEngine(tpu.tpu.load_model(args.weights, chip), chip, max_slots,
                           max(r["prompt_len"] + r["output_len"] for r in trace))
    engine.warmup(role, [r["prompt_len"] for r in trace])
    return engine, engine, "v6e", {
        "engine": "jax", "model_revision": tpu.tpu.run_metadata(args.weights)["model_revision"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("role", choices=["prefill", "decode"])
    add_trace_arguments(ap)
    ap.add_argument("--n-requests", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--engine", default="flash2",
                    choices=["hf", "static", "fused", "graph", "gqa", "flash2"])
    ap.add_argument("--weights", help="TPU: checkpoint directory; selects the JAX engine")
    ap.add_argument("--max-slots", type=int, default=None)
    ap.add_argument("--steps-per-level", type=int,
                    help="decode steps timed at each batch size (default: two generations)")
    ap.add_argument("--device", type=int, default=0, help="GPU or TPU chip index")
    ap.add_argument("--hardware", help="label for this device (default: its name)")
    ap.add_argument("--out", help="default results/measure_<role>_<hardware>_<engine>_<trace>.jsonl")
    args = ap.parse_args()
    apply_workload(args)
    if args.weights:
        return run(args)
    import torch
    with torch.inference_mode():
        run(args)


def run(args) -> None:
    from scripts.run_experiment import load_max_slots
    trace = load_workload(args.trace, args.n_requests)
    max_slots = load_max_slots(args)
    engine, kv, hardware, identity = (tpu_engine if args.weights else gpu_engine)(
        args, args.role, trace, max_slots)

    hardware = args.hardware or hardware
    name = os.path.splitext(os.path.basename(args.trace))[0]
    out = args.out or os.path.join(
        RESULTS_DIR, f"measure_{args.role}_{hardware}_{identity['engine']}_{name}.jsonl")
    header = {**workload_metadata(args.workload), "role": args.role, "hardware": hardware, **identity,
              "trace": args.trace, "n_requests": len(trace),
              "trace_sha256": trace_hash(trace), "seed": args.seed}
    if args.role == "prefill":
        rows = measure_prefill(engine, kv, trace, args.seed)
    else:
        header["max_slots"] = max_slots
        steps = args.steps_per_level or 2 * max(r["output_len"] for r in trace)
        rows = measure_decode(engine, kv, trace, max_slots, steps)

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out + ".tmp", "w") as fh:
        fh.write(json.dumps(header) + "\n")
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    os.replace(out + ".tmp", out)
    print(out)


if __name__ == "__main__":
    main()
