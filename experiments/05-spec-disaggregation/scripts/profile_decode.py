"""Measure every occupancy for the frozen continuous-batch decode calculator.

Each pass admits synthetic KV at three representative context lengths, times a
few real decode steps at each occupancy, then times evictions. No transport runs.
"""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

from scripts.jan_workload import apply_workload
from sim import measure
from sim.calc import load_workload, trace_hash


def profile(args):
    apply_workload(args)
    trace = load_workload(args.trace, args.n_requests)
    factory = measure.tpu_engine if args.weights else measure.gpu_engine
    engine, kv, hardware, identity = factory(args, "decode", trace, args.max_slots)
    shape = {(r["prompt_len"], r["output_len"]) for r in trace}
    if len(shape) != 1:
        raise ValueError("this profiler expects a fixed Jan workload")
    isl, osl = shape.pop()
    contexts = [isl + int((osl - 1) * progress) for progress in (0, 0.45, 0.8)]
    path = Path(args.out)
    with path.with_suffix(".tmp").open("w") as f:

        def emit(**row):
            print(json.dumps(row), file=f)

        emit(
            role="decode",
            workload=args.workload,
            engine=identity["engine"],
            hardware=hardware,
            model_revision=identity["model_revision"],
            n_requests=len(trace),
            seed=args.seed,
            max_slots=args.max_slots,
            trace_sha256=trace_hash(trace),
            measured_contexts=contexts,
        )
        for repeat in range(3):
            # Reinitialize after 4 occupancy levels to avoid running a row past its OSL.
            for low in range(1, args.max_slots + 1, 4):
                high = min(low + 3, args.max_slots)
                for rid in range(high):
                    n = contexts[(rid + repeat) % len(contexts)]

                    def admit():
                        engine.admit(
                            rid,
                            kv.finish_recv_kv(kv.synthetic(n, engine.device), n),
                            0,
                            isl + osl - n,
                        )

                    duration = measure.timed(engine, admit)
                    if rid + 1 >= low:
                        emit(kind="admit", b=rid, s=duration)
                        for _ in range(3):
                            emit(
                                kind="step",
                                b=rid + 1,
                                s=measure.timed(engine, engine.decode_step),
                            )
                for b in range(high, 0, -1):
                    duration = measure.timed(engine, lambda: engine.batch.evict(b - 1))
                    if b >= low:
                        emit(kind="evict", b=b, s=duration)
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workload", required=True, choices="ABC")
    p.add_argument("--out", required=True)
    p.add_argument("--weights")
    p.add_argument("--max-slots", type=int, required=True)
    p.set_defaults(engine="flash2", device=0, n_requests=None, seed=None, trace=None)
    args = p.parse_args()
    if not args.weights:
        import torch
    with nullcontext() if args.weights else torch.inference_mode():
        profile(args)
