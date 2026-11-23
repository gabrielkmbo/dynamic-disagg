"""One-GPU calibration: prefill latency, decode step grid, and 64-slot memory.

--prefill-only measures just prefill at --prefill-lens (used for calibration_extra.json, which
extends the prefill table beyond [512, 2000] for the extension workloads without touching
calibration.json).
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PREFILL_LENS = [512, 768, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1856, 1920, 1984, 2000]
BATCHES = [16, 32, 48, 64]
CTXS = [512, 1024, 1536, 1984]


def measure_memory(engine, after_warmup, args, device, make_prompt):
    first, cache = engine.prefill(make_prompt(2000, seed=0))
    torch.cuda.synchronize()
    engine.admit(0, cache.to_legacy_cache(), first, 48)
    del cache
    engine.decode_step()
    engine.batch.evict(0)
    torch.cuda.synchronize()
    return dict(slots=args.slots, max_seq=args.max_seq,
                after_warmup_gib=after_warmup / 2**30,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                total_gib=torch.cuda.get_device_properties(device).total_memory / 2**30)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--prefill-reps", type=int, default=10)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out", default=str(HERE / "calibration.json"))
    ap.add_argument("--prefill-lens", type=int, nargs="+", default=PREFILL_LENS)
    ap.add_argument("--prefill-only", action="store_true")
    ap.add_argument("--decode-only", action="store_true", help="skip memory and prefill")
    ap.add_argument("--batches", type=int, nargs="+", default=BATCHES)
    ap.add_argument("--ctxs", type=int, nargs="+", default=CTXS)
    args = ap.parse_args()
    os.environ["DISAGG_ENGINE"] = "flash2"
    os.environ["DISAGG_MAX_SEQ"] = str(args.max_seq)
    from system.engine import Engine, Mode, make_prompt, synthetic_cache
    from system.worker import _warmup
    device = torch.device("cuda:0")
    torch.set_num_threads(1)
    engine = Engine(Mode.MIXED, device, args.slots)
    import constants
    assert engine.model.config._commit_hash == constants.MODEL_REVISION
    runner = engine.runner
    print("runner", type(runner).__name__, getattr(runner, "variant", None),
          getattr(runner, "d", None), flush=True)
    _warmup(engine, Mode.MIXED)
    torch.cuda.synchronize()
    after_warmup = torch.cuda.max_memory_allocated()
    if args.prefill_only or args.decode_only:
        memory = None
    else:
        memory = measure_memory(engine, after_warmup, args, device, make_prompt)
    print("memory", json.dumps(memory), flush=True)
    prefill = {}
    for L in ([] if args.decode_only else args.prefill_lens):
        prompt = make_prompt(L, seed=L)
        for _ in range(2):
            engine.prefill(prompt)
        torch.cuda.synchronize()
        times = []
        for _ in range(args.prefill_reps):
            start = time.perf_counter()
            engine.prefill(prompt)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        times.sort()
        prefill[L] = dict(p50_s=times[len(times) // 2], min_s=times[0], max_s=times[-1])
        print("prefill", L, json.dumps(prefill[L]), flush=True)

    decode = []
    for ctx in ([] if args.prefill_only else args.ctxs):
        legacy = synthetic_cache(ctx, device, seed=ctx)
        max_new = min(args.max_seq - ctx, 4 + args.steps + 40)
        for B in args.batches:
            for rid in range(B):
                engine.admit(rid, legacy, 1, max_new)
            for _ in range(3):
                engine.decode_step()
            torch.cuda.synchronize()
            samples = []
            for _ in range(args.steps):
                start = time.perf_counter()
                engine.decode_step()
                torch.cuda.synchronize()
                samples.append(time.perf_counter() - start)
            samples.sort()
            row = dict(ctx=ctx, batch=B, p50_s=samples[len(samples) // 2],
                       p90_s=samples[int(0.9 * len(samples))])
            decode.append(row)
            print("decode", json.dumps(row), flush=True)
            for rid in range(B):
                engine.batch.evict(rid)
        del legacy
    Path(args.out).write_text(json.dumps(dict(
        engine="flash2", model_revision=engine.model.config._commit_hash,
        gpu=torch.cuda.get_device_name(device), memory=memory,
        prefill=prefill, decode=decode), indent=2) + "\n")


if __name__ == "__main__":
    main()
