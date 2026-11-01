"""Measure decode latency and memory without arrival/scheduling effects."""

import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch

from constants import TRACES
from system.engine import Engine, Mode, DecodeBatch, make_prompt
from system.fast import Model, DecodeBatch as FastBatch


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace', choices=list(TRACES), default='chat')
    ap.add_argument('--batches', type=int, nargs='+', default=[1, 8, 24])
    ap.add_argument('--steps', type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.environ['DISAGG_ENGINE'] = 'hf'
    device = torch.device('cuda:0')
    engine = Engine(Mode.PREFILL_ONLY, device)
    length = TRACES[args.trace]['prompt_len']
    capacity = (length + args.steps + 255 + 10) // 256 * 256
    prompt = make_prompt(length, 1234)
    first, cache = engine.prefill(prompt)
    legacy = cache.to_legacy_cache()
    results = []
    for variant in ['hf', 'static', 'fused', 'graph']:
        runner = None if variant == 'hf' else Model(engine.model, capacity, variant)
        for size in args.batches:
            batch = DecodeBatch(engine.model, device, size) if variant == 'hf' else FastBatch(runner, device, size, capacity, variant)
            if variant == 'graph':
                batch.warmup()
            for rid in range(size):
                batch.admit(rid, legacy, first, args.steps+10)
            for _ in range(3):
                batch.step()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            samples = []
            for _ in range(args.steps):
                start = time.perf_counter()
                batch.step()
                samples.append((time.perf_counter()-start)*1000)
            samples.sort()
            row = dict(engine=variant, trace=args.trace, batch=size,
                       p50_ms=samples[len(samples)//2], p90_ms=samples[int(len(samples)*.9)],
                       peak_gib=torch.cuda.max_memory_allocated()/2**30)
            results.append(row)
            print(json.dumps(row), flush=True)
            del batch
            gc.collect()
            torch.cuda.empty_cache()
        del runner
    path = Path(f'experiments/01-decode/decode_{args.trace}.json')
    path.write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()
