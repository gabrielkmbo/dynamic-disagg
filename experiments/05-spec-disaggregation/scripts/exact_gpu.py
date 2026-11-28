"""Measure frozen AR, SD, and cross-round SSD on two independent A100s."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import torch

from frozen_gpu import FrozenGPU
from native_cross import generate, speculative, timed
from native_sd import shapes
from system.engine import make_prompt


class Draft(FrozenGPU):
    """An optimistic branch owns the suffix it could overwrite on rejection."""

    expected_revision = "c1899de289a04d12100db370d81485cdf75e47ca"

    def call(self, op, *args):
        with torch.cuda.device(self.device):
            if op == "start":
                self.saved = None
                return timed(self.start, *args)
            if op == "forecast":
                old_pos, width, previous, pos, next_width, catchup = args
                kv = self.engine.batch.kv
                if self.saved is not None:
                    raise RuntimeError("tentative branch was not resolved")
                self.saved = (
                    old_pos,
                    kv[..., old_pos : old_pos + width + 1, :].clone(),
                )
                return timed(self.propose, previous, pos, next_width, catchup)
            if op == "resolve":
                start, window = self.saved
                if not args[0]:
                    self.engine.batch.kv[
                        ..., start : start + window.shape[-2], :
                    ].copy_(window)
                self.saved = None
                self.engine.synchronize()
                return None
            if op != "propose":
                raise ValueError(op)
            return timed(self.propose, *args)

    def propose(self, current, pos, width, catchup):
        with torch.cuda.device(self.device):
            row = self.engine.batch.requests[0]
            if catchup is not None:
                row[1:4] = [pos - 1, catchup, self.capacity - pos + 1]
                self.engine.decode_step()
            row[1:4] = [pos, current, self.capacity - pos]
            return [self.engine.decode_step()[0] for _ in range(width)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--draft", type=Path, required=True)
    p.add_argument("--rids", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--workloads", nargs="+", choices=list("ABC"), default=list("ABC"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    capacity = max(sum(shapes(w)) for w in args.workloads)
    target = FrozenGPU(args.model, torch.device("cuda:0"), capacity)
    draft = Draft(args.draft, torch.device("cuda:1"), capacity)
    physical = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    with (
        ThreadPoolExecutor(max_workers=3) as pool,
        args.out.open("x", buffering=1) as out,
    ):
        for w in args.workloads:
            isl, osl = shapes(w)
            prompt = make_prompt(isl, 1233)
            # Exclude compilation and allocator setup from every measured configuration.
            speculative(target, draft, prompt, 12, capacity, 4, True, pool)
            for rid in args.rids:
                prompt = make_prompt(isl, 1234 + rid)
                baseline = generate(target, None, prompt, osl, 0, capacity)
                for mode in (
                    ("ar", "sd", "ssd") if rid % 2 == 0 else ("ar", "ssd", "sd")
                ):
                    row = (
                        baseline
                        if mode == "ar"
                        else speculative(
                            target, draft, prompt, osl, capacity, 4, mode == "ssd", pool
                        )
                    )
                    ids = row["token_ids"]
                    difference = next(
                        (
                            i
                            for i, (a, b) in enumerate(zip(ids, baseline["token_ids"]))
                            if a != b
                        ),
                        None,
                    )
                    record = dict(
                        kind="request",
                        workload=w,
                        seed=1234 + rid,
                        rid=rid,
                        target_device="a100",
                        draft_device="a100" if mode != "ar" else None,
                        target_verifier=target.verifier,
                        draft_impl="flash2",
                        mode=mode,
                        physical_target_chip=physical[0],
                        physical_draft_chip=physical[1] if mode != "ar" else None,
                        target_revision=target.revision,
                        draft_revision=draft.revision if mode != "ar" else None,
                        isl=isl,
                        osl=osl,
                        draft_width=0 if mode == "ar" else 4,
                        matches_reference=ids == baseline["token_ids"],
                        first_difference=difference,
                        output_sha256=hashlib.sha256(
                            json.dumps(ids).encode()
                        ).hexdigest(),
                        **row,
                    )
                    print(json.dumps(record, separators=(",", ":")), file=out)


if __name__ == "__main__":
    main()
