"""Greedy speculative requests across model workers, optionally over a private SSH pipe.

For physical trials run this file on the GPU. ``--remote-command`` starts
native_tpu.py --mode serve. By default only token IDs cross the link. Passing
--draft-prefill-model and its matching revision moves the real BF16 draft KV
from the GPU to the TPU once per prompt. Reported KV time includes packing,
checksums, transport and device admission. A remote target's width-zero control
incurs one coordinator round trip per generated token.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time


def timed(fn, *args):
    begin = time.perf_counter()
    return fn(*args), (time.perf_counter() - begin) * 1000


def propose(runner, previous, pos, width, catchup):
    # An all-accepted block leaves one extra accepted token outside the draft KV.
    if catchup is not None:
        runner.block([catchup], pos - 1)
    result = []
    for i in range(width):
        previous = runner.block([previous], pos + i)[0]
        result.append(previous)
    return result


def generate(target, draft, prompt, length, width, capacity, pool=None):
    verify = getattr(target, "verify", target.block)
    begin = time.perf_counter()
    pending = pool.submit(timed, draft.start, prompt, capacity) if width and pool else None
    first, target_prefill = timed(target.start, prompt, capacity)
    first_at = time.perf_counter()
    draft_prefill = 0.0
    if width:
        _, draft_prefill = pending.result() if pending else timed(draft.start, prompt, capacity)
    kv_ms, kv_bytes = getattr(draft, "last_transfer", (0.0, 0)) if width else (0.0, 0)
    tokens, rounds, catchup = [first], [], None
    while len(tokens) < length:
        pos = len(prompt) + len(tokens) - 1
        candidates, draft_ms = ([], 0.0)
        if width:
            candidates, draft_ms = timed(draft.propose, tokens[-1], pos, width, catchup)
        pred, verify_ms = timed(verify, [tokens[-1]] + candidates, pos)
        accepted = next((i for i, (a, b) in enumerate(zip(candidates, pred)) if a != b), len(candidates))
        emitted = pred[: min(length - len(tokens), accepted + 1)]
        tokens.extend(emitted)
        catchup = candidates[-1] if width and accepted == width else None
        released = time.perf_counter()
        rounds.append(
            dict(
                proposed=len(candidates),
                proposed_token_ids=candidates,
                accepted=accepted,
                emitted=len(emitted),
                draft_ms=draft_ms,
                verify_ms=verify_ms,
                release_ms=1000 * (released - begin),
            )
        )
    return dict(
        ttft_ms=1000 * (first_at - begin),
        tpot_ms=1000 * (released - first_at) / (length - 1),
        target_prefill_ms=target_prefill,
        draft_prefill_ms=draft_prefill - kv_ms,
        kv_ms=kv_ms,
        kv_bytes=kv_bytes,
        token_ids=tokens,
        rounds=rounds,
    )


def requests(args, target, draft, shapes, prompt_fn, bucket, emit, split=False):
    if any(k < 0 for k in args.widths) or min(args.rids) < 0:
        raise ValueError("widths and rids must be nonnegative")
    with ThreadPoolExecutor(max_workers=1) as pool:
        for workload in args.workloads:
            isl, full = shapes[workload]
            osl = min(full, args.output_limit or full)
            if osl < 2:
                raise ValueError("throughput requires at least two output tokens")
            cap = bucket(isl + full + max(args.widths) + 1)
            warm_prompt = prompt_fn(workload, isl, 1234)
            # Compile/cache each shape before timing. Fixed-width proposals also run at the tail.
            target.start(warm_prompt, cap)
            draft.start(warm_prompt, cap)
            draft.block([1], isl)
            for width in set(args.widths) | {0}:
                target.block([1] * (width + 1), isl)
            for rid in args.rids:
                prompt = prompt_fn(workload, isl, 1234 + rid)
                reference = None
                for width in sorted(set(args.widths) | {0}):
                    row = generate(target, draft, prompt, osl, width, cap, pool if split else None)
                    tokens = row["token_ids"]
                    if width == 0:
                        reference = tokens
                    mismatch = next(
                        (i for i, (x, y) in enumerate(zip(reference, tokens)) if x != y), None
                    )
                    emit(
                        dict(
                            kind="request",
                            workload=workload,
                            rid=rid,
                            seed=1234 + rid,
                            isl=isl,
                            osl=osl,
                            draft_width=width,
                            draft_device=draft.name if width else None,
                            draft_prefill_device=getattr(draft, "prefill_device", draft.name)
                            if width
                            else None,
                            target_device=target.name,
                            target_revision=target.revision,
                            draft_revision=draft.revision if width else None,
                            first_difference=mismatch,
                            matches_reference=mismatch is None,
                            output_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                            **row,
                        )
                    )


class Remote:
    def __init__(self, cmd):
        self.process = subprocess.Popen(
            shlex.split(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        self.name, self.revision = self.reply()
        self.prefill_source = None

    def reply(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"worker exited with {self.process.poll()}")
        return json.loads(line)

    def call(self, method, *args):
        print(json.dumps([method, args]), file=self.process.stdin, flush=True)
        return self.reply()

    def start(self, ids, capacity):
        if self.prefill_source is None:
            return self.call("start", ids, capacity)
        first = self.prefill_source.start(ids, capacity)
        begin = time.perf_counter()
        shape, data = self.prefill_source.pack()
        digest = hashlib.sha256(data).hexdigest()
        header = ["admit", [shape, capacity, len(data), digest]]
        print(json.dumps(header), file=self.process.stdin, flush=True)
        self.process.stdin.buffer.write(data)
        self.process.stdin.buffer.flush()
        if self.reply() != digest:
            raise ValueError("draft KV checksum mismatch after admission")
        self.last_transfer = ((time.perf_counter() - begin) * 1000, len(data))
        return first

    def block(self, *args):
        return self.call("block", *args)

    def propose(self, *args):
        return self.call("propose", *args)

    def verify(self, *args):
        return self.call("verify", *args)

    def close(self):
        self.process.stdin.close()
        if self.process.wait():
            raise RuntimeError("remote TPU worker failed")


def serve(runner):
    import sys

    print(json.dumps([runner.name, runner.revision]), flush=True)
    methods = {
        "start": runner.start,
        "block": runner.block,
        "propose": runner.propose,
        "verify": runner.verify,
    }
    wire = sys.stdin.buffer
    for line in wire:
        method, args = json.loads(line)
        if method == "admit":
            shape, capacity, size, digest = args
            data = wire.read(size)
            if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("invalid draft KV payload")
            runner.admit(data, shape, capacity)
            value = digest
        else:
            value = methods[method](*args)
        print(json.dumps(value), flush=True)


def run_gpu():
    import torch
    from native_sd import model_at, prefill, forward, shapes
    from system.engine import make_prompt

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--draft-prefill-model", type=Path)
    ap.add_argument("--draft-prefill-revision")
    ap.add_argument("--remote-command", required=True)
    ap.add_argument("--remote-role", choices=["draft", "target"], required=True)
    ap.add_argument("--workloads", nargs="+", default=["C"], choices=["A", "B", "C"])
    ap.add_argument("--widths", nargs="+", type=int, default=[4])
    ap.add_argument("--rids", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--output-limit", type=int)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    class GPU:
        name = "A100"
        revision = args.revision

        def __init__(self, model):
            self.model = model_at(model, torch.device("cuda:0"))

        def start(self, ids, _capacity):
            self.cache, first, _ = prefill(self.model, ids)
            return first.item()

        @torch.inference_mode()
        def block(self, ids, pos):
            if self.cache.get_seq_length() < pos:
                raise ValueError("invalid GPU KV cursor")
            self.cache.crop(pos)
            tensor = torch.tensor([ids], device=self.model.device)
            return forward(self.model, tensor, self.cache, all_logits=True)[0].tolist()

        def pack(self):
            # Same BF16 [layer,2,KV-head,prompt,dimension] layout as the frozen P/D wire.
            layers = self.cache.to_legacy_cache()
            kv = torch.stack([torch.stack((k[0], v[0])) for k, v in layers]).contiguous()
            if kv.dtype != torch.bfloat16:
                raise TypeError("expected BF16 draft KV")
            return list(kv.shape), kv.view(torch.uint16).cpu().numpy().tobytes()

        def propose(self, *args):
            return propose(self, *args)

    gpu = GPU(args.model)
    remote = Remote(args.remote_command)
    try:
        target, draft = (remote, gpu) if args.remote_role == "target" else (gpu, remote)
        if args.draft_prefill_model:
            if args.remote_role != "draft" or args.draft_prefill_revision != remote.revision:
                raise ValueError("draft prefill and remote draft must share a checkpoint")
            remote.prefill_source = GPU(args.draft_prefill_model)
            remote.prefill_device = "A100"
        with args.out.open("x") as output:

            def emit(row):
                output.write(json.dumps(row) + "\n")
                output.flush()

            requests(
                args,
                target,
                draft,
                {w: shapes(w) for w in args.workloads},
                lambda w, n, seed: make_prompt(n, seed),
                lambda n: (n + 127) // 128 * 128,
                emit,
                split=not args.draft_prefill_model,
            )
    finally:
        remote.close()


if __name__ == "__main__":
    run_gpu()
