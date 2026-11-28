"""Native exact greedy/SD/SSD measurement on isolated TPU target and draft chips."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from experiment_paths import RUNS
from native_tpu import Runner, append, frozen
from native_sd import shapes
from native_cross import speculative, timed
from system.engine import make_prompt


def device_i32(value, chip):
    return jax.device_put(np.asarray(value, np.int32), chip)


def oracle(target, prompt, length, capacity, device_argmax=True):
    begin = perf_counter()
    first, prefill = timed(target.start, prompt, capacity)
    first_at = perf_counter()
    tokens = [first]
    for i in range(length - 1):
        logits, target.cache = frozen.decode(
            target.model,
            device_i32(tokens[-1:], target.chip),
            [len(prompt) + i],
            target.cache,
        )
        token = (
            np.asarray(logits.argmax(-1)).item()
            if device_argmax
            else np.asarray(logits).argmax()
        )
        tokens.append(int(token))
    return dict(
        token_ids=tokens,
        ttft_ms=(first_at - begin) * 1000,
        tpot_ms=(perf_counter() - first_at) * 1000 / (length - 1),
        target_prefill_ms=prefill,
        draft_prefill_ms=0.0,
        rounds=[],
    )


@partial(jax.jit, static_argnums=(2,))
def save_suffix(cache, start, size):
    return tuple(jax.lax.dynamic_slice_in_dim(t, start, size, axis=-2) for t in cache)


@partial(jax.jit, donate_argnums=(0,))
def restore_suffix(cache, saved, start):
    return tuple(
        jax.lax.dynamic_update_slice_in_dim(t, old, start, axis=-2)
        for t, old in zip(cache, saved)
    )


def worker(draft):
    """A private tentative draft can overwrite only the saved window of the old proposal."""
    pending = None
    print(json.dumps(draft.revision), flush=True)
    for line in sys.stdin:
        cmd, args = json.loads(line)
        if cmd == "start":
            pending = None
            result = timed(draft.start, *args)
        elif cmd == "propose":
            result = timed(draft.propose, *args)
        elif cmd == "forecast":
            old_pos, width, previous, pos, next_width, catchup = args
            if pending is not None:
                raise ValueError("unresolved draft branch")
            start = device_i32(old_pos, draft.chip)
            checkpoint = jax.block_until_ready(
                save_suffix(draft.cache, start, width + 1)
            )
            pending = (start, checkpoint)
            result = timed(draft.propose, previous, pos, next_width, catchup)
        elif cmd == "resolve":
            if pending is None:
                raise ValueError("no draft branch")
            if not args[0]:
                start, checkpoint = pending
                draft.cache = jax.block_until_ready(
                    restore_suffix(draft.cache, checkpoint, start)
                )
            pending = None
            result = None
        else:
            raise ValueError(cmd)
        print(json.dumps(result), flush=True)


class DraftWorker:
    def __init__(self, args):
        chip = args.draft_chip
        if str(chip) == os.environ.get("TPU_VISIBLE_CHIPS"):
            raise ValueError("cross-round SSD requires an independent draft chip")
        env = dict(
            os.environ,
            TPU_VISIBLE_CHIPS=str(chip),
            TPU_PROCESS_PORT=str(8900 + chip),
            TPU_PROCESS_ADDRESSES=f"localhost:{8900 + chip}",
        )
        self.pipe = subprocess.Popen(
            [
                sys.executable,
                "-u",
                __file__,
                "--mode",
                "draft-worker",
                "--model",
                str(args.draft),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self.revision = self.read()

    def read(self):
        line = self.pipe.stdout.readline()
        if not line:
            raise RuntimeError(f"draft process exited ({self.pipe.poll()})")
        return json.loads(line)

    def call(self, name, *args):
        print(json.dumps((name, args)), file=self.pipe.stdin, flush=True)
        return self.read()

    def close(self):
        self.pipe.stdin.close()
        if self.pipe.wait():
            raise RuntimeError("draft worker failed")


def pairs(target, args, emit):
    width = 4
    draft = DraftWorker(args)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            for w in args.workloads:
                isl, osl = shapes(w)
                cap = frozen.bucket(isl + osl)
                warm = make_prompt(isl, 1233)
                target.start(warm, cap)
                for n in range(1, width + 2):
                    target.verify([0] * n, isl)
                draft.call("start", warm, cap)
                draft.call("propose", 1, isl, width, None)
                draft.call("forecast", isl, width, 2, isl + 1, width, None)
                draft.call("resolve", False)
                for rid in args.rids:
                    seed = 1234 + rid
                    prompt = make_prompt(isl, seed)
                    for look in (False, True) if rid % 2 == 0 else (True, False):
                        row = speculative(
                            target, draft, prompt, osl, cap, width, look, pool
                        )
                        emit(
                            dict(
                                kind="request",
                                mode="ssd" if look else "sd",
                                workload=w,
                                rid=rid,
                                seed=seed,
                                isl=isl,
                                osl=osl,
                                draft_width=width,
                                target_device="v6e",
                                draft_device="v6e",
                                physical_target_chip=os.environ.get(
                                    "TPU_VISIBLE_CHIPS"
                                ),
                                physical_draft_chip=args.draft_chip,
                                target_revision=target.revision,
                                draft_revision=draft.revision,
                                prompt_ids=prompt,
                                **row,
                            )
                        )
    finally:
        draft.close()


def diagnose(target, args, emit):
    """Replay the first divergent round on the original and the frozen prefix KV."""
    with gzip.open(args.archive, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    sources = {"request-chip0.jsonl", "request-chip1.jsonl", "held-BC.jsonl"}
    old = [r for r in rows if r.get("source") in sources and r.get("kind") == "request"]
    reference = {(r["workload"], r["rid"]): r for r in old if r["draft_width"] == 0}
    for r in old:
        w, rid = r["workload"], r["rid"]
        if (
            r["draft_width"] != 4
            or r["matches_reference"]
            or w not in args.workloads
            or rid not in args.rids
        ):
            continue
        idx, isl = r["first_difference"], r["isl"]
        golden = reference[w, rid]["token_ids"]
        prompt = make_prompt(isl, r["seed"])
        # The historical driver allocated an extra bucket for untrimmed tail proposals.
        cap = frozen.bucket(isl + r["osl"] + r["draft_width"] + 1)
        first = target.start(prompt, cap)
        assert first == golden[0] == r["token_ids"][0]
        canonical = target.cache
        target.start(prompt, cap)
        legacy = target.cache
        cursor = 1
        for rnd in r["rounds"]:
            pos = isl + cursor - 1
            seq = [r["token_ids"][cursor - 1]] + rnd["proposed_token_ids"]
            ids = device_i32(seq, target.chip)
            start = device_i32(pos, target.chip)
            if cursor + rnd["emitted"] <= idx:
                _, legacy = append(target.model, ids, start, legacy)
                for j in range(rnd["emitted"]):
                    tok = device_i32([golden[cursor + j - 1]], target.chip)
                    _, canonical = frozen.decode(
                        target.model, tok, [pos + j], canonical
                    )
                cursor += rnd["emitted"]
                continue
            j = idx - cursor

            def copy(cache):
                return tuple(jnp.array(t, copy=True) for t in cache)

            def full(cache):
                logits, _ = append(
                    target.model, ids, start, copy(cache), return_logits=True
                )
                return np.asarray(logits[j], dtype=np.float32)

            def singleton(cache, historical):
                cache = copy(cache)
                for step, token in enumerate(seq[: j + 1]):
                    x = device_i32([token], target.chip)
                    if historical:
                        logits, cache = append(
                            target.model,
                            x,
                            device_i32(pos + step, target.chip),
                            cache,
                            return_logits=True,
                        )
                    else:
                        logits, cache = frozen.decode(
                            target.model, x, [pos + step], cache
                        )
                return np.asarray(logits[0], dtype=np.float32)

            scores = {
                "legacy_block_legacy_kv": full(legacy),
                "legacy_block_frozen_kv": full(canonical),
                "legacy_width1_legacy_kv": singleton(legacy, True),
                "frozen_decode_legacy_kv": singleton(legacy, False),
                "frozen_decode_frozen_kv": singleton(canonical, False),
            }
            wanted, got = golden[idx], r["token_ids"][idx]

            def top(logits):
                best = np.argsort(-logits, kind="stable")[:3]
                return dict(
                    top_ids=best.tolist(),
                    top_scores=logits[best].tolist(),
                    frozen_score=float(logits[wanted]),
                    legacy_score=float(logits[got]),
                )

            evidence = {k: top(v) for k, v in scores.items()}
            emit(
                dict(
                    workload=w,
                    rid=rid,
                    seed=r["seed"],
                    index=idx,
                    input_of_round=seq,
                    round_pos=pos,
                    row_in_round=j,
                    historical_capacity=cap,
                    archived_frozen=wanted,
                    archived_block=got,
                    reproduced=int(scores["legacy_block_legacy_kv"].argmax()) == got,
                    legacy_width0_matches_canonical=int(
                        scores["frozen_decode_frozen_kv"].argmax()
                    )
                    == wanted,
                    logits=evidence,
                )
            )
            break


def entry():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--draft", type=Path)
    ap.add_argument(
        "--archive", type=Path, default=RUNS / "verification/native.jsonl.gz"
    )
    ap.add_argument(
        "--host-argmax",
        action="store_true",
        help="Use the historical CPU argmax timing control",
    )
    ap.add_argument("--draft-chip", type=int)
    ap.add_argument(
        "--mode", choices=("ar", "pair", "draft-worker", "diagnose"), required=True
    )
    ap.add_argument("--rids", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--workloads", nargs="+", choices=list("ABC"), default=list("ABC"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.mode != "draft-worker" and args.out is None:
        ap.error("--out is required for benchmark records")
    if args.mode == "pair":
        if args.draft is None or args.draft_chip is None:
            ap.error("--mode pair requires --draft and --draft-chip")
        visible = os.environ.get("TPU_VISIBLE_CHIPS", "")
        if not visible.isdigit() or int(visible) == args.draft_chip:
            ap.error(
                "set TPU_VISIBLE_CHIPS to one target chip distinct from --draft-chip"
            )
    target = Runner(args.model, jax.devices("tpu")[0])
    if args.mode == "draft-worker":
        return worker(target)
    with args.out.open("x", buffering=1) as stream:

        def emit(record):
            print(json.dumps(record, separators=(",", ":")), file=stream)

        if args.mode == "diagnose":
            return diagnose(target, args, emit)
        if args.mode == "pair":
            return pairs(target, args, emit)
        for w in args.workloads:
            isl, osl = shapes(w)
            cap = frozen.bucket(isl + osl)  # identical to the frozen request allocation
            warm = make_prompt(isl, 1233)
            oracle(target, warm, 2, cap, not args.host_argmax)
            for rid in args.rids:
                seed = 1234 + rid
                prompt = make_prompt(isl, seed)
                row = oracle(target, prompt, osl, cap, not args.host_argmax)
                emit(
                    dict(
                        kind="request",
                        mode="ar",
                        argmax="host" if args.host_argmax else "device",
                        workload=w,
                        rid=rid,
                        seed=seed,
                        isl=isl,
                        osl=osl,
                        draft_width=0,
                        target_device="v6e",
                        draft_device=None,
                        target_revision=target.revision,
                        prompt_ids=prompt,
                        **row,
                    )
                )


if __name__ == "__main__":
    entry()
