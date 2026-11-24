"""Open-loop four-chip SD/SSD serving on measured batch-one workers, with per-request KV."""

import argparse
import asyncio
import copy
import gzip
import json
from contextlib import AsyncExitStack
from pathlib import Path
from time import perf_counter

from native_cross import timed
from score import presets
from spec_replay import arrival_trace
from ssd import predict_outcome


class TPUWorker:
    """Requests share a chip's model weights and own independent mutable cache state."""

    def __init__(self, runner):
        self.runner = runner
        self.requests = {}
        self.checkpoints = {}

    def request(self, rid):
        if rid not in self.requests:
            self.requests[rid] = copy.copy(self.runner)
        return self.requests[rid]

    def start(self, rid, prompt, capacity):
        return self.request(rid).start(prompt, capacity)

    def verify(self, rid, tokens, pos):
        return self.request(rid).verify(tokens, pos)

    def propose(self, rid, *args):
        return self.request(rid).propose(*args)

    def forecast(self, rid, old_pos, width, *args):
        import jax
        from exact_tpu import device_i32, save_suffix

        if rid in self.checkpoints:
            raise RuntimeError("unresolved speculative branch")
        ctx = self.request(rid)
        start = device_i32(old_pos, ctx.chip)
        window = jax.block_until_ready(save_suffix(ctx.cache, start, width + 1))
        self.checkpoints[rid] = start, window
        return ctx.propose(*args)

    def resolve(self, rid, hit):
        import jax
        from exact_tpu import restore_suffix

        start, saved = self.checkpoints.pop(rid)
        if not hit:
            ctx = self.request(rid)
            ctx.cache = jax.block_until_ready(restore_suffix(ctx.cache, saved, start))

    def evict(self, rid):
        self.requests.pop(rid, None)
        self.checkpoints.pop(rid, None)


class TPURoles:
    def __init__(self, args, cap):
        from four_chip import workers

        target_p, v, dp, d, self.transfer = workers(args, cap)
        self.p, self.p2, self.dp, self.d, self.v = map(TPUWorker, (*target_p, dp, d, v))

    def bind(self, layout, slots):
        if slots != "TTTT":
            raise ValueError("local fabric requires four TPU slots")
        return [self.p, self.p2 if layout == "direct" else self.dp, self.d, self.v]

    def handoff(self, src, dst, rid, isl, cap):
        return self.transfer(src.request(rid), dst.request(rid), isl, cap)


class Stages:
    """FIFO per chip; a KV handoff reserves both physical endpoints until admission."""

    def __init__(self, roles, n):
        self.roles = roles
        self.buffers = [asyncio.Lock() for _ in roles]
        self.turns = [asyncio.Event() for _ in range(n + 1)]
        self.turns[0].set()
        self.bulk = asyncio.Lock()
        self.locks = [asyncio.Lock() for _ in roles]

    async def call(self, indices, fn, *args, before=None):
        async with AsyncExitStack() as stack:
            for i in sorted(indices):
                await stack.enter_async_context(self.locks[i])
            if before and before.done():
                return None, 0.0, perf_counter()
            result, ms = await asyncio.to_thread(timed, fn, *args)
            return result, ms, perf_counter()


async def serve_one(fabric, stages, layout, mode, reference, due, origin, capacity):
    rid, prompt, golden = (
        reference["rid"],
        reference["prompt_ids"],
        reference["token_ids"],
    )
    isl, osl = len(prompt), len(golden)
    await asyncio.sleep(max(0, origin + due / 1000 - perf_counter()))
    admitted = perf_counter()
    p = rid % 2 if layout == "direct" else 0
    dp = 2 if layout == "direct" else 1
    roles = stages.roles
    turn = stages.turns[rid]

    async def stage(i, op, *args, before=None):
        return await stages.call([i], getattr(roles[i], op), rid, *args, before=before)

    async def transfer(src, dst):
        async with stages.bulk:
            value, elapsed, _ = await stages.call(
                [src, dst], fabric.handoff, roles[src], roles[dst], rid, isl, capacity
            )
        await stage(src, "evict")
        return value, elapsed

    async def prepare(src, dst):
        # A dedicated P stage owns one pending KV until the pinned decode lane admits it.
        async with stages.buffers[src]:
            if src == dst:
                await turn.wait()
            first, pf_ms, first_at = await stage(src, "start", prompt, capacity)
            await turn.wait()
            size, wire_ms = (0, 0.0) if src == dst else await transfer(src, dst)
            return first, pf_ms, first_at, size, wire_ms

    target, draft = await asyncio.gather(prepare(p, 3), prepare(dp, 2))
    first, target_prefill_ms, first_at, target_size, target_wire_ms = target
    decode_at = perf_counter()
    output, catchup, saved = [first], None, None
    accepted_total = proposed_total = forecasts = hits = 0
    while len(output) < osl:
        remaining = osl - len(output)
        width = min(4, remaining - 1)
        pos = isl + len(output) - 1
        if saved is None:
            cand = (
                (await stage(2, "propose", output[-1], pos, width, catchup))[0]
                if width
                else []
            )
        else:
            cand, saved = saved, None
        decision = asyncio.create_task(stage(3, "verify", [output[-1]] + cand, pos))
        tentative = None
        if mode == "ssd" and remaining > 10:
            predicted, _ = predict_outcome(prompt + output, cand)
            if predicted is not None:
                count, bonus = predicted
                tentative = asyncio.create_task(
                    stage(
                        2,
                        "forecast",
                        pos,
                        width,
                        bonus,
                        pos + count + 1,
                        4,
                        cand[-1] if count == width else None,
                        before=decision,
                    )
                )
        verified, _, released = await decision
        count = len(verified) - 1
        if verified[:count] != cand[:count] or (
            count < width and verified[-1] == cand[count]
        ):
            raise RuntimeError("invalid target verification decision")
        output.extend(verified)
        proposed_total += width
        accepted_total += count
        if tentative is not None:
            branch, _, _ = await tentative
            if branch is not None:
                hit = (count, verified[-1]) == predicted
                forecasts += 1
                hits += int(hit)
                await stage(2, "resolve", hit)
                if hit:
                    saved = branch
        catchup = cand[-1] if width and count == width else None
    await asyncio.gather(stage(2, "evict"), stage(3, "evict"))
    stages.turns[rid + 1].set()
    first_ms, last_ms = (first_at - origin) * 1000, (released - origin) * 1000
    diff = next((i for i, (a, b) in enumerate(zip(output, golden)) if a != b), None)
    if len(output) != osl:
        raise RuntimeError("incomplete output")
    return dict(
        run_kind="physical-serving",
        workload=reference["workload"],
        architecture=layout,
        mode=mode,
        rid=rid,
        seed=reference["seed"],
        isl=isl,
        osl=osl,
        scheduler="fcfs-pinned-batch1-one-prefill-buffer",
        role_chip_ids=[p, dp, 2, 3],
        target_revision=reference["target_revision"],
        batch_size=1,
        decode_start_ms=(decode_at - origin) * 1000,
        due_ms=due,
        admitted_ms=(admitted - origin) * 1000,
        first_ms=first_ms,
        last_ms=last_ms,
        ttft_ms=first_ms - due,
        tpot_ms=(last_ms - first_ms) / (osl - 1),
        token_ids=output,
        matches_reference=diff is None,
        first_difference=diff,
        target_prefill_ms=target_prefill_ms,
        target_kv_bytes=target_size,
        target_kv_ms=target_wire_ms,
        draft_prefill_ms=draft[1],
        draft_kv_bytes=draft[3],
        draft_kv_ms=draft[4],
        proposed=proposed_total,
        accepted=accepted_total,
        forecasts=forecasts,
        hits=hits,
    )


def warm(fabric, roles, layout, prompt, cap):
    rid, isl = -1, len(prompt)
    p0, p1, d, v = roles
    for p in [p0, p1] if layout == "direct" else [p0]:
        first = p.start(rid, prompt, cap)
        for n in range(1, 6):
            fabric.handoff(p, v, rid, isl, cap)
            v.verify(rid, [first] * n, isl)
        p.evict(rid)
    dp = d if layout == "direct" else p1
    dp.start(rid, prompt, cap)
    if dp is not d:
        fabric.handoff(dp, d, rid, isl, cap)
    d.propose(rid, first, isl, 4, None)
    d.forecast(rid, isl, 4, first, isl + 1, 4, None)
    d.resolve(rid, False)
    for role in roles:
        role.evict(rid)


async def trace(fabric, roles, layout, mode, slots, refs, params, cap, out):
    stages = Stages(roles, len(refs))
    origin = perf_counter()
    due = arrival_trace(dict(params, n=len(refs)))
    pending = [
        asyncio.create_task(serve_one(fabric, stages, layout, mode, r, at, origin, cap))
        for r, at in zip(refs, due, strict=True)
    ]
    for future in asyncio.as_completed(pending):
        row = await future
        print(
            json.dumps(
                dict(slots=slots, trace_n=len(refs), **row), separators=(",", ":")
            ),
            file=out,
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hardware", choices=["v6e"], default="v6e")
    p.add_argument("--slots", choices=["TTTT"], default="TTTT")
    p.add_argument("--workloads", nargs="+", choices=list("ABC"), default=list("CBA"))
    p.add_argument(
        "--layouts",
        nargs="+",
        choices=["direct", "split-draft"],
        default=["direct", "split-draft"],
    )
    p.add_argument("--modes", nargs="+", choices=["sd", "ssd"], default=["sd", "ssd"])
    p.add_argument("--requests", type=int, default=10)
    p.add_argument(
        "--references",
        type=Path,
        default=Path(__file__).with_name("exact-native.jsonl.gz"),
    )
    for name in ("target", "draft", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.requests <= 10:
        p.error("the frozen archive contains the first ten request IDs")
    with gzip.open(args.references, "rt") as f:
        controls = {
            (r["workload"], r["rid"]): r
            for line in f
            if (r := json.loads(line)).get("mode") == "ar"
            and r.get("target_device") == "v6e"
            and r.get("argmax") == "device"
        }
    configs = presets()
    capacities = {
        w: 128 * ((configs[w]["isl"] + configs[w]["osl"] + 127) // 128)
        for w in args.workloads
    }
    fabric = TPURoles(args, max(capacities.values()))
    chips = [worker.runner.chip for worker in (fabric.p, fabric.p2, fabric.d, fabric.v)]
    print(
        json.dumps(
            dict(
                target_revision=fabric.v.runner.revision,
                draft_revision=fabric.d.runner.revision,
                chips=[
                    dict(
                        id=c.id,
                        kind=c.device_kind,
                        process=c.process_index,
                        coords=getattr(c, "coords", None),
                    )
                    for c in chips
                ],
            )
        ),
        flush=True,
    )
    with args.out.open("x", buffering=1) as out:
        for w in args.workloads:
            refs = [controls[w, rid] for rid in range(args.requests)]
            cap = capacities[w]
            if any(
                len(r["prompt_ids"]) != configs[w]["isl"]
                or len(r["token_ids"]) != configs[w]["osl"]
                for r in refs
            ):
                raise ValueError("frozen reference disagrees with Jan's workload shape")
            for layout in args.layouts:
                roles = fabric.bind(layout, args.slots)
                warm(fabric, roles, layout, refs[0]["prompt_ids"], cap)
                for mode in args.modes:
                    print(f"{w} {layout} {mode} start", flush=True)
                    asyncio.run(
                        trace(
                            fabric,
                            roles,
                            layout,
                            mode,
                            args.slots,
                            refs,
                            configs[w],
                            cap,
                            out,
                        )
                    )
                    print(f"{w} {layout} {mode} complete", flush=True)


if __name__ == "__main__":
    main()
