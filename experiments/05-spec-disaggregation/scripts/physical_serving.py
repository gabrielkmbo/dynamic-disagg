"""Open-loop four-chip SD/SSD serving on measured batch-one workers, with per-request KV."""

import argparse
import asyncio
import copy
import gzip
import json
from collections import defaultdict
from math import prod
from contextlib import AsyncExitStack
from pathlib import Path
from time import perf_counter, perf_counter_ns, time_ns

from experiment_paths import RUNS
from light_predictor import PredictionGate, add_options, configure
from native_cross import timed
from score import presets
from spec_replay import arrival_trace
from ssd import predict_outcome


class LocalWorker:
    def __init__(self, runner):
        self.runner = runner

    def admission(self, rid):
        return self.request(rid)

    def start(self, rid, prompt, capacity):
        return self.admission(rid).start(prompt, capacity)

    def verify(self, rid, tokens, pos):
        return self.request(rid).verify(tokens, pos)

    def propose(self, rid, *args):
        return self.request(rid).propose(*args)


class TPUWorker(LocalWorker):
    """Requests share a chip's model weights and own independent mutable cache state."""

    def __init__(self, runner):
        super().__init__(runner)
        self.requests = {}
        self.checkpoints = {}

    def request(self, rid):
        if rid not in self.requests:
            self.requests[rid] = copy.copy(self.runner)
        return self.requests[rid]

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


class GPUWorker(LocalWorker):
    """The prefill buffer and pinned decode lane each own one captured GPU slot."""

    def __init__(self, runner):
        super().__init__(runner)
        self.owner = None

    def admission(self, rid):
        if self.owner is None:
            self.owner = rid
            self.runner.saved = None
        return self.request(rid)

    def request(self, rid):
        if self.owner != rid:
            raise RuntimeError(f"GPU slot held by request {self.owner}, received {rid}")
        return self.runner

    def forecast(self, rid, *args):
        proposals, _ = self.request(rid).call("forecast", *args)
        return proposals

    def resolve(self, rid, hit):
        self.request(rid).call("resolve", hit)

    def export_kv(self, rid, isl):
        import torch
        from four_chip import gpu_pack

        source = self.request(rid)
        wire = gpu_pack(source, isl)
        words = wire.view(torch.uint16).cpu().numpy()
        return source.last, list(wire.shape), words.astype("<u2", copy=False).tobytes()

    def import_kv(self, rid, first, shape, payload, capacity):
        import numpy as np
        import torch
        from four_chip import gpu_admit, validate_gpu_wire

        validate_gpu_wire(self.runner, shape, capacity)
        if len(payload) != 2 * prod(shape):
            raise ValueError("wire length differs from BF16 KV shape")
        words = np.frombuffer(payload, dtype="<u2").astype(np.uint16, copy=True)
        wire = torch.from_numpy(words).view(torch.bfloat16).reshape(shape)
        gpu_admit(self.admission(rid), wire, first, capacity)

    def evict(self, rid):
        if self.owner is not None:
            runner = self.request(rid)
            runner.engine.batch.evict(0)
            runner.saved = None
            self.owner = None


class LocalRoles:
    def __init__(self, args, cap):
        from four_chip import workers

        target_p, v, dp, d, self.transfer = workers(args, cap)
        wrap = GPUWorker if args.hardware == "a100" else TPUWorker
        self.p, self.p2, self.dp, self.d, self.v = map(wrap, (*target_p, dp, d, v))
        self.slots = "GGGG" if args.hardware == "a100" else "TTTT"
        self.run_metadata = {"draft_revision": d.revision}

    def bind(self, layout, slots):
        if slots != self.slots:
            raise ValueError(f"local fabric requires slots {self.slots}")
        return [self.p, self.p2 if layout == "direct" else self.dp, self.d, self.v]

    def handoff(self, src, dst, rid, isl, cap):
        return self.transfer(src.request(rid), dst.admission(rid), isl, cap)

    def chip_info(self):
        runners = [w.runner for w in (self.p, self.p2, self.d, self.v)]
        if self.slots == "GGGG":
            import torch

            return [
                dict(id=r.device.index, kind=torch.cuda.get_device_name(r.device))
                for r in runners
            ]
        return [
            dict(
                id=r.chip.id,
                kind=r.chip.device_kind,
                process=r.chip.process_index,
                coords=getattr(r.chip, "coords", None),
            )
            for r in runners
        ]


class Stages:
    """FIFO per chip; a KV handoff reserves both physical endpoints until admission."""

    def __init__(self, roles, n, lanes=1):
        self.roles = roles
        self.buffers = [asyncio.Lock() for _ in roles]
        self.lanes = lanes
        self.turns = [asyncio.Event() for _ in range(n + lanes)]
        for event in self.turns[:lanes]:
            event.set()
        self.bulk = defaultdict(asyncio.Lock)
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
    draft_chip, verifier = 2, 3
    if layout == "paired":
        verifier, draft_chip = (0, 1) if rid % 2 == 0 else (3, 2)
        p, dp = verifier, draft_chip
    elif layout == "pd-1p3d":
        if mode != "ar":
            raise ValueError("all three decode chips hold target weights in 1P/3D")
        p, dp, verifier = 0, None, 1 + rid % 3
    else:
        p = rid % 2 if layout == "direct" else 0
        dp = 2 if layout == "direct" else 1
    roles = stages.roles
    turn = stages.turns[rid]
    events = [] if getattr(fabric, "profile_rounds", False) else None

    async def stage(i, op, *args, before=None):
        if events is not None:
            queued_at = perf_counter()
        result = await stages.call([i], getattr(roles[i], op), rid, *args, before=before)
        if events is not None:
            value, elapsed, end = result
            event = dict(
                slot=i, op=op, submitted_ms=(queued_at - origin) * 1000,
                end_ms=(end - origin) * 1000, service_ms=elapsed,
            )
            if op == "verify":
                event.update(start_pos=args[1], inputs=args[0], emitted=value)
            if before is not None and value is None and elapsed == 0:
                event["skipped"] = True
            events.append(event)
        return result

    async def transfer(src, dst):
        route = fabric.bulk_route(src, dst) if hasattr(fabric, "bulk_route") else None
        async with stages.bulk[route]:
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

    depth = getattr(fabric, "depth", 4)
    if mode == "ar":
        target = await prepare(p, verifier)
        draft = (None, 0.0, None, 0, 0.0)
    else:
        target, draft = await asyncio.gather(
            prepare(p, verifier), prepare(dp, draft_chip)
        )
    first, target_prefill_ms, first_at, target_size, target_wire_ms = target
    decode_at = perf_counter()
    output, catchup, saved = [first], None, None
    released = first_at
    lookup_status = dict(ready=0, late=0, busy=0)
    accepted_total = proposed_total = forecasts = hits = 0
    while len(output) < osl:
        remaining = osl - len(output)
        width = 0 if mode == "ar" else min(depth, remaining - 1)
        pos = isl + len(output) - 1
        if saved is None:
            cand = (
                (await stage(draft_chip, "propose", output[-1], pos, width, catchup))[0]
                if width
                else []
            )
        else:
            cand, saved = saved, None
        decision = asyncio.create_task(
            stage(verifier, "verify", [output[-1]] + cand, pos)
        )
        tentative = None
        if mode == "ssd" and remaining > 2 * depth + 2:
            if stages.light is None:
                predicted, _ = predict_outcome(prompt + output, cand)
            else:
                predicted, status = await stages.light.try_before(
                    decision, prompt + output, cand
                )
                lookup_status[status] += 1
            if predicted is not None:
                count, bonus = predicted
                tentative = asyncio.create_task(
                    stage(
                        draft_chip,
                        "forecast",
                        pos,
                        width,
                        bonus,
                        pos + count + 1,
                        depth,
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
                await stage(draft_chip, "resolve", hit)
                if hit:
                    saved = branch
        catchup = cand[-1] if width and count == width else None
    if mode == "ar":
        await stage(verifier, "evict")
    else:
        await asyncio.gather(stage(draft_chip, "evict"), stage(verifier, "evict"))
    stages.turns[rid + stages.lanes].set()
    first_ms, last_ms = (first_at - origin) * 1000, (released - origin) * 1000
    diff = next((i for i, (a, b) in enumerate(zip(output, golden)) if a != b), None)
    if len(output) != osl:
        raise RuntimeError("incomplete output")
    attributes = {}
    if mode == "ar" or depth != 4 or getattr(fabric, "light", None):
        attributes = dict(
            experiment="matched-serving",
            draft_depth=0 if mode == "ar" else depth,
            light_device="off" if mode != "ssd" else "legacy-cpu",
            accelerator_count=4,
        )
        if stages.light is not None:
            attributes.update(fabric.light_metadata, light_lookup_status=lookup_status)
    if events is not None:
        attributes["stage_events"] = events
        start_event = next(e for e in events if e["op"] == "start" and e["slot"] == p)
        attributes["target_prefill_queue_ms"] = start_event["end_ms"] - start_event["service_ms"] - due
        first_round = next((e for e in events if e["op"] == "verify"), None)
        if first_round and mode != "ar":
            attributes["first_verified_ms"] = first_round["end_ms"]
            attributes["output_count_at_first_verify"] = 1 + len(first_round["emitted"])
        if hasattr(fabric, "peer") and fabric.peer.timings is not None:
            calls = fabric.peer.timings.pop(rid, [])
            for call in calls:
                call["start_ms"] = (call.pop("started_ns") / 1e9 - origin) * 1000
            attributes["remote_calls"] = calls
    return dict(
        **attributes,
        run_kind="physical-serving",
        workload=reference["workload"],
        architecture=layout,
        mode=mode,
        rid=rid,
        seed=reference["seed"],
        isl=isl,
        osl=osl,
        scheduler={
            "paired": "round-robin-two-target-draft-pairs",
            "pd-1p3d": "one-target-prefill-three-pinned-decode",
        }.get(layout, "fcfs-pinned-batch1-one-prefill-buffer"),
        role_chip_ids=[p, None, None, verifier]
        if mode == "ar"
        else [p, dp, draft_chip, verifier],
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


def placement_key(row):
    p, _, _, v = row["role_chip_ids"]
    return row["slots"][p], row["slots"][v], row["workload"], row["rid"]


def placement_check(controls, row, required=False):
    """Compare against width-one AR on the same target-prefill/verifier hardware."""
    key = placement_key(row)
    ids = row["token_ids"]
    if len(ids) != row["osl"]:
        raise ValueError(f"incomplete {key} output")
    signature = (row["target_revision"], row["seed"], row["isl"], row["osl"])
    if row["mode"] == "ar":
        if row["proposed"] or row["draft_kv_bytes"]:
            raise ValueError(f"speculative work in AR control {key}")
        ref = (signature, ids, row["matches_reference"])
        if controls.setdefault(key, ref) != ref:
            raise ValueError(f"conflicting AR controls for {key}")
    if key not in controls:
        if required:
            raise ValueError(f"missing placement AR control for {key}")
        return {}
    expected_signature, expected, native = controls[key]
    if signature != expected_signature or len(expected) != len(ids):
        raise ValueError(f"AR prompt, revision or output length differs for {key}")
    first = next(
        (i for i, (x, y) in enumerate(zip(ids, expected, strict=True)) if x != y), None
    )
    return dict(
        target_prefill_hardware=key[0],
        verifier_hardware=key[1],
        matches_placement_ar=first is None,
        placement_ar_first_difference=first,
        placement_ar_matches_native=native,
    )


def load_placement_controls(paths):
    controls = {}
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("run_kind") == "physical-serving" and row["mode"] == "ar":
                    placement_check(controls, row)
    return controls


def warm(fabric, roles, layout, prompt, cap):
    rid, isl = -1, len(prompt)
    depth = getattr(fabric, "depth", 4)
    p0, p1, d, v = roles
    if layout == "pd-1p3d":
        first = p0.start(rid, prompt, cap)
        for verifier in roles[1:]:
            fabric.handoff(p0, verifier, rid, isl, cap)
            verifier.verify(rid, [first], isl)
            verifier.evict(rid)
        p0.evict(rid)
        return
    if layout == "paired":
        for target, drafter in ((p0, p1), (v, d)):
            for n in range(1, 2 if getattr(fabric, "ar_only", False) else depth + 2):
                first = target.start(rid, prompt, cap)
                target.verify(rid, [first] * n, isl)
                target.evict(rid)
            if not getattr(fabric, "ar_only", False):
                drafter.start(rid, prompt, cap)
                drafter.propose(rid, first, isl, depth, None)
                drafter.forecast(rid, isl, depth, first, isl + 1, depth, None)
                drafter.resolve(rid, False)
                drafter.evict(rid)
        return
    for p in [p0, p1] if layout == "direct" else [p0]:
        first = p.start(rid, prompt, cap)
        for n in range(1, 2 if getattr(fabric, "ar_only", False) else depth + 2):
            fabric.handoff(p, v, rid, isl, cap)
            v.verify(rid, [first] * n, isl)
        p.evict(rid)
    if getattr(fabric, "ar_only", False):
        v.evict(rid)
        return
    dp = d if layout == "direct" else p1
    dp.start(rid, prompt, cap)
    if dp is not d:
        fabric.handoff(dp, d, rid, isl, cap)
    d.propose(rid, first, isl, depth, None)
    d.forecast(rid, isl, depth, first, isl + 1, depth, None)
    d.resolve(rid, False)
    for role in roles:
        role.evict(rid)


async def trace(fabric, roles, layout, mode, slots, refs, params, cap, out, *, due_ms=None):
    stages = Stages(roles, len(refs), lanes={"paired": 2, "pd-1p3d": 3}.get(layout, 1))
    lookup = getattr(fabric, "light", None)
    stages.light = PredictionGate(lookup) if lookup and mode == "ssd" else None
    trace_clock = {}
    if getattr(fabric, "profile_rounds", False):
        before, utc, after = perf_counter_ns(), time_ns(), perf_counter_ns()
        origin = ((before + after) / 2) / 1e9
        trace_clock = dict(trace_origin_utc_ns=utc, clock_bracket_ns=after - before)
    else:
        origin = perf_counter()
    due = arrival_trace(dict(params, n=len(refs))) if due_ms is None else due_ms
    pending = [
        asyncio.create_task(serve_one(fabric, stages, layout, mode, r, at, origin, cap))
        for r, at in zip(refs, due, strict=True)
    ]
    try:
        for future in asyncio.as_completed(pending):
            row = await future
            if hasattr(fabric, "bulk_metrics"):
                row.update(fabric.bulk_metrics(row["rid"]))
            if hasattr(fabric, "drafter_metrics"):
                row.update(fabric.drafter_metrics(row["rid"]))
            if hasattr(fabric, "placement_controls"):
                row.update(
                    placement_check(
                        fabric.placement_controls,
                        dict(row, slots=slots),
                        fabric.require_placement,
                    )
                )
            print(
                json.dumps(
                    {
                        **getattr(fabric, "run_metadata", {}),
                        **trace_clock,
                        "slots": slots,
                        "trace_n": len(refs),
                        **row,
                    },
                    separators=(",", ":"),
                ),
                file=out,
                flush=True,
            )
    finally:
        for task in pending:
            if not task.done():
                task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        if stages.light is not None:
            await stages.light.finish()


def controls_for_hardware(path, hardware):
    from system.engine import make_prompt

    controls = {}
    with gzip.open(path, "rt") as src:
        for line in src:
            row = json.loads(line)
            if row.get("mode") != "ar" or row.get("target_device") != hardware:
                continue
            if hardware == "v6e" and row.get("argmax") != "device":
                continue
            if (
                hardware == "a100"
                and row.get("target_verifier") != "frozen-flash2-step"
            ):
                continue
            if row["seed"] != 1234 + row["rid"]:
                raise ValueError("frozen control differs from Jan's request seed")
            if "prompt_ids" not in row:
                row["prompt_ids"] = make_prompt(row["isl"], row["seed"])
            key = row["workload"], row["rid"]
            if key in controls:
                raise ValueError(f"duplicate frozen control for {key}")
            controls[key] = row
    return controls


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hardware", choices=["v6e", "a100"], default="v6e")
    p.add_argument("--slots", choices=["TTTT", "GGGG"])
    p.add_argument("--workloads", nargs="+", choices=list("ABC"), default=list("CBA"))
    p.add_argument(
        "--layouts",
        nargs="+",
        choices=["direct", "split-draft", "paired"],
        default=["direct", "split-draft"],
    )
    p.add_argument(
        "--modes", nargs="+", choices=["ar", "sd", "ssd"], default=["sd", "ssd"]
    )
    p.add_argument("--requests", type=int, default=10)
    p.add_argument(
        "--references",
        type=Path,
        default=RUNS / "token-audits/exact-native.jsonl.gz",
    )
    for name in ("target", "draft", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    add_options(p)
    args = p.parse_args()
    if not 1 <= args.requests <= 10:
        p.error("the frozen archive contains the first ten request IDs")
    slots = "GGGG" if args.hardware == "a100" else "TTTT"
    if args.slots and args.slots != slots:
        p.error(f"--hardware {args.hardware} requires --slots {slots}")
    args.slots = slots
    controls = controls_for_hardware(args.references, args.hardware)
    configs = presets()
    capacities = {
        w: 128 * ((configs[w]["isl"] + configs[w]["osl"] + 127) // 128)
        for w in args.workloads
    }
    fabric = LocalRoles(args, max(capacities.values()))
    print(
        json.dumps(
            dict(
                target_revision=fabric.v.runner.revision,
                draft_revision=fabric.d.runner.revision,
                chips=fabric.chip_info(),
            )
        ),
        flush=True,
    )
    fabric.placement_controls = load_placement_controls(args.placement_ar)
    fabric.require_placement = bool(args.placement_ar)
    local_hw = "gpu" if slots == "GGGG" else "tpu"
    with (
        configure(fabric, args, max(capacities.values()), local_hw),
        args.out.open("x", buffering=1) as out,
    ):
        for w in args.workloads:
            refs = [controls[w, rid] for rid in range(args.requests)]
            cap = capacities[w]
            if any(
                r["target_revision"] != fabric.v.runner.revision
                or len(r["prompt_ids"]) != configs[w]["isl"]
                or len(r["token_ids"]) != configs[w]["osl"]
                for r in refs
            ):
                raise ValueError(
                    "frozen reference differs from the target revision or workload shape"
                )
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
