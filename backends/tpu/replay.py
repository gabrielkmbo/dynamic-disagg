"""Same replay and frozen weights on four independent v6e replicas."""

import argparse
import hashlib
import json
import math
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import engine


class Cohort(NamedTuple):
    ids: np.ndarray
    prompt: int
    output: int
    offset: float


PLACEMENTS = {"4-colocated": 4, "1P3D": 1, "2P2D": 2, "3P1D": 3}


def placement(i, output, arm):
    """Assign round-robin replicas. Single-output jobs finish on prefill."""
    count = PLACEMENTS[arm]
    src = i % count
    if count == 4 or output == 1:
        return src, src
    return src, count + i % (4 - count)


def workload(a):
    if a.trace is None:
        rng = np.random.default_rng(20261117)
        ids = rng.integers(
            1, 12000, (a.batches, a.batch, engine.bucket(a.prompt)), dtype=np.int32
        )
        return [
            Cohort(batch, a.prompt, a.output, i * a.interval)
            for i, batch in enumerate(ids)
        ], {}

    from constants import MAX_SEQ_LEN, VOCAB_SIZE
    from scripts.run_experiment import load_trace, prepare_trace

    rows, offsets = prepare_trace(
        load_trace(str(a.trace)), a.n_requests, [] if a.rate is None else [a.rate]
    )
    if offsets is None:
        rng = random.Random(a.seed)
        offsets = np.cumsum([rng.expovariate(a.rate) for _ in rows]).tolist()
    jobs = []
    for i, (row, offset) in enumerate(zip(rows, offsets)):
        length, output = row["prompt_len"], row["output_len"]
        if (
            type(length) is not int
            or type(output) is not int
            or min(length, output) < 1
            or length + output > MAX_SEQ_LEN
        ):
            raise ValueError(f"invalid token lengths in trace row {i}")
        # CPU torch.randint on this vocabulary draws one MT19937 word per ID.
        words = np.random.RandomState((a.seed + i) % 2**32).randint(
            0, 2**32, size=length, dtype=np.uint32
        )
        ids = np.zeros((1, engine.bucket(length)), dtype=np.int32)
        ids[0, :length] = 10 + words % (VOCAB_SIZE - 20)
        jobs.append(Cohort(ids, length, output, offset))
    digest = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return jobs, dict(
        trace=str(a.trace),
        trace_sha256=digest,
        seed=a.seed,
        rate=a.rate,
        arrivals="recorded" if a.rate is None else "poisson",
    )


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.jan_workload import add_trace_arguments, apply_workload, workload_metadata

    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--prompt", type=int, default=722)
    p.add_argument("--output", type=int, default=185)
    p.add_argument("--batches", type=int, default=9)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument(
        "--placements",
        nargs="+",
        choices=PLACEMENTS,
        default=["4-colocated", "1P3D"],
        help="four-chip placements to replay on the same inputs",
    )
    p.add_argument(
        "--interval",
        type=float,
        default=0.95,
        help="seconds between arrivals of fixed cohorts",
    )
    p.add_argument("--ttft-slo", type=float)
    p.add_argument("--tpot-slo", type=float)
    add_trace_arguments(p)
    p.add_argument("--rate", type=float, help="Poisson requests/s for an untimed trace")
    p.add_argument(
        "--seed", type=int, help="trace prompt and Poisson seed"
    )
    p.add_argument(
        "--n-requests", type=int, help="trace prefix, default as in GPU runner"
    )
    a = p.parse_args()
    apply_workload(a, default_trace=None)
    if a.ttft_slo is None:
        a.ttft_slo = 0.2034
    if a.tpot_slo is None:
        a.tpot_slo = 0.0972
    if min(a.batch, a.prompt, a.batches, a.output) < 1 or a.interval < 0:
        p.error("positive shape and nonnegative interval required")
    if a.trace and (a.prompt, a.output, a.batch, a.batches, a.interval) != (
        722,
        185,
        4,
        9,
        0.95,
    ):
        p.error(
            "trace mode uses B1 and lengths/arrivals from the trace; omit fixed-cohort options"
        )
    if (
        a.rate is not None
        and (not a.trace or not math.isfinite(a.rate) or a.rate <= 0)
        or a.n_requests is not None
        and (not a.trace or a.n_requests < 1)
    ):
        p.error("--rate and --n-requests require --trace and positive values")
    try:
        jobs, metadata = workload(a)
    except ValueError as error:
        p.error(str(error))
    metadata.update(workload_metadata(a.workload))
    metadata.update(engine.run_metadata(a.weights))
    chips = jax.devices("tpu")
    assert len(chips) == 4
    primary = engine.load_model(a.weights, chips[0])
    models = [primary] + [
        jax.block_until_ready(jax.device_put(primary, d)) for d in chips[1:]
    ]

    def produce(i, src, dst):
        job = jobs[i]
        lengths = np.full(len(job.ids), job.prompt, dtype=np.int32)
        start = time.monotonic()
        ids = jax.device_put(job.ids, chips[src])
        lens = jax.device_put(lengths, chips[src])
        logits, cache = engine.prefill(models[src], ids, lens)
        first = logits.argmax(-1).astype(jnp.int32)
        first_host = np.asarray(first)
        emitted = time.monotonic()
        if job.output == 1:
            return start, emitted, None, None, first_host
        # A device_put enqueues the inter-chip transfer. The consumer waits
        # on these arrays before using the destination cache.
        wire = tuple(
            jax.device_put(c[:, :, :, : job.prompt, :], chips[dst]) for c in cache
        )
        token = jax.device_put(first, chips[dst])
        return start, emitted, wire, token, first_host

    def consume(stage, dst, job, n):
        start, emitted, wire, token, first_host = stage
        if wire is None:
            return dict(
                start=start,
                first=emitted,
                ready=emitted,
                end=emitted,
                tokens=hashlib.sha256(first_host.tobytes()).hexdigest(),
            )
        arrived = jax.block_until_ready(wire)
        ready = time.monotonic()
        lengths = np.full(len(job.ids), job.prompt, dtype=np.int32)
        pad = engine.bucket(job.prompt + job.output) - job.prompt
        cached = tuple(
            jnp.pad(c, ((0, 0), (0, 0), (0, 0), (0, pad), (0, 0))) for c in arrived
        )
        if n == 1:
            jax.block_until_ready(cached)  # finish a warm-up of the copy/pad path
        tokens = [first_host]
        for t in range(n - 1):
            logits, cached = engine.decode(models[dst], token, lengths + t, cached)
            token = logits.argmax(-1).astype(jnp.int32)
            tokens.append(np.asarray(token))
        return dict(
            start=start,
            first=emitted,
            ready=ready,
            end=time.monotonic(),
            tokens=hashlib.sha256(np.stack(tokens).tobytes()).hexdigest(),
        )

    # Exact valid extents specialize the copy/pad. Decode compiles only once
    # per destination and capacity bucket, with no full-generation warmups.
    routes, decoders = set(), set()
    for i, job in enumerate(jobs):
        capacity = engine.bucket(job.prompt + job.output) if job.output > 1 else 0
        for arm in a.placements:
            src, dst = placement(i, job.output, arm)
            route = src, dst, job.prompt, capacity
            if route in routes:
                continue
            routes.add(route)
            key = dst, len(job.ids), capacity
            steps = 2 if capacity and key not in decoders else 1
            consume(produce(i, src, dst), dst, job, steps)
            decoders.add(key)

    def replay(arm):
        split = arm != "4-colocated"
        pools = [ThreadPoolExecutor(max_workers=1) for _ in chips]
        pending = threading.Semaphore(8)

        def producer(i, src, dst):
            pending.acquire()
            try:
                return produce(i, src, dst)
            except BaseException:
                pending.release()
                raise

        def consumer(fut, dst, job):
            stage = fut.result()
            try:
                return consume(stage, dst, job, job.output)
            finally:
                pending.release()

        futures = []
        origin = time.monotonic()
        for i, job in enumerate(jobs):
            due = origin + job.offset
            time.sleep(max(0, due - time.monotonic()))
            src, dst = placement(i, job.output, arm)
            if src != dst:
                fut = pools[src].submit(producer, i, src, dst)
                fut = pools[dst].submit(consumer, fut, dst, job)
            else:
                fut = pools[src].submit(
                    lambda i=i, src=src, job=job: consume(
                        produce(i, src, src), src, job, job.output
                    )
                )
            futures.append((due, fut))
        rows = []
        for i, (due, fut) in enumerate(futures):
            job = jobs[i]
            r = fut.result()
            rows.append(
                dict(
                    queue_s=r["start"] - due,
                    ttft_s=r["first"] - due,
                    tpot_s=(r["end"] - r["first"]) / max(1, job.output - 1),
                    first_to_kv_ready_s=r["ready"] - r["first"],
                    finish_s=r["end"] - origin,
                    token_digest=r["tokens"],
                )
            )
            if a.trace:
                rows[-1].update(
                    rid=i,
                    prompt_len=job.prompt,
                    output_len=job.output,
                    arrival_s=job.offset,
                    transferred_bytes=147456 * job.prompt
                    if split and job.output > 1
                    else 0,
                )
        for pool in pools:
            pool.shutdown()
        ttft = np.array([r["ttft_s"] for r in rows])
        tpot = np.array([r["tpot_s"] for r in rows])
        multi_token = tpot[[job.output > 1 for job in jobs]]
        result = {
            "arm": arm,
            "batch": len(jobs[0].ids),
            "cohorts": len(jobs),
            "interval_s": None if a.trace else a.interval,
            "isl": None if a.trace else a.prompt,
            "osl": None if a.trace else a.output,
            "transferred_bytes_per_cohort": (
                None
                if a.trace
                else 147456 * a.batch * a.prompt
                if split and a.output > 1
                else 0
            ),
            **metadata,
            "ttft_p90_ms": float(np.percentile(ttft, 90) * 1000),
            "tpot_p90_ms": (
                float(np.percentile(multi_token, 90) * 1000) if multi_token.size else None
            ),
            "ttft_slo": a.ttft_slo,
            "tpot_slo": a.tpot_slo,
            "joint_attainment": float(
                np.mean((ttft <= a.ttft_slo) & (tpot <= a.tpot_slo))
            ),
            "rows": rows,
        }
        print(json.dumps(result), flush=True)
        return [r["token_digest"] for r in rows]

    first = replay(a.placements[0])
    for arm in a.placements[1:]:
        if replay(arm) != first:
            raise RuntimeError("output token sequences differ between placements")


if __name__ == "__main__":
    main()
