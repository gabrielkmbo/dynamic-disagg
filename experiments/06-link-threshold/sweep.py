"""Sweep the inter-site link under workload C and record every request's timeline.

Compute comes from measured A100 profiles (inputs/pd-profiles.json.gz); only the
link changes. CPU only. See CARD.md for the claim, the prediction and the checks.

    source ~/andrew/gpu_env.sh
    CUDA_VISIBLE_DEVICES= nice -n 19 taskset -c 47 \
        python experiments/06-link-threshold/sweep.py [--pilot]
"""

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

from scripts.jan_workload import apply_workload
from sim.calc import load_workload, merge, trace_hash
from sim.link import KV_BYTES_PER_TOKEN
from system.controller import arrival_times

HERE = Path(__file__).resolve().parent
WORKLOAD, N_PREFILL, N_DECODE = "C", 2, 2
BANDWIDTHS_GBPS = [1, 2, 3, 4, 5, 10, 15, 20, 24, 26, 27, 28, 29, 30, 31, 32, 34, 36, 40, 50, 100]
LATENCIES_S = [50e-6, 16.6e-3]
SEEDS = [1234, 1235, 1236, 1237, 1238]

REQUEST_FIELDS = ["run", "rid", "arrival_t", "prefill_start_t", "first_token_t", "send_posted_t",
                  "receive_posted_t", "link_start_t", "link_end_t", "admit_t", "done_t",
                  "ttft_ms", "tpot_ms", "ok"]
RUN_FIELDS = ["run", "sharing", "bandwidth_gbps", "latency_ms", "transfer_ms", "seed",
              "offered_utilisation", "requests", "passes", "attainment_pct",
              "ttft_fails", "tpot_fails", "ttft_p90_ms", "tpot_p90_ms",
              "handoff_p50_ms", "handoff_p90_ms", "link_wait_p90_ms",
              "link_wait_first_half_ms", "link_wait_second_half_ms"]


def configurations(pilot):
    """(name, sharing, bandwidth in Gb/s or None, transfer seconds or None, latency, seed)."""
    # Known-answer checks: the zero-cost bound, the on-node link Jan's real runs used,
    # and the two transfer times that bracket the cliff in Gabe's replay (seed 1234).
    yield "check-zero", "independent", None, 0.0, 0.0, 1234
    yield "check-on-node", "independent", 674.0, None, 0.145e-3, 1234
    yield "check-gabe-91ms", "fifo", None, 91.147396e-3, 11.155e-6, 1234
    yield "check-gabe-77ms", "fifo", None, 76.702268e-3, 8.630e-6, 1234
    yield "check-injected-latency", "fifo", 30.0, None, 50e-6 + 0.100, 1234
    if pilot:
        yield "pilot", "fifo", 30.0, None, 50e-6, 1234
        return
    for sharing in ("fifo", "independent"):
        for latency in LATENCIES_S:
            for bandwidth in BANDWIDTHS_GBPS:
                for seed in SEEDS:
                    yield (f"{sharing}-{bandwidth}gbps-{latency * 1e3:g}ms-s{seed}",
                           sharing, float(bandwidth), None, latency, seed)
    for seed in SEEDS:
        yield f"zero-s{seed}", "independent", None, 0.0, 0.0, seed


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pilot", action="store_true", help="checks plus one configuration")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()

    w = argparse.Namespace(workload=WORKLOAD, trace=None, n_requests=None, seed=None, rate=None,
                           ttft_slo=None, tpot_slo=None, max_slots=None, max_p2p_channels=None)
    apply_workload(w)
    trace = load_workload(w.trace, w.n_requests)
    with gzip.open(HERE / "inputs/pd-profiles.json.gz", "rt") as f:
        profile = json.load(f)[WORKLOAD]["gpu"]
    header = profile["prefill"]["header"]
    assert header["n_requests"] == len(trace) == w.n_requests, "profile and trace differ in length"
    assert header.get("trace_sha256", trace_hash(trace)) == trace_hash(trace), "different workload"
    prefill = {rid: (seconds, pack) for rid, seconds, pack in profile["prefill"]["costs"]}
    decode = {(kind, b): s for kind, b, s in profile["decode"]["costs"]}
    slots = profile["decode"]["header"]["max_slots"]
    assert slots == w.max_slots
    kv_bits = KV_BYTES_PER_TOKEN * trace[0]["prompt_len"] * 8
    assert all(r["prompt_len"] == trace[0]["prompt_len"] for r in trace)

    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "-pilot" if args.pilot else ""
    began = time.time()
    with gzip.open(args.out / f"requests{suffix}.csv.gz", "wt", newline="") as fr, \
            open(args.out / f"runs{suffix}.csv", "w", newline="") as fs:
        requests = csv.DictWriter(fr, REQUEST_FIELDS)
        runs = csv.DictWriter(fs, RUN_FIELDS)
        requests.writeheader()
        runs.writeheader()
        count = 0
        for name, sharing, bandwidth, transfer_s, latency_s, seed in configurations(args.pilot):
            if transfer_s is None:
                transfer_s = kv_bits / (bandwidth * 1e9)
            arrivals = arrival_times(trace, w.rate, seed)
            pipe_free, used = 0.0, [[] for _ in range(N_DECODE)]

            def schedule(p, d, tokens, posted, sharing=sharing, transfer_s=transfer_s,
                         latency_s=latency_s):
                nonlocal pipe_free
                start = max(pipe_free, posted) if sharing == "fifo" else posted
                end = start + transfer_s
                if sharing == "fifo":
                    pipe_free = end
                used[d].append((posted, start, end))
                return end + latency_s   # latency delays delivery, it does not hold the pipe

            records = merge(trace, arrivals, [prefill] * N_PREFILL, [decode] * N_DECODE,
                            lambda *_: 0.0, slots, transfer_done=schedule)
            # Each decode worker posts receives in the order handoffs were sent to it, so its
            # k-th hook call belongs to its k-th request by (send time, rid).
            paired = []
            for d in range(N_DECODE):
                mine = sorted((r for r in records if r.decode_rank == d),
                              key=lambda r: (r.transfer_start_t, r.rid))
                assert len(mine) == len(used[d])
                paired += list(zip(mine, used[d]))
            assert len(paired) == len(trace)
            rows, waits, handoffs = [], [], []
            for r, (posted, start, end) in paired:
                assert r.transfer_start_t <= posted + 1e-9 and end + latency_s <= r.transfer_end_t + 1e-9
                assert len(r.token_times) == r.output_len
                ttft = 1000 * (r.token_times[0] - r.arrival_t)
                tpot = 1000 * (r.token_times[-1] - r.token_times[0]) / (r.output_len - 1)
                ok = ttft <= 1000 * w.ttft_slo and tpot <= 1000 * w.tpot_slo
                waits.append((posted, 1000 * (start - posted)))
                handoffs.append(1000 * (r.transfer_end_t - r.transfer_start_t))
                rows.append(dict(run=name, rid=r.rid, arrival_t=r.arrival_t,
                                 prefill_start_t=r.prefill_start_t, first_token_t=r.token_times[0],
                                 send_posted_t=r.transfer_start_t, receive_posted_t=posted,
                                 link_start_t=start, link_end_t=end, admit_t=r.admit_t,
                                 done_t=r.done_t, ttft_ms=ttft, tpot_ms=tpot, ok=int(ok)))
            for row in sorted(rows, key=lambda x: x["rid"]):
                requests.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v)
                                   for k, v in row.items()})
            waits.sort()
            half = len(waits) // 2
            mean = lambda xs: sum(xs) / len(xs)
            passes = sum(x["ok"] for x in rows)
            runs.writerow(dict(
                run=name, sharing=sharing, bandwidth_gbps=bandwidth if bandwidth else "",
                latency_ms=f"{latency_s * 1e3:.4f}", transfer_ms=f"{transfer_s * 1e3:.4f}", seed=seed,
                offered_utilisation=f"{w.rate * transfer_s:.4f}", requests=len(rows), passes=passes,
                attainment_pct=f"{100 * passes / len(rows):.3f}",
                ttft_fails=sum(x["ttft_ms"] > 1000 * w.ttft_slo for x in rows),
                tpot_fails=sum(x["tpot_ms"] > 1000 * w.tpot_slo for x in rows),
                ttft_p90_ms=f"{percentile([x['ttft_ms'] for x in rows], 0.9):.3f}",
                tpot_p90_ms=f"{percentile([x['tpot_ms'] for x in rows], 0.9):.3f}",
                handoff_p50_ms=f"{percentile(handoffs, 0.5):.3f}",
                handoff_p90_ms=f"{percentile(handoffs, 0.9):.3f}",
                link_wait_p90_ms=f"{percentile([x for _, x in waits], 0.9):.3f}",
                link_wait_first_half_ms=f"{mean([x for _, x in waits[:half]]):.3f}",
                link_wait_second_half_ms=f"{mean([x for _, x in waits[half:]]):.3f}"))
            count += 1
    print(f"{count} runs in {time.time() - began:.1f} s -> {args.out}")


if __name__ == "__main__":
    main()
