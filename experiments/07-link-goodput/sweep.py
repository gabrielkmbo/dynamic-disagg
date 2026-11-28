"""Goodput of each workload's best prefill/decode split against the inter-site link.

Compute comes from measured A100 profiles; only the link changes. Goodput is
Jan's: the rate at which attainment crosses 90%. CPU only. See CARD.md.

    source ~/andrew/gpu_env.sh
    CUDA_VISIBLE_DEVICES= nice -n 19 taskset -c 47 \
        python experiments/07-link-goodput/sweep.py [--pilot]
"""

import argparse
import csv
import functools
import gzip
import json
import math
import time
from pathlib import Path

from scripts.jan_workload import EXPERIMENT, apply_workload
from sim.calc import load_workload, merge
from sim.link import KV_BYTES_PER_TOKEN
from system.controller import arrival_times

HERE = Path(__file__).resolve().parent
PROFILES = HERE.parent / "06-link-threshold/inputs/pd-profiles.json.gz"
SPLITS = {"A": ("1p3d", 1, 3), "B": ("2p2d", 2, 2), "C": ("3p1d", 3, 1)}   # best split per workload
BANDWIDTHS_GBPS = [0.3, 0.5, 1, 2, 3, 4, 5, 7, 10, 14, 17, 20, 23, 26, 29, 32, 36, 40, 45, 50, 60, 80, 100]
SEEDS = [1234, 1235, 1236, 1237, 1238]
LATENCY_S = 50e-6
ON_NODE = ("independent", 674.0, 0.145e-3)          # the link Jan's real runs used
TARGET_PCT, RATE_STEP = 90.0, 0.25

RUN_FIELDS = ["workload", "sharing", "bandwidth_gbps", "seed", "rate", "requests", "attainment_pct",
              "ttft_fails", "tpot_fails", "link_busy", "prefill_busy", "note"]
GOODPUT_FIELDS = ["workload", "sharing", "bandwidth_gbps", "seed", "goodput_rps", "last_pass_rate",
                  "first_fail_rate", "colocated_rps", "ratio", "note"]


class Workload:
    """One of Jan's workloads with its best split, measured costs and limits."""

    def __init__(self, name, profiles, measured):
        self.name = name
        self.layout, self.n_prefill, self.n_decode = SPLITS[name]
        w = argparse.Namespace(workload=name, trace=None, n_requests=None, seed=None, rate=None,
                               ttft_slo=None, tpot_slo=None, max_slots=None, max_p2p_channels=None)
        apply_workload(w)
        self.trace_path, self.ttft_slo, self.tpot_slo, self.slots = w.trace, w.ttft_slo, w.tpot_slo, w.max_slots
        profile = profiles[name]["gpu"]
        self.prefill = [(seconds, pack) for _, seconds, pack in sorted(profile["prefill"]["costs"])]
        self.decode = {(kind, b): s for kind, b, s in profile["decode"]["costs"]}
        assert profile["decode"]["header"]["max_slots"] == self.slots
        self.prompt_len = self.requests(1)[0]["prompt_len"]
        self.kv_bits = KV_BYTES_PER_TOKEN * self.prompt_len * 8
        row = measured[self.layout, self.prompt_len]
        self.run_seconds = int(row["run_seconds"])
        self.measured_split = float(row["goodput_rps"])
        self.colocated = float(measured["coloc", self.prompt_len]["goodput_rps"])

    @functools.lru_cache(maxsize=None)
    def requests(self, count):
        return load_workload(self.trace_path, count)

    def evaluate(self, rate, seed, link, cycle=None, split=None, count=None):
        """One run at a fixed rate. Prefill costs repeat every `cycle` requests."""
        sharing, bandwidth, latency_s = link
        n_prefill, n_decode = split or (self.n_prefill, self.n_decode)
        trace = self.requests(count or math.ceil(rate * self.run_seconds))
        assert all(r["prompt_len"] == self.prompt_len for r in trace)
        cycle = cycle or len(self.prefill)
        prefill = {rid: self.prefill[rid % cycle] for rid in range(len(trace))}
        transfer_s = self.kv_bits / (bandwidth * 1e9) if bandwidth else 0.0
        pipe_free, posted_first, busy = 0.0, None, 0.0

        def schedule(p, d, tokens, posted):
            nonlocal pipe_free, posted_first, busy
            start = max(pipe_free, posted) if sharing == "fifo" else posted
            if sharing == "fifo":
                pipe_free = start + transfer_s
            posted_first = posted if posted_first is None else posted_first
            busy += transfer_s
            return start + transfer_s + latency_s    # latency delays delivery, not the pipe

        records = merge(trace, arrival_times(trace, rate, seed), [prefill] * n_prefill,
                        [self.decode] * n_decode, lambda *_: 0.0, self.slots, transfer_done=schedule)
        assert len(records) == len(trace) and all(len(r.token_times) == r.output_len for r in records)
        ttft = [r.token_times[0] - r.arrival_t for r in records]
        tpot = [(r.token_times[-1] - r.token_times[0]) / (r.output_len - 1) for r in records]
        ok = sum(a <= self.ttft_slo and b <= self.tpot_slo for a, b in zip(ttft, tpot))
        span = max(r.done_t for r in records) - min(r.arrival_t for r in records)
        link_span = max(pipe_free, max(r.transfer_end_t for r in records)) - (posted_first or 0.0)
        return dict(workload=self.name, sharing=sharing, bandwidth_gbps=bandwidth or "", seed=seed,
                    rate=round(rate, 4), requests=len(trace), attainment_pct=100 * ok / len(trace),
                    ttft_fails=sum(a > self.ttft_slo for a in ttft),
                    tpot_fails=sum(b > self.tpot_slo for b in tpot),
                    link_busy=busy / link_span if sharing == "fifo" and link_span else 0.0,
                    prefill_busy=sum(prefill[r.rid][0] for r in records) / (n_prefill * span))

    def goodput(self, seed, link, log):
        """Jan's goodput: the 90% crossing between the last passing rate and the first failing one."""
        sharing, bandwidth, _ = link
        guess = min(self.measured_split, 0.95 * bandwidth * 1e9 / self.kv_bits)

        def run(rate):
            row = self.evaluate(rate, seed, link)
            log(row)
            return rate, row["attainment_pct"]

        point = run(max(RATE_STEP, round(guess / RATE_STEP) * RATE_STEP))
        low = high = None
        if point[1] >= TARGET_PCT:
            low = point
            while high is None:
                point = run(low[0] * 1.25)
                low, high = (point, None) if point[1] >= TARGET_PCT else (low, point)
        else:
            high = point
            while low is None and high[0] > 0.05:
                point = run(high[0] / 1.5)
                low, high = (point, high) if point[1] >= TARGET_PCT else (None, point)
        if low is None:
            return dict(goodput_rps=0.0, last_pass_rate="", first_fail_rate=high[0])
        while high[0] - low[0] > RATE_STEP:
            point = run((low[0] + high[0]) / 2)
            low, high = (point, high) if point[1] >= TARGET_PCT else (low, point)
        crossing = low[0] + (low[1] - TARGET_PCT) * (high[0] - low[0]) / (low[1] - high[1])
        return dict(goodput_rps=crossing, last_pass_rate=low[0], first_fail_rate=high[0])


def load_workloads():
    with gzip.open(PROFILES, "rt") as f:
        profiles = json.load(f)
    with open(EXPERIMENT / "tpot26/goodput.csv") as f:
        measured = {(r["layout"], int(r["isl"])): r for r in csv.DictReader(f)}
    return {name: Workload(name, profiles, measured) for name in SPLITS}


def pilot(workloads):
    """The card's known-answer checks, printed as observed values."""
    nothing = lambda row: None
    print("1. fast link (on-node settings): calculated goodput against Jan's measured")
    for name, w in workloads.items():
        began = time.time()
        got = [w.goodput(seed, ON_NODE, nothing)["goodput_rps"] for seed in SEEDS]
        print(f"   {name} {w.layout}: measured {w.measured_split:6.2f}  calculated by seed "
              + " ".join(f"{g:6.2f}" for g in got)
              + f"  (seed 1234: {100 * (got[0] / w.measured_split - 1):+.1f}%; "
                f"colocated {w.colocated:.2f}; {time.time() - began:.0f} s)")
    print("2. at 1 Gb/s goodput cannot exceed 1 / KV bits per request")
    for name, w in workloads.items():
        got = w.goodput(1234, ("fifo", 1.0, LATENCY_S), nothing)["goodput_rps"]
        print(f"   {name}: bound {1e9 / w.kv_bits:.2f} req/s, calculated {got:.2f}")
    print("3. reusing prefill costs in a cycle (C, 2P/2D, 11.5 req/s, 690 requests)")
    c = workloads["C"]
    for label, link in (("zero-cost", ("independent", None, 0.0)), ("FIFO 30 Gb/s", ("fifo", 30.0, LATENCY_S))):
        full = [c.evaluate(11.5, s, link, split=(2, 2), count=690)["attainment_pct"] for s in SEEDS]
        half = [c.evaluate(11.5, s, link, split=(2, 2), count=690, cycle=345)["attainment_pct"] for s in SEEDS]
        print(f"   {label:13s} all 690 costs: " + " ".join(f"{x:5.1f}" for x in full)
              + "   cycle of 345: " + " ".join(f"{x:5.1f}" for x in half))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pilot", action="store_true", help="run only the known-answer checks")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()
    workloads = load_workloads()
    if args.pilot:
        return pilot(workloads)
    args.out.mkdir(parents=True, exist_ok=True)
    began = time.time()
    with open(args.out / "runs.csv", "w", newline="") as fr, open(args.out / "goodput.csv", "w", newline="") as fg:
        runs, goodputs = csv.DictWriter(fr, RUN_FIELDS), csv.DictWriter(fg, GOODPUT_FIELDS)
        runs.writeheader()
        goodputs.writeheader()
        links = [("fifo", float(b), LATENCY_S) for b in BANDWIDTHS_GBPS] + [ON_NODE]
        for name, w in workloads.items():
            for link in links:
                for seed in SEEDS:
                    note = "on-node check" if link is ON_NODE else ""
                    result = w.goodput(seed, link, lambda row: runs.writerow(
                        {**row, "note": note, "attainment_pct": f"{row['attainment_pct']:.3f}",
                         "link_busy": f"{row['link_busy']:.4f}", "prefill_busy": f"{row['prefill_busy']:.4f}"}))
                    goodputs.writerow(dict(workload=name, sharing=link[0], bandwidth_gbps=link[1], seed=seed,
                                           colocated_rps=w.colocated, note=note,
                                           ratio=f"{result['goodput_rps'] / w.colocated:.4f}",
                                           **{**result, "goodput_rps": f"{result['goodput_rps']:.4f}"}))
                fg.flush()
            print(f"{name} done at {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
