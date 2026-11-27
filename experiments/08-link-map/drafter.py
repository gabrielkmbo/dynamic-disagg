"""Replay Gabe's measured four-A100 drafting runs with the drafter behind a link.

Compute times are the measured ones. Every call to the drafter (start, propose,
evict) additionally pays one round trip on the kv-sim link model. CPU only; reads
Gabe's archive and writes nothing outside this directory. See CARD.md.

    PYTHONPATH=. python experiments/08-link-map/drafter.py
"""

import csv
import json
import statistics
import zipfile
from pathlib import Path

from sim.link import Link

HERE = Path(__file__).resolve().parent
ARCHIVE = Path("/home/team2/gabe/disaggregation-experiments/experiments/"
               "05-spec-disaggregation/a100-verifier.zip")
WORKLOADS = "ABC"
ROUND_TRIPS_MS = [0, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 33.2, 40, 45, 50, 60, 80, 100]
BANDWIDTHS_GBPS = [0.1, 0.36, 1, 10, 100]
REPLY_BYTES = REQUEST_BYTES = 64        # ASSUMED: a few token ids and a header per message
# TPOT of the ordinary batched engine on the same ten requests, four colocated
# A100s, 64 slots (Gabe's README, "Frozen" column of the vLLM comparison).
BATCHED_TPOT_MS = {"A": 13.59, "B": 14.31, "C": 17.55}
SLOW_DRAFTER = 1.9                      # v6e / A100 draft time on Gabe's coding prompt (6.45 / 3.40)
FIELDS = ["workload", "drafter_speed", "bandwidth_gbps", "round_trip_ms", "ms_per_token",
          "greedy_ms_per_token", "speedup", "speedup_vs_batched", "loaded_tpot9_ms",
          "greedy_loaded_tpot9_ms", "loaded_speedup", "loaded_ttft9_s"]


def load(workload, engine, mode):
    with zipfile.ZipFile(ARCHIVE) as z:
        lines = z.read(f"lt-serving/{workload}/{engine}-raw.jsonl").decode().splitlines()
    rows = sorted((r for r in map(json.loads, lines) if r["mode"] == mode), key=lambda r: r["rid"])
    assert [r["rid"] for r in rows] == list(range(10)) and all(r["matches_reference"] for r in rows)
    return rows


def parts(rows):
    """Per request: the measured durations the scheduler strings together."""
    out, previous_last = [], None
    for r in rows:
        prefill_chip, _, drafter_chip, _ = r["role_chip_ids"]
        events = r["stage_events"]
        prefill = next(e for e in events if e["op"] == "start" and e["slot"] == prefill_chip)
        lane_start = r["first_ms"] if previous_last is None else max(r["first_ms"], previous_last)
        calls = [e for e in events if e["slot"] == drafter_chip] if r["mode"] != "ar" else []
        out.append(dict(
            due=r["due_ms"], chip=prefill_chip, tokens=r["osl"] - 1, prompt=r["isl"],
            prefill=r["first_ms"] - prefill["submitted_ms"],
            handoff=r["decode_start_ms"] - lane_start,        # lane picks the request up
            decode=r["last_ms"] - r["decode_start_ms"],       # what the request needs alone
            calls=len(calls),
            draft=sum(e["service_ms"] for e in calls if e["op"] == "propose"),
            measured=(r["ttft_ms"], r["tpot_ms"])))
        previous_last = r["last_ms"]
    return out


def link_ms(p, link, speed):
    """What the link and a slower drafter add to one request's decode time."""
    up = lambda nbytes: link.transfer_s(nbytes) * 1e3
    per_call = up(REQUEST_BYTES) + up(REPLY_BYTES)
    return p["calls"] * per_call + (up(4 * p["prompt"]) - up(0) if p["calls"] else 0.0) \
        + (speed - 1) * p["draft"]


def replay(reqs, link=None, speed=1.0):
    """One decode lane, first come first served; each prefill chip holds one finished
    cache until the lane picks it up. Returns (ttft_ms, tpot_ms, decode_ms) per request."""
    free, lane_free, out = {}, 0.0, []
    for p in reqs:
        first = max(p["due"], free.get(p["chip"], 0.0)) + p["prefill"]
        picked_up = max(first, lane_free) + p["handoff"]
        decode = p["decode"] + (link_ms(p, link, speed) if link else 0.0)
        lane_free = picked_up + decode
        free[p["chip"]] = picked_up
        out.append((first - p["due"], (lane_free - first) / p["tokens"], decode))
    return out


def summary(reqs, runs):
    ninth = lambda values: sorted(values)[8]
    return dict(ms_per_token=statistics.median(d / p["tokens"] for p, (_, _, d) in zip(reqs, runs)),
                tpot9=ninth(t for _, t, _ in runs), ttft9=ninth(t for t, _, _ in runs))


def break_even(reqs, target_ms, bandwidth, speed=1.0, loaded=False):
    """Round trip at which drafting costs `target_ms` per token; None if it never pays."""
    def cost(round_trip):
        s = summary(reqs, replay(reqs, Link(bandwidth, round_trip / 2e3), speed))
        return s["tpot9"] if loaded else s["ms_per_token"]
    if cost(0.0) >= target_ms:
        return None
    low, high = 0.0, 1000.0
    for _ in range(50):
        mid = (low + high) / 2
        low, high = (mid, high) if cost(mid) < target_ms else (low, mid)
    return low


def main():
    (HERE / "results").mkdir(exist_ok=True)
    greedy = {w: parts(load(w, "sequential", "ar")) for w in WORKLOADS}
    drafting = {w: parts(load(w, "selected", "sd")) for w in WORKLOADS}

    print("check 1: replay without a link against the measured runs (worst request)")
    for name, arm in (("greedy", greedy), ("drafting", drafting)):
        for w in WORKLOADS:
            errors = [(abs(a / m - 1) for a, m in zip(got[:2], p["measured"]))
                      for p, got in zip(arm[w], replay(arm[w]))]
            ttft, tpot = (100 * max(e) for e in zip(*errors))
            print(f"   {w} {name:8s} TTFT within {ttft:.2f}%  TPOT within {tpot:.2f}%")
    print("check 3: 10 ms per round trip adds 10 ms x calls to every request's decode time")
    for w in WORKLOADS:
        base, late = replay(drafting[w]), replay(drafting[w], Link(1e6, 5e-3))
        worst = max(abs(b[2] - a[2] - 10 * p["calls"]) for p, a, b in zip(drafting[w], base, late))
        print(f"   {w}: largest difference from 10 ms x calls: {worst:.4f} ms "
              f"(calls per request: {statistics.median(p['calls'] for p in drafting[w]):.0f})")

    with open(HERE / "results/drafter.csv", "w", newline="") as f:
        out = csv.DictWriter(f, FIELDS)
        out.writeheader()
        for w in WORKLOADS:
            g = summary(greedy[w], replay(greedy[w]))
            for speed in (1.0, SLOW_DRAFTER):
                for bandwidth in BANDWIDTHS_GBPS:
                    for round_trip in ROUND_TRIPS_MS:
                        s = summary(drafting[w], replay(drafting[w], Link(bandwidth, round_trip / 2e3), speed))
                        out.writerow(dict(
                            workload=w, drafter_speed=speed, bandwidth_gbps=bandwidth, round_trip_ms=round_trip,
                            ms_per_token=f"{s['ms_per_token']:.3f}", greedy_ms_per_token=f"{g['ms_per_token']:.3f}",
                            speedup=f"{g['ms_per_token'] / s['ms_per_token']:.4f}",
                            speedup_vs_batched=f"{BATCHED_TPOT_MS[w] / s['ms_per_token']:.4f}",
                            loaded_tpot9_ms=f"{s['tpot9']:.3f}", greedy_loaded_tpot9_ms=f"{g['tpot9']:.3f}",
                            loaded_speedup=f"{g['tpot9'] / s['tpot9']:.4f}", loaded_ttft9_s=f"{s['ttft9'] / 1e3:.3f}"))

    with open(HERE / "results/drafter_requests.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["workload", "rid", "calls", "tokens_per_round", "decode_ms", "ms_per_token",
                      "greedy_ms_per_token", "break_even_round_trip_ms"])
        print("break-even round trip of each request against median greedy, ms (sorted)")
        for w in WORKLOADS:
            g = summary(greedy[w], replay(greedy[w]))["ms_per_token"]
            each = []
            for rid, p in enumerate(drafting[w]):
                each.append((g * p["tokens"] - p["decode"]) / p["calls"])
                out.writerow([w, rid, p["calls"], f"{p['tokens'] / (p['calls'] - 2):.3f}", f"{p['decode']:.2f}",
                              f"{p['decode'] / p['tokens']:.3f}", f"{g:.3f}", f"{each[-1]:.2f}"])
            print(f"   {w}: " + " ".join(f"{x:5.1f}" for x in sorted(each)))

    show = lambda x: "never" if x is None else f"{x:5.1f}"
    with open(HERE / "results/drafter_breakeven.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["workload", "drafter_speed", "bandwidth_gbps", "baseline", "break_even_round_trip_ms"])
        print("break-even round trip, ms (drafting costs the same per token as the baseline)")
        for w in WORKLOADS:
            g = summary(greedy[w], replay(greedy[w]))
            baselines = (("same-chip greedy", g["ms_per_token"], False),
                         ("batched engine", BATCHED_TPOT_MS[w], False),
                         ("same-chip greedy, loaded", g["tpot9"], True))
            for speed in (1.0, SLOW_DRAFTER):
                for label, target, loaded in baselines:
                    values = [break_even(drafting[w], target, b, speed, loaded) for b in BANDWIDTHS_GBPS]
                    for b, v in zip(BANDWIDTHS_GBPS, values):
                        out.writerow([w, speed, b, label, "" if v is None else f"{v:.2f}"])
                    print(f"   {w} drafter x{speed:.1f} vs {label:25s} at "
                          + "  ".join(f"{b:g} Gb/s: {show(v)}" for b, v in zip(BANDWIDTHS_GBPS, values)))


if __name__ == "__main__":
    main()
