"""Batch-one speculative serving replay using measured Qwen costs and acceptance traces."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import heapq
import itertools
import json
import random
from pathlib import Path
from statistics import median

from experiment_paths import RESULTS
from score import presets, summarize, write_table
from transport import LINKS, components, delay_ms
from ssd import request_deltas

# BF16 keys and values per prompt token for Qwen3-8B and Qwen3-0.6B.
TARGET_KV = 36 * 2 * 8 * 128 * 2
DRAFT_KV = 28 * 2 * 8 * 128 * 2


def linear_flops_per_token(model):
    """Q/K/V/O and gate/up/down projections, counting one multiply-add as two FLOPs."""
    layers, h, q, kv, ff = {
        "target": (36, 4096, 32, 8, 12288),
        "draft": (28, 1024, 16, 8, 3072),
    }[model]
    head_dim = 128
    return 2 * layers * (2 * h * (q + kv) * head_dim + 3 * h * ff)


def technology(role):
    return role.split(".")[0]


def layouts():
    # Roles sharing an identifier time-share one chip. Each lane owns its KV caches.
    chips = ["a100", "v6e"]
    for target in chips:
        yield (target, target, "", "")
        yield (target + ".0", target + ".1", "", "")
        yield (target, next(c for c in chips if c != target), "", "")
    yield from itertools.product(chips, repeat=4)
    for typ in chips:
        yield (typ + ".0", typ + ".0", typ + ".1", typ + ".1")
        yield (typ + ".0", typ + ".0", typ + ".0", typ + ".1")


def candidates(scratch):
    """Select one source per target/draft pair, shape and prompt without counting duplicate runs."""
    costs = defaultdict(list)
    for r in map(json.loads, (scratch / "stage-a100.jsonl").open()):
        if r["workload"] in ("A", "B", "C"):
            costs["a100", r["workload"], r["role"], r["width"]].append(r["ms"])
    for name, size in [("target", "8B"), ("draft", "0.6B")]:
        for r in map(json.loads, (scratch / f"profile-{size}.jsonl").open()):
            role, n = r["role"], r["width"]
            if role == "ngram":
                continue
            if role == "prefill":
                role = name + "_prefill"
            elif name == "target":
                role = "target_verify"
            elif n == 1:
                role = "draft_decode"
            else:
                continue
            costs["v6e", r["workload"], role, n].extend(r["samples_ms"])
    stage = [
        dict(device=d, workload=w, role=role, width=n, ms=median(v))
        for (d, w, role, n), v in sorted(costs.items())
    ]
    # Count Q/K/V/O and gate/up/down projections only. Use the non-sparse BF16 peak.
    for row in stage:
        model = row["role"].split("_")[0]
        flops = row["width"] * linear_flops_per_token(model)
        peak = 312 if row["device"] == "a100" else 918
        row["linear_mfu_pct"] = 100 * flops / (row["ms"] * 1e9 * peak)
    write_table(RESULTS / "verification/spec-costs.csv", stage)
    sources = sorted(scratch.glob("request-chip*.jsonl")) + sorted(
        scratch.glob("held-BC.jsonl")
    )
    sources += sorted(scratch.glob("split-*.jsonl"))
    sources += (
        sorted(scratch.glob("local-*.jsonl"))
        + sorted(scratch.glob("jan-local.jsonl"))
        + sorted(scratch.glob("cross-*.jsonl"))
    )
    corpus = {}

    def device(s):
        return "v6e" if "v6e" in str(s).lower() else "a100"

    for path in sources:
        if path.name.startswith("split-kv"):
            continue
        data = [
            r
            for r in map(json.loads, path.open())
            if r.get("kind") == "request"
            and r.get("workload") in ("A", "B", "C")
            and not r.get("ngram_device")
        ]
        ar = {
            (r["workload"], r["rid"]): r["token_ids"]
            for r in data
            if not r["draft_width"]
        }
        for r in data:
            if not r["draft_width"] or r.get("serial_verify"):
                continue
            w = r["workload"]
            n, k = len(r["token_ids"]), r["draft_width"]
            if n != presets()[w]["osl"]:
                continue
            t, d = device(r["target_device"]), device(r["draft_device"])
            key = (w, t, d, k, r["rid"])
            parity = r.get("matches_reference")
            if parity is None and (w, r["rid"]) in ar:
                parity = r["token_ids"] == ar[w, r["rid"]]
            hist = Counter(
                (x["proposed"], x["accepted"], x["emitted"]) for x in r["rounds"]
            )
            if sum(e * f for (_, _, e), f in hist.items()) != n - 1:
                raise ValueError(f"incomplete {path}/{key}")
            if key not in corpus or corpus[key]["parity"] is None:
                corpus[key] = dict(
                    workload=w,
                    target=t,
                    draft=d,
                    width=k,
                    rid=r["rid"],
                    source=path.name,
                    catchup=sum(
                        x["proposed"] > 0 and x["accepted"] == x["proposed"]
                        for x in r["rounds"][:-1]
                    ),
                    parity=parity,
                    hist=[[a, b, e, c] for (a, b, e), c in sorted(hist.items())],
                )
    (RESULTS / "verification/spec-rounds.json").write_text(
        json.dumps(list(corpus.values()), separators=(",", ":")) + "\n"
    )


@lru_cache(maxsize=None)
def wire(a, b, link, n):
    if a == b:
        return 0.0
    if technology(a) == technology(b):
        return 0.145 + 8 * n / (674e6)  # configured intra-node fabric, ms
    return delay_ms(link, n)


def estimate(p, w, roles, k, cost, sample, link):
    tp, v, dp, d = roles

    def stage(chip, role, width):
        return cost[technology(chip), w, role, width]

    first = stage(tp, "target_prefill", p["isl"])
    target_ready = first + wire(tp, v, link, p["isl"] * TARGET_KV)
    if not k:
        duration = target_ready + (p["osl"] - 1) * stage(v, "target_verify", 1)
        return first, duration
    draft_pf = stage(dp, "draft_prefill", p["isl"])
    draft_ready = (
        (first if tp == dp else 0.0) + draft_pf + wire(dp, d, link, p["isl"] * DRAFT_KV)
    )
    start = max(target_ready, draft_ready, first + wire(tp, d, link, 4))
    end = start
    for proposed, accepted, emitted, freq in sample["hist"]:
        # At the tail use the smallest profiled verifier width covering the actual inputs.
        widths = [
            i
            for i in (1, 2, 3, 5, 6, 9)
            if (technology(v), w, "target_verify", i) in cost and i >= proposed + 1
        ]
        verify = stage(v, "target_verify", min(widths))
        draft = proposed * stage(d, "draft_decode", 1)
        to_v = wire(d, v, link, 4 * proposed) if proposed else 0.0
        end += freq * (draft + verify + to_v + wire(v, d, link, 8))
    # No next proposal awaits the final acknowledgement or overlap.
    end -= wire(v, d, link, 8)
    if technology(d) == "v6e":
        end += sample["catchup"] * stage(d, "draft_decode", 1)
    return first, end


def arrival_trace(p):
    rng = random.Random(p["seed"])
    arrivals = list(
        itertools.accumulate(1000 * rng.expovariate(p["rate"]) for _ in range(p["n"]))
    )
    return arrivals


def handoffs(p, w, roles, cost, link):
    """Relative ready times and shared KV traffic before the first draft round."""
    tp, v, dp, d = roles
    first = cost[technology(tp), w, "target_prefill", p["isl"]]
    phases = [(first, tp, v, p["isl"] * TARGET_KV)]
    floor = first
    if d:
        ready = cost[technology(dp), w, "draft_prefill", p["isl"]] + (
            first if dp == tp else 0.0
        )
        phases.append((ready, dp, d, p["isl"] * DRAFT_KV))
        floor = first + wire(tp, d, link, 4)
    posts = []
    for offset, src, dst, size in phases:
        if src == dst:
            floor = max(floor, offset)
        else:
            path = (technology(src), technology(dst))
            latency, serial = (
                (0.145, 8 * size / 674e6)
                if path[0] == path[1]
                else components(link, size)
            )
            posts.append((offset, path, latency, serial))
    independent = max([floor] + [t + lat + tx for t, _, lat, tx in posts])
    return floor, independent, posts


def serve(p, arrivals, service, lanes, transfers):
    """FCFS batch-one lanes; large KVs serialize on the same directional link."""
    floor, independent, posts = transfers
    rows, events = [], []
    wire_free = defaultdict(float)
    state = {}
    occupied = 0.0
    next_id = lanes

    def start(rid, t):
        t = max(t, arrivals[rid])
        first, total = service[rid % len(service)]
        state[rid] = [t, t + floor, len(posts)]
        if not posts:
            heapq.heappush(events, (t + total, -1, rid))
        for index, (offset, *_) in enumerate(posts):
            heapq.heappush(events, (t + offset, index, rid))

    for rid in range(min(lanes, len(arrivals))):
        start(rid, 0.0)
    while events:
        t, index, rid = heapq.heappop(events)
        first, total = service[rid % len(service)]
        if index < 0:
            begin = state.pop(rid)[0]
            if t - begin < first:
                raise ValueError("invalid request duration")
            occupied += t - begin
            rows.append(
                dict(
                    rid=rid,
                    ttft_ms=begin - arrivals[rid] + first,
                    tpot_ms=(t - begin - first) / (p["osl"] - 1),
                )
            )
            if next_id < len(arrivals):
                start(next_id, t)
                next_id += 1
        else:
            _, path, latency, serial = posts[index]
            wire_free[path] = max(t, wire_free[path]) + serial
            state[rid][1] = max(state[rid][1], wire_free[path] + latency)
            state[rid][2] -= 1
            if state[rid][2] == 0:
                heapq.heappush(events, (state[rid][1] + total - independent, -1, rid))
    if len(rows) != len(arrivals):
        raise ValueError("dropped arrival")
    results, front = summarize(rows, p["ttft"], p["tpot"])
    return results, front, 100 * occupied / (lanes * t)


def replay_ssd(scores, costs, corpus):
    table = list(csv.DictReader((RESULTS / "verification/ssd-stage-costs.csv").open()))
    summaries, curves = [], []
    deltas = request_deltas()
    cases = presets()
    for s in scores:
        for link in sorted(
            set(s["pareto_links"].split() + s["parity_pareto_links"].split())
        ):
            w, k = s["workload"], s["width"]
            p = cases[w]
            tp, v, dp, d = s["layout"].split("/")
            td, dd = technology(v), technology(d)
            choices = (
                corpus[w, td, dd, k]
                or corpus[w, td, td, k]
                or corpus[w, "v6e", "v6e", k]
            )
            # An overlapping drafter must have an independent executor.
            if v == d:
                if dp == d:
                    dp = dd + ".ssd"
                d = dd + ".ssd"
            roles = tp, v, dp, d
            units = len(set(roles))
            service = [estimate(p, w, roles, k, costs, c, link) for c in choices]
            refs = [
                r
                for r in table
                if r["workload"] == w
                and int(r["width"]) == k
                and r["target"] == td
                and r["draft"] == dd
                and r["link"] == link
            ]
            for device in ("cpu", "a100", "v6e"):
                usable = [r for r in refs if r["ssd_device"] == device]
                if not usable:
                    continue
                source_dev = choices[0]["draft"]
                row = next((r for r in usable if r["source_draft"] == source_dev), None)
                if row is None or choices[0]["target"] != td:
                    continue
                by_seed = deltas[w, k, td, dd, source_dev, device, link]
                paired = [
                    (sample, timing, by_seed[p["seed"] + sample["rid"]])
                    for sample, timing in zip(choices, service)
                    if p["seed"] + sample["rid"] in by_seed
                ]
                if not paired:
                    continue
                chips = units + (device != "cpu")
                lanes = 4 // chips
                if not lanes:
                    continue
                delta = float(row["mean_delta_ms"])
                arrivals = arrival_trace(p)
                for mode in ("off", "on"):
                    times = []
                    for _, (first, duration), request_delta in paired:
                        times.append(
                            (first, duration + (request_delta if mode == "on" else 0.0))
                        )
                    metrics, front, occ = serve(
                        p, arrivals, times, lanes, handoffs(p, w, roles, costs, link)
                    )
                    tag = dict(
                        workload=w,
                        sd_parent=s["layout"],
                        width=k,
                        link=link,
                        predictor=device,
                        mode=mode,
                    )
                    summaries.append(
                        dict(
                            **tag,
                            roles="/".join(roles),
                            accelerators_per_lane=chips,
                            lanes=lanes,
                            parity_screened_parent=link
                            in s["parity_pareto_links"].split(),
                            source_target=td,
                            source_draft=row["source_draft"],
                            source_prompts=len(paired),
                            candidate_hits=row["hits"],
                            candidate_launched=row["launched"],
                            parity_ok=sum(r["parity"] is True for r, _, _ in paired),
                            parity_bad=sum(r["parity"] is False for r, _, _ in paired),
                            parity_unknown=sum(
                                r["parity"] is None for r, _, _ in paired
                            ),
                            applied_round_delta_ms=delta if mode == "on" else 0.0,
                            occupied_lane_pct=occ,
                            **metrics,
                        )
                    )
                    curves.extend(dict(**tag, ttft_ms=a, tpot_ms=b) for a, b in front)
    if summaries:
        write_table(RESULTS / "verification/ssd-serving.csv", summaries)
        write_table(RESULTS / "verification/ssd-frontiers.csv.gz", curves)


def run():
    costs = {
        (r["device"], r["workload"], r["role"], int(r["width"])): float(r["ms"])
        for r in csv.DictReader((RESULTS / "verification/spec-costs.csv").open())
    }
    corpus = defaultdict(list)
    for r in json.loads((RESULTS / "verification/spec-rounds.json").read_text()):
        corpus[r["workload"], r["target"], r["draft"], r["width"]].append(r)
    scores, curves, by_config = [], [], {}
    for w, p in presets().items():
        arrivals = arrival_trace(p)
        for roles in layouts():
            tp, v, dp, d = roles
            chips = len(set(roles) - {""})
            lanes = 4 // chips
            for k in (2, 4, 8) if d else (0,):
                tdev, ddev = technology(v), technology(d)
                choices = corpus[w, tdev, ddev, k] if k else []
                mode = "matching devices"
                if k and not choices:
                    choices = corpus[w, tdev, tdev, k] or corpus[w, "v6e", "v6e", k]
                    mode = "acceptance proxy"
                if k and not choices:
                    continue
                for link in (
                    LINKS if len({technology(c) for c in roles if c}) > 1 else ("zero",)
                ):
                    samples = choices or [dict(hist=[], parity=True)]
                    service = [
                        estimate(p, w, roles, k, costs, c, link) for c in samples
                    ]
                    results, front, occupied = serve(
                        p, arrivals, service, lanes, handoffs(p, w, roles, costs, link)
                    )
                    tag = dict(workload=w, layout="/".join(roles), width=k, link=link)
                    by_config[w, tag["layout"], k, link] = front
                    scores.append(
                        dict(
                            **tag,
                            target=tdev,
                            draft=ddev,
                            draft_prefill=dp,
                            target_prefill=tp,
                            lanes=lanes,
                            occupied_lane_pct=occupied,
                            acceptance_source=mode,
                            acceptance_prompts=len(choices),
                            ar_equal=sum(r["parity"] is True for r in choices),
                            ar_compared=sum(r["parity"] is not None for r in choices),
                            isolated_tpot_ms=median(
                                (duration - first) / (p["osl"] - 1)
                                for first, duration in service
                            ),
                            **results,
                        )
                    )
                    curves.extend(dict(**tag, ttft_ms=a, tpot_ms=b) for a, b in front)
    # An SD layout qualifies if at least one point on its exact 90% frontier
    # survives the union within a workload, verifier, study and link control.
    groups = defaultdict(list)
    for s in scores:
        s["study"] = (
            "AR"
            if not s["width"]
            else (
                "split-prefill"
                if s["draft_prefill"] != s["layout"].split("/")[3]
                else "SD"
            )
        )
        s["pareto_links"] = []
        s["parity_pareto_links"] = []
        tp, v, dp, d = s["layout"].split("/")
        screened = (
            s["acceptance_source"] == "matching devices"
            and technology(tp) == technology(v)
            and technology(dp) == technology(d)
            and s["ar_equal"] == s["ar_compared"] == s["acceptance_prompts"] > 0
        )
        if not s["width"]:
            continue
        local = len({technology(c) for c in s["layout"].split("/") if c}) == 1
        for link in LINKS if local else [s["link"]]:
            groups[s["workload"], s["target"], s["study"], link, "pareto_links"].append(
                s
            )
            if screened:
                groups[
                    s["workload"], s["target"], s["study"], link, "parity_pareto_links"
                ].append(s)
    for (*_, link, field), group in groups.items():
        owners = defaultdict(list)
        for s in group:
            for a, b in by_config[s["workload"], s["layout"], s["width"], s["link"]]:
                owners[a, b].append(s)
        best = float("inf")
        for (a, b), owners_at_point in sorted(owners.items()):
            if b < best:
                best = b
                for s in owners_at_point:
                    if link not in s[field]:
                        s[field].append(link)
    for s in scores:
        s["pareto_links"] = " ".join(s["pareto_links"])
        s["parity_pareto_links"] = " ".join(s["parity_pareto_links"])
    write_table(RESULTS / "verification/spec-scores.csv", scores)
    write_table(RESULTS / "verification/spec-frontiers.csv.gz", curves)
    replay_ssd(scores, costs, corpus)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--pack",
        type=Path,
        help="scratch directory of actual stage samples and native request JSONLs",
    )
    args = ap.parse_args()
    if args.pack:
        candidates(args.pack)
    run()
