"""Replay the ten measured arrivals using isolated compute and independent transport probes.

The verifier host drives the real protocol. Controls and KV measured on different
clocks are never subtracted; both calibration and scoring use round-trip durations.
Counterfactual links replace only cross-host communication. All compute inputs come
from isolated exact-greedy experiments, independently of the loaded traces.
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from exact_replay import Corpus, checked_samples, role_slots
from score import HERE, presets, summarize, write_table
from spec_replay import DRAFT_KV, TARGET_KV, arrival_trace, wire
from transport import LINKS, delay_ms


class Protocol:
    def __init__(self, rows):
        self.control = {}
        self.bulk = {}
        for r in rows:
            if r["case"] == "controls":
                self.control[r["op"]] = median(r["rtt_ms"])
        for op in ("import", "export"):
            a, b = sorted(
                (r for r in rows if r["op"] == op and r["case"].startswith("fit-")),
                key=lambda r: r["body_bytes"],
            )
            slope = (median(b["rtt_ms"]) - median(a["rtt_ms"])) / (
                b["body_bytes"] - a["body_bytes"]
            )
            if slope <= 0:
                raise ValueError("bulk calibration has a nonpositive slope")
            self.bulk[op] = median(a["rtt_ms"]) - a["body_bytes"] * slope, slope

    def rpc(self, link, op="propose"):
        if link == "framed-ssh":
            return self.control[op]
        return 2 * delay_ms(link, 16)

    def handoff(self, link, src, dst, size):
        if src == dst:
            return wire(src + ".0", dst + ".1", "intra", size)
        if link == "framed-ssh":
            base, slope = self.bulk["import" if src == "G" else "export"]
            return max(0.0, base + size * slope)
        return delay_ms(link, size) + delay_ms(link, 8)


def decode(corpus, protocol, w, mode, link, remote, sample, durations):
    rounds = sample["rounds"]
    propose = protocol.rpc(link) if remote else 0.0
    forecast = protocol.rpc(link, "forecast") if remote else 0.0
    resolve = protocol.rpc(link, "resolve") if remote else 0.0
    elapsed = 0.0
    for i, (width, _, _, _, calls, hit) in enumerate(rounds):
        draft, verify = durations[i]
        if width:
            elapsed += draft + propose
        elapsed += verify
        if mode == "ssd":
            # Frozen physical runner evaluates the host predictor before dispatching
            # the two async tasks, including requests where it ultimately abstains.
            elapsed += calls * corpus.ngram[w]
            if hit is not None and i + 1 < len(rounds):
                next_draft = durations[i + 1][0]
                elapsed += max(0.0, forecast + next_draft - verify) + resolve
                if hit:
                    elapsed -= next_draft + propose
    return elapsed


def simulate(corpus, protocol, w, p, arch, slots, mode, link):
    pfree = [0.0] * 4
    turn = 0.0
    v = slots[3]
    rpc = protocol.rpc(link) if len(set(slots)) > 1 else 0.0
    rows, flags = [], set()
    for rid, due in enumerate(arrival_trace(dict(p, n=10))):
        ids = role_slots(arch, 0, rid)
        tp, dp, d, _ = ids
        chips = tuple(slots[i] for i in ids)
        group, flag = corpus.source(w, chips, "SD", False, seed=p["seed"] + rid)
        if not group:
            raise ValueError(f"missing compute profile for {w}/{slots}/{rid}")
        sample = group[0]
        flags.add(flag)
        tpf, dpf, costs = corpus.stage_costs(w, slots, ids, sample)
        first = max(due, pfree[tp]) + tpf + (rpc if slots[tp] != v else 0.0)
        draft_at = (
            max(due, turn if dp == d else pfree[dp])
            + dpf
            + (rpc if slots[dp] != v else 0.0)
        )
        transfers = [(first, tp, 3, TARGET_KV)]
        if dp != d:
            transfers.append((draft_at, dp, d, DRAFT_KV))
        # The pinned lane admits one request at a time. All handoffs share a lock
        # per directed route on both endpoints of the physical runner.
        routes = {}
        ready = max(first, draft_at, turn)
        for at, src, dst, unit in sorted(transfers):
            path = slots[src], slots[dst]
            end = max(at, turn, routes.get(path, 0.0)) + protocol.handoff(
                link, *path, unit * p["isl"]
            )
            if path[0] == path[1] and path[0] != v:
                end += rpc  # coordinator invokes a remote device-to-device copy
            routes[path] = end
            pfree[src] = end + (rpc if slots[src] != v else 0.0)  # source evict
            ready = max(ready, pfree[src])
        networked_draft = slots[d] != v
        elapsed = decode(
            corpus, protocol, w, mode, link, networked_draft, sample, costs
        )
        last = ready + elapsed
        turn = last + (rpc if networked_draft else 0.0)  # final remote eviction
        rows.append(
            dict(rid=rid, ttft_ms=first - due, tpot_ms=(last - first) / (p["osl"] - 1))
        )
    result, _ = summarize(rows, p["ttft"], p["tpot"])
    return result, "|".join(sorted(flags))


def run(args):
    with args.probe.open() as f:
        probes = list(map(json.loads, f))
    protocol = Protocol(probes)
    corpus = Corpus(checked_samples([args.profiles]))
    params = presets()
    with args.measured.open() as f:
        observed = list(csv.DictReader(f))
    results = []
    for r in observed:
        w, layout, slots, mode = (
            r["workload"],
            r["architecture"],
            r["slots"],
            r["mode"].lower(),
        )
        links = ("intra",) if len(set(slots)) == 1 else (*LINKS, "framed-ssh")
        for link in links:
            model, flag = simulate(
                corpus, protocol, w, params[w], layout, slots, mode, link
            )
            row = dict(
                workload=w,
                architecture=layout,
                slots=slots,
                mode=mode,
                link=link,
                qualification=flag,
                measured_status=r["status"],
                pred_slo_passes=model["slo_passes"],
            )
            for metric in ("ttft", "tpot"):
                col = "joint90_" + metric + "_ms"
                pred = model[col]
                measured = float(r[col]) if r["status"] == "measured" else None
                row["pred_" + metric + "_ms"] = round(pred, 3)
                row["measured_" + metric + "_ms"] = (
                    round(measured, 3) if measured is not None else ""
                )
                actual_link = link in ("framed-ssh", "intra")
                row[metric + "_error_pct"] = (
                    round(100 * (pred / measured - 1), 2)
                    if actual_link and measured
                    else ""
                )
            results.append(row)
    write_table(args.out, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, default=HERE / "exact-native.jsonl.gz")
    parser.add_argument("--probe", type=Path, default=HERE / "serving-link.jsonl")
    parser.add_argument("--measured", type=Path, default=HERE / "measured-serving.csv")
    parser.add_argument("--out", type=Path, default=HERE / "matched-replay.csv.gz")
    run(parser.parse_args())
