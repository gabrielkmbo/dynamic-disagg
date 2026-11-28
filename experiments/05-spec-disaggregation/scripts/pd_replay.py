"""Replay Jan's A/B/C requests from isolated, transport-free frozen engine profiles."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

from experiment_paths import RESULTS, RUNS
from score import HERE, presets, summarize, write_table
from transport import LINKS, components

sys.path.insert(0, str(HERE.parents[1]))
from constants import MODEL_REVISION
from scripts.jan_workload import apply_workload
from sim.calc import load_log, load_workload, merge, trace_hash
from sim.link import KV_BYTES_PER_TOKEN
from system.controller import arrival_times


def pack(source, output, workloads):
    """Archive the exact sim.calc inputs, reducing repeated decode samples to its median."""
    result = {}
    for w, p in presets().items():
        if w not in workloads:
            continue
        result[w] = case = {}
        trace_args = argparse.Namespace(workload=w, trace=None)
        apply_workload(trace_args)
        signature = trace_hash(load_workload(trace_args.trace, p["n"]))
        for device in ("gpu", "tpu"):
            case[device] = {}
            for role in ("prefill", "decode"):
                path = source / f"{device}-{w}-{role}.jsonl"
                header, costs = load_log(str(path), role, signature)
                if header["model_revision"] != MODEL_REVISION:
                    raise ValueError(f"{path}: checkpoint revision mismatch")
                if header["n_requests"] != p["n"] or header["seed"] != p["seed"]:
                    raise ValueError(f"{path}: workload mismatch")
                values = [
                    (*k, v) if isinstance(k, tuple) else (k, *v)
                    for k, v in sorted(costs.items())
                ]
                case[device][role] = {
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "header": header,
                    "costs": values,
                }
    with (
        output.open("wb") as f,
        gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as gz,
    ):
        gz.write(json.dumps(result, separators=(",", ":")).encode())


def replay(bundle, output):
    with gzip.open(bundle, "rt") as f:
        profiles = json.load(f)
    summaries, curves = [], []
    for w, p in presets().items():
        if w not in profiles:
            continue
        args = argparse.Namespace(workload=w, trace=None)
        apply_workload(args)
        trace = load_workload(args.trace, p["n"])
        arrivals = arrival_times(trace, p["rate"], p["seed"])
        np, nd = (1, 3) if w == "A" else (2, 2)
        for pdev in ("gpu", "tpu"):
            pf = profiles[w][pdev]["prefill"]
            prefills = {rid: (prefill, pack) for rid, prefill, pack in pf["costs"]}
            for ddev in ("gpu", "tpu"):
                dec = profiles[w][ddev]["decode"]
                slots = dec["header"]["max_slots"]
                dc = {(kind, n): v for kind, n, v in dec["costs"]}
                for link in (*LINKS, "fabric100-independent"):
                    independent = link.endswith("-independent")
                    startup, serial = components(
                        link.removesuffix("-independent"), p["isl"] * KV_BYTES_PER_TOKEN
                    )
                    last_send = 0.0

                    def finish(_prefill, _decode, tokens, posted):
                        nonlocal last_send
                        assert tokens == p["isl"]
                        start = posted if independent else max(last_send, posted)
                        last_send = start + serial / 1000
                        return last_send + startup / 1000

                    recs = merge(
                        trace,
                        arrivals,
                        [prefills] * np,
                        [dc] * nd,
                        lambda *_: 0.0,
                        slots,
                        transfer_done=finish,
                    )
                    rows = []
                    for r in recs:
                        ts = r.token_times
                        if len(ts) != p["osl"] or not (
                            r.arrival_t
                            <= ts[0]
                            <= r.transfer_start_t
                            <= r.transfer_end_t
                            <= r.admit_t
                            <= r.done_t
                        ):
                            raise ValueError(f"incomplete timeline for {w}/{r.rid}")
                        rows.append(
                            dict(
                                rid=r.rid,
                                ttft_ms=1000 * (ts[0] - r.arrival_t),
                                tpot_ms=1000 * (ts[-1] - ts[0]) / (len(ts) - 1),
                            )
                        )
                    tag = dict(workload=w, prefill=pdev, decode=ddev, link=link)
                    scores, front = summarize(rows, p["ttft"], p["tpot"])

                    def marginal(key):
                        return sorted(r[key] for r in rows)[int(0.9 * len(rows))]

                    summaries.append(
                        dict(
                            **tag,
                            prefill_replicas=np,
                            decode_replicas=nd,
                            slots=slots,
                            offered_rps=p["rate"],
                            kv_MiB=p["isl"] * KV_BYTES_PER_TOKEN / (2**20),
                            wire_ms=startup + serial,
                            offered_link_load=p["rate"] * serial / 1000,
                            observed_handoff_p50_ms=1000
                            * median(
                                r.transfer_end_t - r.transfer_start_t for r in recs
                            ),
                            ttft_p90_ms=marginal("ttft_ms"),
                            tpot_p90_ms=marginal("tpot_ms"),
                            **scores,
                        )
                    )
                    curves.extend(dict(**tag, ttft_ms=a, tpot_ms=b) for a, b in front)
    write_table(output / "pd-scores.csv", summaries)
    write_table(output / "pd-frontiers.csv.gz", curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workloads", nargs="+", choices=list("ABC"), default=list("ABC")
    )
    parser.add_argument(
        "--pack", type=Path, help="directory of original standalone measurement JSONLs"
    )
    parser.add_argument("--bundle", type=Path, default=RUNS / "communication/pd-profiles.json.gz")
    parser.add_argument("--out", type=Path, default=RESULTS / "communication")
    args = parser.parse_args()
    if args.pack:
        pack(args.pack, args.bundle, args.workloads)
    replay(args.bundle, args.out)
