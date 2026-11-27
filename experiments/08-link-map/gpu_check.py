"""Stage 2: the real-A100 runs beside the stage 1 predictions, with their instrument checks.

Reads the outputs of drafter_gpu.py and cache_gpu.sh; writes results/gpu_drafter.csv,
results/gpu_cache.csv and results/cache_curve.csv (the calculator's attainment against
bandwidth at the tested rates, for the figure). CPU only. See CARD.md.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=. python experiments/08-link-map/gpu_check.py \
        --drafter ~/andrew/link-map-gpu/drafter --cache results
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "07-link-goodput"))
import sweep as goodput07  # noqa: E402
from drafter import load, parts, replay, summary  # noqa: E402
from drafter_gpu import POINTS  # noqa: E402
from sim.link import KV_BYTES_PER_TOKEN, Link  # noqa: E402

CACHE_RUNS = {"B": (9.5, 570, (2, 2)), "C": (10.68, 641, (3, 1))}     # rate, requests, split
median = statistics.median


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def drafter(out):
    rows_out = []
    print("drafter side: decode ms per token, median of ten requests")
    for work in "ABC":
        greedy_rows = sorted(read(out / work / "greedy-raw.jsonl"), key=lambda r: r["rid"])
        greedy = median(p["decode"] / p["tokens"] for p in parts(greedy_rows))
        basis = parts(load(work, "selected", "sd"))
        measured = {}
        for rt in POINTS[work]:
            rows = sorted(read(out / work / f"drafting-rt{rt:g}-raw.jsonl"), key=lambda r: r["rid"])
            assert len(rows) == 10 and all(r["matches_reference"] for r in rows + greedy_rows)
            assert all(r["link_map_round_trip_ms"] == rt for r in rows)
            got = parts(rows)
            assert [p["calls"] for p in got] == [p["calls"] for p in basis], "rounds differ from Gabe's run"
            lane = [e for r in rows for e in r["stage_events"] if e["op"] in ("propose", "verify")]
            draft = median(e["service_ms"] - rt for e in lane if e["op"] == "propose")
            verify = median(e["service_ms"] for e in lane if e["op"] == "verify")
            measured[rt] = median(p["decode"] / p["tokens"] for p in got)
            predicted = summary(basis, replay(basis, Link(10, rt / 2e3)))["ms_per_token"]
            rows_out.append(dict(workload=work, round_trip_ms=rt, measured_ms_per_token=f"{measured[rt]:.3f}",
                                 predicted_ms_per_token=f"{predicted:.3f}", greedy_ms_per_token=f"{greedy:.3f}",
                                 draft_compute_ms=f"{draft:.3f}", verify_compute_ms=f"{verify:.3f}"))
            print(f"   {work} round trip {rt:5.1f} ms: measured {measured[rt]:6.2f}, predicted {predicted:6.2f} "
                  f"({100 * (measured[rt] / predicted - 1):+.1f}%), greedy {greedy:.2f}; "
                  f"draft compute {draft:.2f} ms, verify {verify:.2f} ms per round")
        below, above = (max(rt for rt in measured if measured[rt] < greedy),
                        min(rt for rt in measured if measured[rt] >= greedy))
        even = below + (greedy - measured[below]) * (above - below) / (measured[above] - measured[below])
        print(f"   {work} measured break-even {even:.1f} ms round trip (between the points at {below:g} and {above:g})")
        rows_out.append(dict(workload=work, round_trip_ms="break-even", measured_ms_per_token=f"{even:.2f}"))
    return rows_out


def cache(results, workloads):
    rows_out, curve = [], []
    print("cache side: attainment at the colocated goodput rate")
    for work, (rate, count, split) in CACHE_RUNS.items():
        w = workloads[work]
        seconds = KV_BYTES_PER_TOKEN * w.prompt_len * 8
        for b in [x / 2 for x in range(20, 81)]:
            row = w.evaluate(rate, 1234, ("fifo", b, goodput07.LATENCY_S), split=split, count=count)
            curve.append(dict(workload=work, bandwidth_gbps=b, attainment_pct=f"{row['attainment_pct']:.2f}"))
        for path in sorted(Path(results).glob(f"linkmap-{work}-*.jsonl")):
            header, *records = read(path)
            name = path.stem.removeprefix(f"linkmap-{work}-")
            ok = sum(r["ttft"] <= w.ttft_slo and r["tpot"] <= w.tpot_slo for r in records)
            late = header["config"]["sim"].get("late", {})     # control messages that arrived after they were due
            assert len(records) == count
            if name == "on-node":
                bandwidth, latency, predicted, spacing = "", "", "", ""
            else:
                bandwidth, latency = (float(x.rstrip("gbpms")) for x in name.split("-"))
                predicted = w.evaluate(rate, 1234, ("fifo", bandwidth, latency / 1e3), split=split,
                                       count=count)["attainment_pct"]
                # The pipe carries one cache at a time. `transfer_end_t` is when the decode loop
                # noticed a delivery, up to one decode step late, so single gaps can read short;
                # the busiest 50 consecutive deliveries cannot beat the pipe's capacity.
                ends = sorted(r["transfer_end_t"] for r in records)
                one = seconds / (bandwidth * 1e9)
                spacing = min((b - a) / 50 for a, b in zip(ends, ends[50:])) / one
            rows_out.append(dict(
                workload=work, bandwidth_gbps=bandwidth, latency_ms=latency, attainment_pct=f"{100 * ok / count:.2f}",
                predicted_pct=f"{predicted:.2f}" if predicted != "" else "",
                ttft_fails=sum(r["ttft"] > w.ttft_slo for r in records),
                tpot_fails=sum(r["tpot"] > w.tpot_slo for r in records),
                tpot_p90_ms=f"{sorted(r['tpot'] for r in records)[int(0.9 * count)] * 1e3:.2f}",
                busiest_50_deliveries_spacing_in_transfer_times=f"{spacing:.3f}" if spacing != "" else "",
                late_messages=sum(v["count"] for v in late.values()),
                latest_message_ms=f"{1e3 * max((v['max_s'] for v in late.values()), default=0.0):.3f}"))
            print(f"   {work} {name:16s}: measured {100 * ok / count:5.1f}%"
                  + (f", predicted {predicted:5.1f}%, busiest 50 deliveries {spacing:.3f} transfer times apart"
                     if predicted != "" else " (every worker on one site)"))
    print(f"   control messages that arrived late, all runs: {sum(r['late_messages'] for r in rows_out)}, "
          f"the latest by {max(float(r['latest_message_ms']) for r in rows_out):.3f} ms")
    return rows_out, curve


def write(name, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(HERE / "results" / name, "w", newline="") as f:
        out = csv.DictWriter(f, fields)
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drafter", type=Path, required=True, help="output directory of drafter_gpu.py")
    ap.add_argument("--cache", type=Path, default=Path("results"), help="directory holding linkmap-*.jsonl")
    args = ap.parse_args()
    write("gpu_drafter.csv", drafter(args.drafter.expanduser()))
    points, curve = cache(args.cache, goodput07.load_workloads())
    write("gpu_cache.csv", points)
    write("cache_curve.csv", curve)
