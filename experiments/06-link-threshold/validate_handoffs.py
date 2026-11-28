"""Check `latency + bytes / bandwidth` against Gabe's physical cross-host KV handoffs.

Fits the line on workloads B and C and tests it on workload A, which has smaller
caches. Reads his completed traces; writes nothing outside this directory.

    python3 experiments/06-link-threshold/validate_handoffs.py [--open-a]
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

TRACES = Path("/home/team2/gabe/physical-serving-runs/mixed-20261126/completed")
ROUND_TRIP_MS = 33.2          # measured control round trip; the model's fixed latency


def handoffs(workload):
    """{(direction, role): [(bytes, ms, file, rid)]} for transfers that crossed hosts."""
    groups = defaultdict(list)
    for path in sorted(TRACES.glob(f"*-{workload}-*.jsonl")):
        for row in map(json.loads, path.read_text().splitlines()):
            tp, second, drafter, verifier = row["slots"]
            paths = [("target", tp, verifier)]
            if row["architecture"] == "split-draft":
                paths.append(("draft", second, drafter))
            for role, src, dst in paths:
                size, ms = row[f"{role}_kv_bytes"], row[f"{role}_kv_ms"]
                if src != dst and size:
                    groups[f"{src}->{dst}", role].append((size, ms, path.name, row["rid"]))
    return groups


def medians(groups):
    return {key: (rows[0][0], statistics.median(r[1] for r in rows), len(rows),
                  len({r[2] for r in rows})) for key, rows in groups.items()}


def gbps(size, ms):
    return size * 8 / ((ms - ROUND_TRIP_MS) / 1000) / 1e9


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--open-a", action="store_true", help="read workload A and score the prediction")
    args = ap.parse_args()
    fit = {}
    print("fitted on B and C (median handoff per group):")
    for w in "BC":
        for (direction, role), (size, ms, n, files) in sorted(medians(handoffs(w)).items()):
            fit.setdefault(direction, []).append((size, ms))
            print(f"  {w} {direction} {role:6s} {size / 1e6:6.1f} MB  {ms:7.0f} ms  "
                  f"{gbps(size, ms):.3f} Gb/s  ({n} transfers, {files} files)")
    line = {}
    for direction, points in sorted(fit.items()):
        rates = [gbps(size, ms) for size, ms in points]
        line[direction] = statistics.mean(rates)
        print(f"  {direction}: bandwidth {line[direction]:.3f} Gb/s "
              f"(groups range {min(rates):.3f} to {max(rates):.3f}, "
              f"spread {100 * (max(rates) - min(rates)) / line[direction]:.0f}%)")
    sizes = {"target": 147456 * 576, "draft": 114688 * 576}
    print("prediction for A from the line:")
    predicted = {}
    for direction, rate in line.items():
        for role, size in sizes.items():
            predicted[direction, role] = ROUND_TRIP_MS + size * 8 / rate / 1e6
            print(f"  A {direction} {role:6s} {size / 1e6:6.1f} MB  {predicted[direction, role]:7.0f} ms")
    if args.open_a:
        print("measured on A:")
        groups = handoffs("A")
        for key, (size, ms, n, files) in sorted(medians(groups).items()):
            first = statistics.median(r[1] for r in groups[key] if r[3] == 0)
            print(f"  A {key[0]} {key[1]:6s} {size / 1e6:6.1f} MB  {ms:7.0f} ms  "
                  f"{100 * (ms / predicted[key] - 1):+5.1f}% vs line  "
                  f"first request only {first:7.0f} ms ({100 * (first / predicted[key] - 1):+5.1f}%)  "
                  f"({n} transfers, {files} files)")
