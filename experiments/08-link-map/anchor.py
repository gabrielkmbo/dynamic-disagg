"""Check the token term against Gabe's real runs with the drafter across the SSH link.

Same ten requests, same sequential verifier, draft depth 5: once with all four roles
on A100s, once with the drafter on a v6e behind the link. The model says the extra
decode time is a fixed cost per drafter call. Reads Gabe's files; see CARD.md check 5.

    PYTHONPATH=. python experiments/08-link-map/anchor.py
"""

import csv
import json
import statistics
from pathlib import Path

from drafter import HERE, WORKLOADS, load

MIXED = Path("/home/team2/gabe/physical-serving-runs/true-mixed-k5/completed")
ROUND_TRIP_MS = 33.2


def mixed(workload, mode):
    lines = (MIXED / f"{workload}-GGTG-direct-frozen/raw.jsonl").read_text().splitlines()
    rows = sorted((r for r in map(json.loads, lines) if r["mode"] == mode), key=lambda r: r["rid"])
    assert [r["rid"] for r in rows] == list(range(10)) and all(r["matches_placement_ar"] for r in rows)
    return rows


def line(points):
    n, mx, my = len(points), statistics.mean(x for x, _ in points), statistics.mean(y for _, y in points)
    slope = sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x, _ in points)
    residual = sum((y - my - slope * (x - mx)) ** 2 for x, y in points)
    return slope, my - slope * mx, 1 - residual / sum((y - my) ** 2 for _, y in points), n


if __name__ == "__main__":
    decode = lambda r: r["last_ms"] - r["decode_start_ms"]
    points, null, differ = [], [], 0
    with open(HERE / "results/anchor.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["workload", "rid", "drafter_calls", "decode_all_a100_ms", "decode_across_link_ms",
                      "extra_ms", "extra_per_call_ms"])
        for w in WORKLOADS:
            for local, remote in zip(load(w, "sequential", "sd"), mixed(w, "sd")):
                # The v6e drafter proposes slightly differently in a few rounds; count the remote run's own.
                differ += local["proposed"] != remote["proposed"]
                assert abs(local["proposed"] - remote["proposed"]) <= 0.02 * local["proposed"] + 5
                calls = -(-remote["proposed"] // remote["draft_depth"]) + 2  # proposes, plus start and evict
                extra = decode(remote) - decode(local)
                points.append((calls, extra))
                out.writerow([w, local["rid"], calls, f"{decode(local):.1f}", f"{decode(remote):.1f}",
                              f"{extra:.1f}", f"{extra / calls:.2f}"])
            per_call = [e / c for c, e in points[-10:]]
            print(f"{w}: drafter calls {min(c for c, _ in points[-10:])} to {max(c for c, _ in points[-10:])}; "
                  f"extra per call median {statistics.median(per_call):.1f} ms "
                  f"[{min(per_call):.1f}, {max(per_call):.1f}]")
            for local, remote in zip(load(w, "sequential", "ar"), mixed(w, "ar")):
                null.append(100 * (decode(remote) / decode(local) - 1))
    slope, intercept, r2, n = line(points)
    print(f"{differ} of {n} requests took a different number of rounds in the two runs")
    print(f"all {n} requests: extra decode time = {slope:.1f} ms per call + {intercept:.0f} ms, R^2 {r2:.4f}")
    print(f"   of which round trip {ROUND_TRIP_MS} ms (probed), leaving {slope - ROUND_TRIP_MS:.1f} ms per call "
          f"for the slower drafter (predicted about 14)")
    print(f"null, greedy across the same two placements: decode time differs by median "
          f"{statistics.median(null):+.2f}% [{min(null):+.2f}, {max(null):+.2f}]")
