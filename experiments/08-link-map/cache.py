"""Does latency move the bandwidth a prefill/decode split needs?

Reruns experiment 07's goodput search near each workload's crossing with a longer
one-way latency. The 50 us series is experiment 07's own results; one point per
workload is recomputed here to confirm the two agree. CPU only. See CARD.md.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=. nice -n 19 python experiments/08-link-map/cache.py
"""

import csv
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GOODPUT = HERE.parent / "07-link-goodput"
sys.path.insert(0, str(GOODPUT))
import sweep as goodput07  # noqa: E402  (experiment 07's search, unchanged)

LATENCIES_S = [16.6e-3, 100e-3]
NEAR = {"A": [3, 4, 5, 7, 100], "B": [14, 17, 20, 23, 26, 29], "C": [23, 26, 29, 32, 36, 40]}
FIELDS = ["workload", "bandwidth_gbps", "latency_ms", "seed", "goodput_rps", "colocated_rps", "ratio", "source"]


def earlier():
    """Experiment 07's results at 50 us, as {(workload, bandwidth, seed): goodput}."""
    with open(GOODPUT / "results/goodput.csv") as f:
        return {(r["workload"], float(r["bandwidth_gbps"]), int(r["seed"])): float(r["goodput_rps"])
                for r in csv.DictReader(f) if r["sharing"] == "fifo"}


def crossing(points):
    """Bandwidth at which the mean ratio reaches 1.0, by linear interpolation; None if it never does."""
    points = sorted(points)
    for (b0, r0), (b1, r1) in zip(points, points[1:]):
        if r0 < 1.0 <= r1:
            return b0 + (1.0 - r0) * (b1 - b0) / (r1 - r0)
    return None


def main():
    (HERE / "results").mkdir(exist_ok=True)
    workloads, before, began = goodput07.load_workloads(), earlier(), time.time()
    nothing = lambda row: None
    print("check 4: recomputed at 50 us against experiment 07 (seed 1234)")
    for name, w in workloads.items():
        b = NEAR[name][2]
        got = w.goodput(1234, ("fifo", float(b), goodput07.LATENCY_S), nothing)["goodput_rps"]
        print(f"   {name} at {b} Gb/s: experiment 07 {before[name, float(b), 1234]:.4f}, here {got:.4f}")
    with open(HERE / "results/cache.csv", "w", newline="") as f:
        out = csv.DictWriter(f, FIELDS)
        out.writeheader()
        for name, w in workloads.items():
            for b in NEAR[name]:
                for seed in goodput07.SEEDS:
                    out.writerow(dict(workload=name, bandwidth_gbps=b, latency_ms=0.05, seed=seed,
                                      goodput_rps=f"{before[name, float(b), seed]:.4f}", colocated_rps=w.colocated,
                                      ratio=f"{before[name, float(b), seed] / w.colocated:.4f}",
                                      source="experiment 07"))
                for latency in LATENCIES_S:
                    for seed in goodput07.SEEDS:
                        got = w.goodput(seed, ("fifo", float(b), latency), nothing)["goodput_rps"]
                        out.writerow(dict(workload=name, bandwidth_gbps=b, latency_ms=latency * 1e3, seed=seed,
                                          goodput_rps=f"{got:.4f}", colocated_rps=w.colocated,
                                          ratio=f"{got / w.colocated:.4f}", source="this run"))
                f.flush()
            print(f"{name} done at {time.time() - began:.0f} s", flush=True)
    with open(HERE / "results/cache.csv") as f:
        rows = list(csv.DictReader(f))
    print("split goodput / colocated, mean of five seeds [lowest, highest seed], and the crossing of 1.0")
    for name in workloads:
        for latency in sorted({float(r["latency_ms"]) for r in rows}):
            by = {}
            for r in rows:
                if r["workload"] == name and float(r["latency_ms"]) == latency:
                    by.setdefault(float(r["bandwidth_gbps"]), []).append(float(r["ratio"]))
            mean = {b: statistics.mean(v) for b, v in by.items()}
            x = crossing(mean.items())
            lo, hi = (crossing([(b, f(v)) for b, v in by.items()]) for f in (max, min))
            ends = f"{x:.1f} Gb/s [{lo:.1f}, {hi:.1f}]" if x and lo and hi else (f"{x:.1f} Gb/s" if x else "never")
            print(f"   {name} {latency:6.2f} ms: " + " ".join(f"{b:g}:{m:.2f}" for b, m in sorted(mean.items()))
                  + f"   crosses at {ends}")


if __name__ == "__main__":
    main()
