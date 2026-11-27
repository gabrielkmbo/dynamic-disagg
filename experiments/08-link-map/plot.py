"""Draw the link map from results/.

    ~/andrew/plot-venv/bin/python experiments/08-link-map/plot.py
"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
CACHE, DRAFTER = "#257de0", "#f47230"            # categorical slots 1 and 2, as in experiments 06 and 07
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {"A": "short prompt, long answer", "B": "long prompt, medium answer",
         "C": "long prompt, short answer"}
SSH = (0.36, 16.6)                               # one SSH stream: measured KV rate, half the measured round trip
ON_NODE = (674.0, 0.145)                         # the link the real four-A100 runs used
X_RANGE, Y_RANGE = (0.1, 1000.0), (0.1, 100.0)
SPREAD_X = 45.0                                  # where the request-spread bar is drawn

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def rows(name):
    with open(HERE / "results" / name) as f:
        return list(csv.DictReader(f))


def cache_lines():
    """{workload: [(crossing bandwidth, one-way latency ms)]} and each split's gain on a fast link."""
    ratios = defaultdict(lambda: defaultdict(list))
    for r in rows("cache.csv"):
        ratios[r["workload"], float(r["latency_ms"])][float(r["bandwidth_gbps"])].append(float(r["ratio"]))
    lines, best = defaultdict(list), defaultdict(list)
    with open(HERE.parent / "07-link-goodput/results/goodput.csv") as f:
        for r in csv.DictReader(f):                      # the fast-link level, from experiment 07
            if r["sharing"] == "fifo" and float(r["bandwidth_gbps"]) == 100:
                best[r["workload"]].append(float(r["ratio"]))
    best = {workload: statistics.mean(v) for workload, v in best.items()}
    for (workload, latency), by_bandwidth in sorted(ratios.items()):
        points = sorted((b, statistics.mean(v)) for b, v in by_bandwidth.items())
        for (b0, r0), (b1, r1) in zip(points, points[1:]):
            if r0 < 1.0 <= r1:
                lines[workload].append((b0 + (1.0 - r0) * (b1 - b0) / (r1 - r0), latency))
    return lines, best


def drafter_lines():
    """One-way break-even latency per workload: median, the middle half of requests, and against batching."""
    even = {(r["workload"], r["baseline"]): float(r["break_even_round_trip_ms"]) / 2
            for r in rows("drafter_breakeven.csv")
            if float(r["drafter_speed"]) == 1.0 and float(r["bandwidth_gbps"]) == 10 and r["break_even_round_trip_ms"]}
    spread, gain = {}, {}
    for workload in "ABC":
        each = sorted(float(r["break_even_round_trip_ms"]) / 2 for r in rows("drafter_requests.csv")
                      if r["workload"] == workload)
        spread[workload] = statistics.quantiles(each, n=4)[0], statistics.quantiles(each, n=4)[2]
        first = next(r for r in rows("drafter.csv") if r["workload"] == workload and float(r["round_trip_ms"]) == 0
                     and float(r["drafter_speed"]) == 1.0)
        gain[workload] = float(first["speedup"])
    return even, spread, gain


if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    cache, cache_gain = cache_lines()
    even, spread, drafter_gain = drafter_lines()
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.9), sharex=True, sharey=True)
    for ax, workload in zip(axes, "ABC"):
        line = even[workload, "same-chip greedy"]
        low, high = (max(v, Y_RANGE[0]) for v in spread[workload])
        ax.fill_between(X_RANGE, [Y_RANGE[0]] * 2, [line] * 2, color=DRAFTER, alpha=0.16, lw=0)
        ax.plot(X_RANGE, [line] * 2, color=DRAFTER, lw=2.4, solid_capstyle="butt")
        ax.plot(X_RANGE, [even[workload, "batched engine"]] * 2, color=DRAFTER, lw=1.2, ls=(0, (4, 3)))
        ax.plot([SPREAD_X] * 2, [low, high], color=TEXT, lw=1.4, marker="_", ms=9, mew=1.4, zorder=5)
        ax.text(1.6, line * 1.12, f"{line:.0f} ms" if line >= 10 else f"{line:.1f} ms", color=TEXT, fontsize=11,
                fontweight="bold", va="bottom")
        ax.text(0.13, 0.42, f"remote drafter pays\n(up to {drafter_gain[workload]:.1f}×)", color=TEXT,
                fontsize=9, va="center", linespacing=1.2)
        if cache[workload]:
            points = sorted(cache[workload], key=lambda p: p[1])
            xs = [points[0][0]] + [b for b, _ in points]
            ys = [Y_RANGE[0]] + [max(latency, Y_RANGE[0]) for _, latency in points]
            ax.fill_betweenx(ys, xs, [X_RANGE[1]] * len(xs), color=CACHE, alpha=0.16, lw=0)
            ax.plot(xs, ys, color=CACHE, lw=2.4, solid_capstyle="butt")
            ax.text(X_RANGE[1] * 0.8, 62, f"{xs[0]:.0f} Gb/s", color=TEXT, fontsize=11, fontweight="bold",
                    va="center", ha="right")
            ax.text(X_RANGE[1] * 0.8, 36, f"cache split pays\n(up to {cache_gain[workload]:.1f}×)", color=TEXT,
                    fontsize=9, va="center", ha="right", linespacing=1.2)
            print(f"{workload}: cache split crosses at " + ", ".join(f"{b:.1f} Gb/s at {l:g} ms" for b, l in points))
        else:
            ax.text(X_RANGE[1] * 0.8, 62, f"cache split never beats\ncolocation ({cache_gain[workload]:.2f}×)",
                    color=MUTED, fontsize=9, va="center", ha="right", linespacing=1.2)
        print(f"{workload}: drafter breaks even at {line:.1f} ms one way (middle half of requests "
              f"{spread[workload][0]:.1f} to {spread[workload][1]:.1f}; against batching "
              f"{even[workload, 'batched engine']:.1f})")
        ax.plot(*SSH, "o", ms=8, color=TEXT, mec="white", mew=1.5, zorder=6)
        ax.plot(*ON_NODE, "o", ms=8, mfc="white", mec=TEXT, mew=1.5, zorder=6)
        ax.set_title(f"{workload}   {NAMES[workload]}", loc="left", fontsize=10.5, color=TEXT, pad=8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*X_RANGE)
        ax.set_ylim(*Y_RANGE)
        ax.set_xticks([0.1, 1, 10, 100, 1000])
        ax.set_yticks([0.1, 1, 10, 100])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax.tick_params(which="minor", length=0)
        ax.set_xlabel("Link bandwidth (Gb/s)")
    axes[0].set_ylabel("One-way latency (ms)")
    axes[2].text(SSH[0] * 1.4, SSH[1] * 1.3, "one SSH stream\n(real)", color=TEXT, fontsize=8.5, va="center",
                 linespacing=1.15)
    axes[0].text(ON_NODE[0] / 1.4, ON_NODE[1] * 1.05, "on-node link\n(real)", color=TEXT, fontsize=8.5,
                 va="center", ha="right", linespacing=1.15)
    axes[0].text(SPREAD_X * 1.3, spread["A"][0] * 0.98, "middle half\nof requests", color=MUTED, fontsize=8.5,
                 va="top", linespacing=1.15)
    fig.suptitle("Cache handoff needs bandwidth; token exchange needs proximity", x=0.065, y=1.13, ha="left",
                 fontsize=14, fontweight="bold")
    fig.text(0.065, 0.955, "Where each split beats not splitting, by link, with A100s on both sides; predicted "
             "from measured compute.\nCache split: sustainable rate against colocation. Remote drafter: one "
             "stream's token speed against plain decoding\non the same chips (dashed: against the batched engine).",
             ha="left", va="bottom", fontsize=9.5, color=MUTED, linespacing=1.3)
    fig.subplots_adjust(wspace=0.16)
    fig.savefig(HERE / "figures/map.png")
