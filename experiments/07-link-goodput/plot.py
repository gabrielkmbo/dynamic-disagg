"""Redraw the figure from results/goodput.csv.

    ~/andrew/plot-venv/bin/python experiments/07-link-goodput/plot.py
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
COLOURS = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}       # categorical slots 1 to 3
NAMES = {"A": "short prompt, long answer", "B": "long prompt, medium answer",
         "C": "long prompt, short answer"}
MEASURED = {"A": 5.591 / 6.635, "B": 12.234 / 9.500, "C": 18.320 / 10.681}   # Jan, real GPUs, fast link
REAL_LINKS = [(0.36, "one SSH stream\n(measured)", "left"),      # Gabe's real KV transfers
              (7.35, "32 SSH tunnels\n(benchmark)", "center")]   # throughput benchmark, no serving code
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def load():
    """{workload: (bandwidths, median ratio, lowest, highest)} across seeds."""
    ratios = defaultdict(lambda: defaultdict(list))
    with open(HERE / "results/goodput.csv") as f:
        for r in csv.DictReader(f):
            if not r["note"]:
                ratios[r["workload"]][float(r["bandwidth_gbps"])].append(float(r["ratio"]))
    curves = {}
    for workload, by_bandwidth in ratios.items():
        xs = sorted(by_bandwidth)
        curves[workload] = (xs, [statistics.median(by_bandwidth[x]) for x in xs],
                            [min(by_bandwidth[x]) for x in xs], [max(by_bandwidth[x]) for x in xs])
    return curves


def crossing(xs, ys, level=1.0):
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if y0 < level <= y1:
            return x0 + (level - y0) * (x1 - x0) / (y1 - y0)


if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    curves = load()
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.axhline(1.0, color=TEXT, lw=1.6)
    ax.text(0.9, 1.04, "colocated", color=TEXT, fontsize=11, va="bottom")
    for workload in "ABC":
        xs, mid, low, high = curves[workload]
        colour = COLOURS[workload]
        ax.fill_between(xs, low, high, color=colour, alpha=0.13, lw=0)
        ax.plot(xs, mid, color=colour, lw=2.6, solid_capstyle="round")
        ax.plot([112], [MEASURED[workload]], "o", ms=7, mfc="white", mec=TEXT, mew=1.4,
                clip_on=False, zorder=6)
        ax.text(128, mid[-1], workload, color=TEXT, fontsize=12, fontweight="bold", va="center",
                clip_on=False)
        ax.text(160, mid[-1], NAMES[workload], color=MUTED, fontsize=9, va="center", clip_on=False)
        x = crossing(xs, mid)
        if x:
            ax.plot([x], [1.0], "o", ms=9, color=colour, mec="white", mew=2, zorder=5)
            left = workload == "B"
            ax.text(x * (0.93 if left else 1.07), 1.06 if left else 0.80, f"{round(x):d}", color=TEXT,
                    fontsize=12, fontweight="bold", va="bottom" if left else "top",
                    ha="right" if left else "left")
            print(f"{workload} crosses colocated at {x:.1f} Gb/s; flat level {mid[-1]:.2f}")
        else:
            print(f"{workload} never crosses colocated; flat level {mid[-1]:.2f}")
    for x, label, align in REAL_LINKS:
        ax.plot([x] * 2, [0, 1.42], color=MUTED, lw=1, zorder=1)
        ax.text(x, 1.45, label, ha=align, va="bottom", color=TEXT, fontsize=9, linespacing=1.15)
    ax.plot([0.345], [1.88], "o", ms=7, mfc="white", mec=TEXT, mew=1.4)
    ax.text(0.39, 1.88, "measured on real GPUs, on-node link (beyond this axis)", color=MUTED,
            fontsize=9, va="center")
    ax.set_xscale("log")
    ax.set_xlim(0.3, 100)
    ax.set_xticks([0.3, 1, 3, 10, 30, 100])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_ylim(0, 2.0)
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Sustainable request rate, split ÷ colocated")
    ax.set_xlabel("Link bandwidth (Gb/s)")
    fig.savefig(HERE / "figures/goodput.png")
