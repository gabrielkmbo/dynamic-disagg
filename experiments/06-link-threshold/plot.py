"""Redraw both figures from results/runs.csv.

    ~/andrew/plot-venv/bin/python experiments/06-link-threshold/plot.py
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
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
TARGET = 90.0
COLOCATED = 87.42                            # Jan's measured colocated run, C shape, 11 req/s
PREDICTED = (28.0, 32.0)                     # agreed before running, see CARD.md

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white", "legend.frameon": False,
})


def load():
    """{(sharing, latency_ms): {seed: [(bandwidth, attainment)]}} for the swept runs."""
    series = defaultdict(lambda: defaultdict(list))
    with open(HERE / "results/runs.csv") as f:
        for r in csv.DictReader(f):
            if r["bandwidth_gbps"] and not r["run"].startswith("check"):
                series[r["sharing"], float(r["latency_ms"])][int(r["seed"])].append(
                    (float(r["bandwidth_gbps"]), float(r["attainment_pct"])))
    return {k: {s: sorted(v) for s, v in seeds.items()} for k, seeds in series.items()}


def summary(seeds):
    """Bandwidths, and the median, lowest and highest attainment across seeds."""
    columns = defaultdict(list)
    for points in seeds.values():
        for bandwidth, attainment in points:
            columns[bandwidth].append(attainment)
    xs = sorted(columns)
    return (xs, [statistics.median(columns[x]) for x in xs],
            [min(columns[x]) for x in xs], [max(columns[x]) for x in xs])


def crossing(xs, ys, level=TARGET):
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if y0 < level <= y1:
            return x0 + (level - y0) * (x1 - x0) / (y1 - y0)


def frame(ax, title, context):
    ax.set_ylim(0, 102)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.set_ylabel("Requests meeting both latency limits")
    ax.set_xlabel("Link bandwidth between prefill and decode (Gb/s)")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=24)
    ax.text(0, 1.03, context, transform=ax.transAxes, color=MUTED, fontsize=9, va="bottom")


def crossing_figure(data):
    """The card's sketch: the split starts below colocated and rises past it."""
    xs, mid, _, _ = summary(data["fifo", 0.05])
    x = crossing(xs, mid, COLOCATED)
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    above = [max(y, COLOCATED) for y in mid]
    ax.fill_between(xs, COLOCATED, above, where=[v >= x for v in xs], color=BLUE, alpha=0.13, lw=0,
                    interpolate=True)
    ax.axhline(COLOCATED, color=TEXT, lw=1.6)
    ax.text(1.06, COLOCATED + 2.5, "colocated", color=TEXT, fontsize=11, va="bottom")
    ax.plot(xs, mid, color=BLUE, lw=2.6, solid_capstyle="round")
    ax.text(1.06, 4, "split prefill / decode", color=TEXT, fontsize=11, va="bottom")
    ax.plot([x], [COLOCATED], "o", ms=9, color=BLUE, mec="white", mew=2, zorder=5)
    ax.text(x * 0.93, COLOCATED - 5, f"{round(x):d} Gb/s", ha="right", va="top", color=TEXT,
            fontsize=13, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(1, 100)
    ax.set_xticks([1, 3, 10, 30, 100])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 50, 100])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Requests served in time")
    ax.set_xlabel("Link bandwidth (Gb/s)")
    fig.savefig(HERE / "figures/crossing.png")
    plt.close(fig)
    return x


def threshold_figure(data):
    near, far = data["fifo", 0.05], data["fifo", 16.6]
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.axvspan(*PREDICTED, color="#f2f2f2", lw=0)
    ax.text(sum(PREDICTED) / 2, 3, "predicted", ha="center", va="bottom", color=MUTED, fontsize=9)
    for points in near.values():
        ax.plot(*zip(*points), color=BLUE, lw=1, alpha=0.28, solid_capstyle="round")
    xs, mid, _, _ = summary(near)
    ax.plot(xs, mid, color=BLUE, lw=2.2, label="50 µs latency (same site)")
    xf, midf, _, _ = summary(far)
    ax.plot(xf, midf, color=ORANGE, lw=2.2, dashes=(3, 3), label="16.6 ms latency (33 ms round trip)")
    ax.axhline(TARGET, color=MUTED, lw=1)
    ax.text(22.3, TARGET + 1.5, "90% target", color=MUTED, fontsize=9, va="bottom")
    ax.axhline(COLOCATED, color="#444444", lw=1.2, dashes=(5, 2))
    ax.text(39.8, COLOCATED - 2.5, "colocated, measured: 87%", color=TEXT, fontsize=9,
            ha="right", va="top")
    x = crossing(xs, mid)
    ax.plot([x], [TARGET], "o", ms=8, color=BLUE, mec="white", mew=2, zorder=5)
    ax.annotate(f"{x:.1f} Gb/s", (x, TARGET), xytext=(32.4, 68), textcoords="data",
                ha="left", va="center", color=TEXT, fontsize=11, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=1, shrinkA=2, shrinkB=6))
    ax.text(24.2, 30, "thin lines:\nfive arrival seeds", color=MUTED, fontsize=9, ha="right")
    ax.set_xlim(22, 40)
    ax.set_xticks(range(22, 41, 2))
    frame(ax, "Splitting prefill and decode needs a 30 Gb/s link;\ndistance does not change that",
          "Workload C at 11.5 requests/s, two prefill and two decode A100s, one shared link")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.08), fontsize=9, handlelength=2.6)
    fig.savefig(HERE / "figures/threshold.png")
    plt.close(fig)
    return x


def sharing_figure(data):
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    marks = {}
    for key, colour, label in ((("independent", 0.05), ORANGE, "each transfer has its own path"),
                               (("fifo", 0.05), BLUE, "all transfers share one link")):
        xs, mid, _, _ = summary(data[key])
        ax.plot(xs, mid, color=colour, lw=2.2, label=label)
        marks[key[0]] = crossing(xs, mid)
        ax.plot([marks[key[0]]], [TARGET], "o", ms=8, color=colour, mec="white", mew=2, zorder=5)
    ax.axhline(TARGET, color=MUTED, lw=1)
    ax.text(1.05, TARGET + 1.5, "90% target", color=MUTED, fontsize=9, va="bottom")
    ax.annotate("", (marks["fifo"] / 1.08, 60), (marks["independent"] * 1.08, 60),
                arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1))
    ratio = marks["fifo"] / marks["independent"]
    ax.text((marks["fifo"] * marks["independent"]) ** 0.5, 63, f"{ratio:.1f}× more link",
            ha="center", color=TEXT, fontsize=10, fontweight="bold")
    for x, name in ((7.35, "32 SSH tunnels"), (100, "100 Gb/s fabric")):
        ax.plot([x], [0], marker="^", ms=9, color=TEXT, clip_on=False, zorder=6)
        ax.text(x, 6, name, ha="right" if x == 100 else "center", color=TEXT, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(1, 100)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    frame(ax, "How transfers share the link decides how much link is needed",
          "Workload C at 11.5 requests/s, two prefill and two decode A100s, median of five seeds")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.42), fontsize=9, handlelength=2.2)
    fig.savefig(HERE / "figures/sharing.png")
    plt.close(fig)
    return marks


if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    data = load()
    print("crosses colocated at:", round(crossing_figure(data), 2), "Gb/s")
    print("threshold, shared link, 50 µs:", round(threshold_figure(data), 2), "Gb/s")
    print("thresholds by sharing rule:", {k: round(v, 2) for k, v in sharing_figure(data).items()})
