"""DRAFT figures for the review of the link model (REVIEW.md, challenge 1). Not part of the story yet.

    draft-link-rules.png   the simulated link's three rules, on the arrival times of 12 real caches
    draft-link-test.png    measured delay against modelled delay for every cache of the five steady runs
                           (the 8-stream run at 90% load is left out: Andrew, 2026-12-01; see REVIEW.md)

Both are drawn from experiment 13's committed tables (replay.csv, summary.csv). The simulated
delays are score.py's pipe: done = max(arrival + latency, previous done) + bytes / bandwidth,
which is the same as: wait until the link is free, cross in bytes / bandwidth, land one latency later.

    ~/andrew/plot-venv/bin/python experiments/link-story/pipe_draft.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from figsave import save

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "13-link-pilot" / "results"
MODEL, LAND, WAIT, ODD = "#257de0", "#a9cdf5", "#9a9a9a", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CACHE_BITS = 292552704 * 8                      # workload C's cache
RUNS = (("rerun", "16", "16 streams, evening"), ("rerun-1130", "16", "16 streams, night"),
        ("rerun-1130", "8", "8 streams, night"))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def table(folder, name):
    with open(PILOT / folder / name) as f:
        return list(csv.DictReader(f))


def run(folder, streams, heavy):
    """One queued run: (arrival, measured delay, simulated delay) per cache, and its summary row."""
    replay = [r for r in table(folder, "replay.csv") if r["streams"] == streams]
    loads = sorted({r["rho"] for r in replay})
    load = loads[-1] if heavy else loads[0]
    caches = [(float(r["arrival_s"]), float(r["measured_s"]), float(r["model_s"])) for r in replay if r["rho"] == load]
    summary = next(r for r in table(folder, "summary.csv")
                   if r["streams"] == streams and r.get("rho") and abs(float(r["rho_realised"]) - float(load)) < 0.01)
    return caches, summary


def row(ax, y, arrival, wait, cross, land, height=0.56):
    """One cache on the modelled link, from sent to received: wait, cross, latency."""
    start = arrival + wait
    if wait > 0.004 * (ax.get_xlim()[1] - ax.get_xlim()[0]) / 4:
        ax.plot([arrival, start], [y, y], color=WAIT, lw=2.2, solid_capstyle="butt", zorder=3)
    ax.plot([arrival, arrival], [y - height / 2, y + height / 2], color=TEXT, lw=1.6, zorder=4)
    ax.barh(y, cross, left=start, height=height, color=MODEL, lw=0, zorder=3)
    ax.barh(y, land, left=start + cross, height=height, color=LAND, lw=0, zorder=3)
    ax.plot([start + cross + land] * 2, [y - height / 2, y + height / 2], color=TEXT, lw=1.6, zorder=4)


def replay(arrivals, gbps, latency):
    """The three rules: wait until the link is free, cross in bytes / bandwidth, land one latency later."""
    cross, free, delays = CACHE_BITS / (gbps * 1e9), 0.0, []
    for arrival in arrivals:
        free = max(arrival, free) + cross
        delays.append(free + latency - arrival)
    return delays


def rules():
    caches, summary = run("rerun-1130", "16", heavy=True)
    caches = caches[:12]
    gbps, land = float(summary["gbps_sustained"]), float(summary["latency_ms"]) / 1e3
    cross = CACHE_BITS / (gbps * 1e9)
    fig, (key, ax) = plt.subplots(2, 1, figsize=(8.4, 4.9), gridspec_kw={"height_ratios": [1.5, 2.45], "hspace": 0.14})
    # The key is one cache, drawn to scale but enlarged, in its own box away from the time axis.
    key.set_xlim(0, 1)
    key.set_ylim(-2.3, 1.7)
    key.axis("off")
    key.add_patch(plt.Rectangle((0, 0), 1, 1, transform=key.transAxes, facecolor="#f5f5f5", edgecolor="none", zorder=0))
    key.text(0.015, 1.45, "How to read a row", color=MUTED, fontsize=9, ha="left", va="top")
    scale = 0.92
    k0, kw, kc, kl = 0.2, 0.30 * scale, cross * scale, land * scale
    row(key, 0, k0, kw, kc, kl, height=0.62)
    end = k0 + kw + kc + kl
    small = dict(color=TEXT, fontsize=9.5, linespacing=1.35)
    key.text(k0 - 0.012, 0, "sent", color=TEXT, fontsize=9.5, ha="right", va="center")
    key.text(end + 0.012, 0, "received", color=TEXT, fontsize=9.5, ha="left", va="center")
    key.text(k0 + kw / 2, -0.5, "W   waits\nfor the link", ha="center", va="top", **small)
    key.text(k0 + kw + kc / 2, -0.5, f"β·n   crosses\nbytes ÷ bandwidth\n{cross:.2f} s here", ha="center", va="top", **small)
    key.text(k0 + kw + kc + 0.008, -0.5, f"α   latency\n{1e3 * land:.0f} ms here", ha="left", va="top", **small)
    key.plot([k0, k0, end, end], [0.62, 0.8, 0.8, 0.62], color=TEXT, lw=1.1)
    key.text((k0 + end) / 2, 0.9, "delay  T = W + α + β·n", color=TEXT, fontsize=10, fontweight="bold", ha="center", va="bottom")
    ax.set_xlim(-0.05, 4.0)
    for i, (arrival, _, simulated) in enumerate(caches):
        row(ax, i + 1, arrival, simulated - cross - land, cross, land, height=0.66)
    ax.set_ylim(len(caches) + 0.7, 0.3)
    ax.set_yticks(range(1, len(caches) + 1))
    ax.set_ylabel("Cache of request")
    ax.tick_params(axis="y", labelsize=9)
    ax.set_xlabel("Time since the first cache was sent (s)")
    fig.suptitle("The modelled link: one cache crosses at a time", x=0.012, y=1.0, ha="left", va="top", fontsize=13,
                 fontweight="bold")
    fig.text(0.012, 0.93, f"Real send times of twelve 293 MB caches, put through the model at {gbps:.1f} Gb/s "
             f"and {1e3 * land:.0f} ms.", color=MUTED, fontsize=9, va="top")
    fig.subplots_adjust(top=0.85)
    save(fig, HERE / "figures" / "draft-link-rules.png")


def test():
    """Measured against modelled delay, one dot per cache, for the runs in which the link held its speed."""
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    xs, ys = [], []
    for folder, streams, _ in RUNS:
        for heavy in (False, True):
            if streams == "8" and heavy:
                continue            # left out: the link ran 8.6% below the rate measured before it (limit 5%)
            caches, summary = run(folder, streams, heavy)
            xs += replay([a for a, _, _ in caches], float(summary["gbps_sustained"]), float(summary["latency_ms"]) / 1e3)
            ys += [m for _, m, _ in caches]
    top = 4.6
    ax.plot(xs, ys, "o", ms=3.6, mfc=TEXT, mec="none", alpha=0.25, zorder=3)
    ax.plot([0, top], [0, top], color=MODEL, lw=1.6, ls=(0, (1, 2.2)), zorder=4)
    within = sum(abs(y / x - 1) <= 0.2 for x, y in zip(xs, ys))
    note = ax.text(4.5, 0.15, f"{100 * within / len(xs):.0f}% of caches within 20% of the line", color=TEXT, fontsize=9.5,
            ha="right", va="bottom")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_aspect("equal")
    ax.set_xticks(range(0, 5))
    ax.set_yticks(range(0, 5))
    ax.set_xlabel("Modelled delay (s)")
    ax.set_ylabel("Measured delay (s)")
    fig.suptitle("Measured delay follows the modelled delay", x=0.012, y=1.0, ha="left", va="top", fontsize=13,
                 fontweight="bold")
    fig.text(0.012, 0.945, f"Each dot is one 293 MB cache sent across our real link: {len(xs):,} caches in five runs, "
             "link 80% or 90% busy.\nOne run is left out: the link ran 8.6% slower during it than just before.",
             color=MUTED, fontsize=9, va="top", linespacing=1.35)
    fig.subplots_adjust(top=0.85)
    save(fig, HERE / "figures" / "draft-link-test.png", notes=[note])
    print("within 20%:", within, "of", len(xs))


if __name__ == "__main__":
    rules()
    test()
