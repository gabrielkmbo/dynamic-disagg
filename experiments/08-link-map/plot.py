"""Draw the link map and the tokens-per-round figure from results/.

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
SSH = (0.36, 33.2)                               # one SSH stream: measured KV rate and measured round trip
ON_NODE = (674.0, 0.29)                          # the link the real four-A100 runs used (0.145 ms each way)
X_RANGE, Y_RANGE = (0.1, 1000.0), (0.06, 200.0)        # latency axis: round trip, ms
SPREAD_X = 150.0                                 # where the request-spread bar is drawn
SSD_COLOUR = "#00b894"                           # SSD, as in experiment 09
SSH_LABEL = {"A": (0.13, 14.0, "top"), "B": (0.13, 44.0, "bottom"), "C": (0.13, 44.0, "bottom")}   # x, y, anchor

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def rows(name):
    path = HERE / "results" / name
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def cache_lines():
    """{workload: [(crossing bandwidth, round trip ms)]} and each split's gain on a fast link.
    The link model's latency is one way; everything drawn here is the round trip, twice that."""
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
                lines[workload].append((b0 + (1.0 - r0) * (b1 - b0) / (r1 - r0), 2 * latency))
    return lines, best


def drafter_lines():
    """Break-even round trip per workload: median, the middle half of requests, and against batching."""
    even = {(r["workload"], r["baseline"]): float(r["break_even_round_trip_ms"])
            for r in rows("drafter_breakeven.csv")
            if float(r["drafter_speed"]) == 1.0 and float(r["bandwidth_gbps"]) == 10 and r["break_even_round_trip_ms"]}
    spread, gain = {}, {}
    for workload in "ABC":
        each = sorted(float(r["break_even_round_trip_ms"]) for r in rows("drafter_requests.csv")
                      if r["workload"] == workload)
        spread[workload] = statistics.quantiles(each, n=4)[0], statistics.quantiles(each, n=4)[2]
        first = next(r for r in rows("drafter.csv") if r["workload"] == workload and float(r["round_trip_ms"]) == 0
                     and float(r["drafter_speed"]) == 1.0)
        gain[workload] = float(first["speedup"])
    return even, spread, gain


def gpu_points(workload):
    """Real-A100 runs with the link emulated: (bandwidth, round trip, did the split win)."""
    points = []
    for r in rows("gpu_drafter.csv"):                    # on-node bandwidth, added round trip
        if r["workload"] == workload and r["round_trip_ms"] not in ("break-even", "0", "0.0"):
            points.append((ON_NODE[0], float(r["round_trip_ms"]),
                           float(r["measured_ms_per_token"]) < float(r["greedy_ms_per_token"])))
    for r in rows("gpu_cache.csv"):                      # sustains the colocated rate or not
        if r["workload"] == workload and r["bandwidth_gbps"]:
            points.append((float(r["bandwidth_gbps"]), 2 * float(r["latency_ms"]), float(r["attainment_pct"]) >= 90))
    return points


def later_results():
    """From the experiments that followed: SSD's break-even round trip against greedy (09, the
    model's curve) and what a real v6e drafter did across the SSH link (11). Empty if absent."""
    ssd, real = {}, {}
    path = HERE.parent / "09-ssd-link/results/predicted.csv"
    if path.exists():
        with open(path) as f:
            curve = defaultdict(list)
            for r in csv.DictReader(f):
                curve[r["workload"]].append((float(r["round_trip_ms"]), float(r["ssd_ms_per_token"]) -
                                             float(r["greedy_ms_per_token"])))
        for workload, points in curve.items():
            for (x0, y0), (x1, y1) in zip(points, points[1:]):
                if y0 < 0 <= y1:
                    ssd[workload] = x0 + (0 - y0) * (x1 - x0) / (y1 - y0)
    path = HERE.parent / "11-v6e-drafter/results/measured.csv"
    if path.exists():
        with open(path) as f:
            passes = defaultdict(list)
            for r in csv.DictReader(f):
                passes[r["workload"]].append(float(r["drafting_ms_per_token"]) / float(r["greedy_ms_per_token"]) - 1)
        real = {workload: (max(v) < 0, statistics.mean(v)) for workload, v in passes.items()}
    return ssd, real


def link_map():
    cache, cache_gain = cache_lines()
    even, spread, drafter_gain = drafter_lines()
    ssd_line, real_link = later_results()
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.1), sharex=True, sharey=True)
    tested = False
    for ax, workload in zip(axes, "ABC"):
        line = even[workload, "same-chip greedy"]
        low, high = (max(v, Y_RANGE[0]) for v in spread[workload])
        ax.fill_between(X_RANGE, [Y_RANGE[0]] * 2, [line] * 2, color=DRAFTER, alpha=0.16, lw=0)
        ax.plot(X_RANGE, [line] * 2, color=DRAFTER, lw=2.4, solid_capstyle="butt")
        ax.plot(X_RANGE, [even[workload, "batched engine"]] * 2, color=DRAFTER, lw=1.2, ls=(0, (4, 3)))
        ax.plot([SPREAD_X] * 2, [low, high], color=TEXT, lw=1.4, marker="_", ms=9, mew=1.4, zorder=5)
        ms = lambda v: f"{v:.0f} ms" if v >= 10 else f"{v:.1f} ms"
        other = ssd_line.get(workload)
        if other is None:
            ax.text(1.6, line / 1.12, ms(line), color=TEXT, fontsize=11, fontweight="bold", va="top")
        elif abs(other / line - 1) < 0.1:                # the two lines coincide (workload C)
            ax.plot(X_RANGE, [other] * 2, color=SSD_COLOUR, lw=1.8, solid_capstyle="butt", zorder=3)
            ax.text(0.55, line * 1.12, f"SD and SSD: {ms(line)}", color=TEXT, fontsize=10, fontweight="bold", va="bottom")
        else:
            ax.plot(X_RANGE, [other] * 2, color=SSD_COLOUR, lw=1.8, solid_capstyle="butt", zorder=3)
            ax.text(0.55, line * 1.12, f"SD: {ms(line)}", color=TEXT, fontsize=10, fontweight="bold", va="bottom")
            ax.text(0.55, other / 1.12, f"SSD: {ms(other)}", color=TEXT, fontsize=10, fontweight="bold", va="top")
        ax.text(0.13, 0.8, f"remote drafter pays\n(up to {drafter_gain[workload]:.1f}×)", color=TEXT,
                fontsize=9, va="center", linespacing=1.2)
        if cache[workload]:
            points = sorted(cache[workload], key=lambda p: p[1])
            xs = [points[0][0]] + [b for b, _ in points]
            ys = [Y_RANGE[0]] + [max(latency, Y_RANGE[0]) for _, latency in points]
            ax.fill_betweenx(ys, xs, [X_RANGE[1]] * len(xs), color=CACHE, alpha=0.16, lw=0)
            ax.plot(xs, ys, color=CACHE, lw=2.4, solid_capstyle="butt")
            ax.text(X_RANGE[1] * 0.8, 124, f"{xs[0]:.0f} Gb/s", color=TEXT, fontsize=11, fontweight="bold",
                    va="center", ha="right")
            ax.text(X_RANGE[1] * 0.8, 72, f"cache split pays\n(up to {cache_gain[workload]:.1f}×)", color=TEXT,
                    fontsize=8.5, va="center", ha="right", linespacing=1.2)
            print(f"{workload}: cache split crosses at " + ", ".join(f"{b:.1f} Gb/s at {l:g} ms" for b, l in points))
        else:
            ax.text(X_RANGE[1] * 0.8, 124, f"cache split never beats\ncolocation ({cache_gain[workload]:.2f}×)",
                    color=MUTED, fontsize=9, va="center", ha="right", linespacing=1.2)
        print(f"{workload}: drafter breaks even at {line:.1f} ms round trip (middle half of requests "
              f"{spread[workload][0]:.1f} to {spread[workload][1]:.1f}; against batching "
              f"{even[workload, 'batched engine']:.1f})")
        for bandwidth, latency, won in gpu_points(workload):
            tested = True
            ax.plot(bandwidth, latency, "o", ms=5.5, mfc=TEXT if won else "white", mec=TEXT, mew=1.2, zorder=7)
        if workload in real_link:                        # filled if the real v6e drafter beat no drafting there
            won, change = real_link[workload]
            ax.plot(*SSH, "D", ms=7.5, mfc=TEXT if won else "white", mec=TEXT, mew=1.4, zorder=6)
            x, y, va = SSH_LABEL[workload]
            ax.text(x, y, "our SSH link: a real v6e\ndrafter (SD) " + (f"wins by {-100 * change:.0f}%" if won else "loses"),
                    color=TEXT, fontsize=8.5, va=va, linespacing=1.15)
        else:
            ax.plot(*SSH, "D", ms=7, color=TEXT, mec="white", mew=1.2, zorder=6)
        ax.plot(*ON_NODE, "D", ms=7, color=TEXT, mec="white", mew=1.2, zorder=6)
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
    axes[0].set_ylabel("Round trip (ms)")
    if not real_link:
        axes[2].text(SSH[0] * 1.4, SSH[1] * 1.3, "our SSH link\n(real)", color=TEXT, fontsize=8.5, va="center",
                     linespacing=1.15)
    axes[0].text(ON_NODE[0] / 1.4, ON_NODE[1] * 0.62, "on-node link\n(real)", color=TEXT, fontsize=8.5,
                 va="center", ha="right", linespacing=1.15)
    axes[0].text(SPREAD_X / 1.3, 7.2, "middle half\nof requests", color=MUTED, fontsize=8.5,
                 va="top", ha="right", linespacing=1.15)
    fig.suptitle("Cache handoff needs bandwidth; token exchange needs proximity", x=0.065, y=1.15, ha="left",
                 fontsize=14, fontweight="bold")
    note = ("Shaded: where a split beats not splitting, predicted from measured compute, A100s on both sides of "
            "the link.\nCache split: sustainable rate against colocation. Remote drafter: one stream's token "
            "speed against plain decoding\non the same chips (dashed: against the batched engine).")
    if tested:
        note = ("Shaded: where a split beats not splitting, predicted from measured compute, A100s on both sides "
                "of the link.\nDots: real A100 runs with the link emulated, filled where the split won. "
                "Diamonds: the two real links.\n"
                "Cache split: sustainable rate against colocation. Remote drafter: one stream's token speed "
                "against plain decoding\non the same chips (orange: SD; green: SSD; dashed: SD against the batched engine).")
    fig.text(0.065, 0.955, note, ha="left", va="bottom", fontsize=9.5, color=MUTED, linespacing=1.3)
    fig.subplots_adjust(wspace=0.16)
    fig.savefig(HERE / "figures/map.png")
    plt.close(fig)


def tokens_per_round():
    """The drafter's break-even of every request against the tokens it emits per round."""
    requests = rows("drafter_requests.csv")
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    greedy = statistics.mean(float(r["greedy_ms_per_token"]) for r in requests)
    # One round of draft and verify, from the requests themselves: decode time over rounds.
    rounds = [float(r["decode_ms"]) / (float(r["calls"]) - 2) for r in requests]
    once = statistics.median(rounds)
    xs = [1.5, 6.4]
    ax.plot(xs, [greedy * x - once for x in xs], color=MUTED, lw=1.6, zorder=2)
    ax.text(6.3, 6, f"line: {greedy:.1f} ms saved per token emitted,\nminus {once:.0f} ms to draft and verify a round",
            color=MUTED, fontsize=8.5, ha="right", va="center", linespacing=1.2)
    ax.axhline(33.2, color=TEXT, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(1.55, 34.4, "round trip of our SSH link", color=TEXT, fontsize=8.5, va="bottom")
    for r in requests:
        ax.text(float(r["tokens_per_round"]), float(r["break_even_round_trip_ms"]), r["workload"], color=TEXT,
                fontsize=10, ha="center", va="center", alpha=0.75, zorder=4)
    measured = {r["workload"]: float(r["measured_ms_per_token"]) for r in rows("gpu_drafter.csv")
                if r["round_trip_ms"] == "break-even"}
    for workload, value in measured.items():
        x = statistics.median(float(r["tokens_per_round"]) for r in requests if r["workload"] == workload)
        ax.plot(x, value, "D", ms=8, mfc="white", mec=TEXT, mew=1.6, zorder=5)
        ax.text(x + 0.14, value - 3.2, f"{workload}, measured", color=TEXT, fontsize=8.5, va="top")
    ax.set_xlim(1.5, 6.4)
    ax.set_ylim(-6, 60)
    ax.set_xticks(range(2, 7))
    ax.set_yticks(range(0, 61, 20))
    ax.set_xlabel("Tokens emitted per drafting round")
    ax.set_ylabel("Largest round trip at which\nthe remote drafter still pays (ms)")
    ax.set_title("How far away the drafter can be follows\nhow many drafted tokens are accepted",
                 loc="left", fontsize=12.5, fontweight="bold", color=TEXT, pad=40)
    ax.text(0, 1.03, "Each letter is one request of workload A, B or C (four A100s, draft depth 5).\n"
            "Diamonds: break-even measured on real A100s with an emulated link.",
            transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom", linespacing=1.3)
    fig.savefig(HERE / "figures/tokens.png")
    plt.close(fig)


if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    link_map()
    tokens_per_round()
