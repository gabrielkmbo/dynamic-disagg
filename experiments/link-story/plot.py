"""The two headline figures that sit beside experiment 08's map, drawn from committed results.

    bandwidth.png  the prefill/decode split against link bandwidth   (experiments 07, 08, 10)
    latency.png    drafting against the round trip to the drafter    (experiments 09, 11)

All three figures use one panel per workload and one colour per split: blue for the
prefill/decode split, orange for ordinary drafting (SD), green for SSD.

    ~/andrew/plot-venv/bin/python experiments/link-story/plot.py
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
EXPERIMENTS = HERE.parent
CACHE, SD, SSD, V6E = "#257de0", "#f47230", "#00b894", "#12355b"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {"A": "short prompt, long answer", "B": "long prompt, medium answer",
         "C": "long prompt, short answer"}
SSH_GBPS, SSH_ROUND_TRIP_MS = 0.36, 33.2
LINK_GBPS, ON_NODE_GBPS = 10, 674          # our link over 16 TCP streams (experiment 13); NCCL on one host
SPLIT = {"A": ("1p3d", "576"), "B": ("2p2d", "1728"), "C": ("3p1d", "1984")}   # each workload's best split
COLOCATED_C = 10.68

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def rows(relative):
    with open(EXPERIMENTS / relative) as f:
        return list(csv.DictReader(f))


def bandwidth():
    near, far = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for r in rows("07-link-goodput/results/goodput.csv"):
        if r["sharing"] == "fifo" and not r["note"]:
            near[r["workload"]][float(r["bandwidth_gbps"])].append(float(r["ratio"]))
    for r in rows("08-link-map/results/cache.csv"):
        if float(r["latency_ms"]) == 100:
            far[r["workload"]][float(r["bandwidth_gbps"])].append(float(r["ratio"]))
    tested = [r for r in rows("08-link-map/results/gpu_cache.csv") if r["latency_ms"] == "0.05"]
    v6e_curve = [(float(r["bandwidth_gbps"]), float(r["goodput_over_colocated"]))
                 for r in rows("10-v6e-prefill/results/curves.csv") if r["prefill"] == "v6e" and float(r["bandwidth_gbps"]) <= 100]
    v6e_runs = [r for r in rows("10-v6e-prefill/results/measured.csv")
                if r["prefill"] == "v6e" and float(r["rate_rps"]) == 22 and float(r["bandwidth_gbps"]) <= 100
                and not r["run"].endswith("repeat")]
    walked = rows("14-walk-the-line/results/measured.csv")
    real_kv = rows("link-story/results/real_kv.csv")
    jan = {(r["layout"], r["isl"]): float(r["goodput_rps"])
           for r in rows("04-workload-split-flash2/tpot26/goodput.csv")}   # real four-A100 runs, on-node link
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.9), sharex=True, sharey=True)
    for ax, workload in zip(axes, "ABC"):
        ax.axhline(1.0, color=TEXT, lw=1.4)
        xs = sorted(near[workload])
        mid = [statistics.median(near[workload][x]) for x in xs]
        ax.fill_between(xs, [min(near[workload][x]) for x in xs], [max(near[workload][x]) for x in xs],
                        color=CACHE, alpha=0.14, lw=0)
        ax.plot(xs, mid, color=CACHE, lw=2.4, solid_capstyle="round")
        if far[workload]:
            fx = sorted(x for x in far[workload] if x <= 100)
            ax.plot(fx, [statistics.mean(far[workload][x]) for x in fx], color=TEXT, lw=1.2, ls=(0, (3, 2)), zorder=4)
        crossing = next((x0 + (1 - y0) * (x1 - x0) / (y1 - y0) for (x0, y0), (x1, y1)
                         in zip(zip(xs, mid), zip(xs[1:], mid[1:])) if y0 < 1 <= y1), None)
        if crossing:
            ax.text(crossing / 1.25, 1.32, f"{crossing:.0f} Gb/s", color=TEXT, fontsize=12, fontweight="bold", ha="right")
        else:
            ax.text(0.4, 2.45, f"never beats colocation\n(levels off at {mid[-1]:.2f}×)", color=TEXT, fontsize=9.5,
                    ha="left", va="top", linespacing=1.25)
        for r in tested:
            if r["workload"] == workload:
                passed = float(r["attainment_pct"]) >= 90
                ax.plot(float(r["bandwidth_gbps"]), 1.0, "o", ms=6.5, mfc=TEXT if passed else "white", mec=TEXT,
                        mew=1.3, zorder=6)
        for r in walked:   # experiment 14: 0.9 and 1.1 times the line, all along it
            if r["workload"] == workload and r["repeat"] == "False":
                ax.plot(float(r["bandwidth_gbps"]), float(r["rate_over_colocated"]), "o", ms=5.5,
                        mfc=TEXT if r["passed"] == "True" else "white", mec=TEXT, mew=1.2, zorder=6)
        if workload == "C":
            ax.plot(*zip(*v6e_curve), color=V6E, lw=2.0, solid_capstyle="round")
            for r in v6e_runs:
                passed = float(r["attainment_pct"]) >= 90
                ax.plot(float(r["bandwidth_gbps"]), 22 / COLOCATED_C, "o", ms=6.5, mfc=TEXT if passed else "white",
                        mec=TEXT, mew=1.3, zorder=6)
            ax.text(40, v6e_curve[-1][1] + 0.02, "v6e prefill", color=TEXT, fontsize=9.5, fontweight="bold", ha="right", va="center")
            ax.text(36, mid[-1], "A100 prefill", color=TEXT, fontsize=9.5, fontweight="bold", ha="right", va="center")
        measured = jan[SPLIT[workload]] / jan["coloc", SPLIT[workload][1]]
        ax.plot([xs[-1], ON_NODE_GBPS], [mid[-1]] * 2, color=CACHE, lw=1.2, ls=(0, (1, 2)))
        ax.plot(ON_NODE_GBPS, measured, "D", ms=7.5, mfc=TEXT, mec=TEXT, mew=1.7, zorder=6)
        for r in real_kv:   # serving runs that moved real KV across the real link, at Jan's rates
            if r["workload"] == workload and r["arm"].startswith("real link"):
                ax.plot(float(r["gbps"]), float(r["rate_rps"]) / float(r["colocated_rps"]), "D", ms=7.5,
                        mfc=TEXT if float(r["measured_att"]) >= 90 else "white", mec=TEXT, mew=1.7, zorder=6)
        ax.plot(LINK_GBPS, 0, "^", ms=8, mfc=MUTED, mec=MUTED, zorder=6, clip_on=False)
        ax.set_title(f"{workload}   {NAMES[workload]}", loc="left", fontsize=10.5, color=TEXT, pad=8)
        ax.set_xscale("log")
        ax.set_xlim(0.3, 1000)
        ax.set_ylim(0, 2.75)
        ax.set_xticks([1, 10, 100, 1000])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax.tick_params(which="minor", length=0)
        ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Link bandwidth (Gb/s)")
    axes[0].set_ylabel("Sustainable request rate,\nsplit ÷ colocated")
    axes[0].text(LINK_GBPS, 0.1, "our link\ntoday", color=MUTED, fontsize=9, va="bottom", ha="center", linespacing=1.2)
    axes[0].text(0.42, 0.64, "real KV,\nreal link", color=TEXT, fontsize=9, va="top", ha="left", linespacing=1.2)
    axes[0].text(ON_NODE_GBPS, 0.72, "measured\non-node", color=TEXT, fontsize=9, va="top", ha="center", linespacing=1.2)
    axes[0].text(0.45, 1.06, "colocated", color=TEXT, fontsize=9.5, va="bottom")
    axes[1].text(0.4, 2.45, "dashed: the same with\na 200 ms round trip\nbetween sites", color=MUTED, fontsize=8.5,
                 va="top", ha="left", linespacing=1.2)
    fig.suptitle("Splitting prefill from decode is a bandwidth problem: it pays above 20 to 29 Gb/s, at any distance",
                 x=0.065, y=1.14, ha="left", fontsize=13.5, fontweight="bold")
    fig.text(0.065, 0.965, "Lines: predicted from measured compute, one shared link between prefill and decode. "
             "Dots: real compute behind the modelled link, filled where 90% of requests\nmet both latency limits: "
             "10% under and 10% over the line, and at the colocated rate around the crossing. Diamonds: real KV bytes.", ha="left", va="bottom", fontsize=9.5, color=MUTED, linespacing=1.3)
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(HERE / "figures/bandwidth.png")
    plt.close(fig)


def latency():
    predicted = rows("09-ssd-link/results/predicted.csv")
    measured = rows("09-ssd-link/results/measured.csv")
    measured += [dict(workload=r["workload"], round_trip_ms=r["round_trip_ms"], mode="sd",
                      measured_ms_per_token=r["measured_ms_per_token"])
                 for r in rows("08-link-map/results/gpu_drafter.csv") if r["round_trip_ms"] != "break-even"]
    real = rows("11-v6e-drafter/results/measured.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.9), sharey=True)
    for ax, workload in zip(axes, "ABC"):
        curve = [r for r in predicted if r["workload"] == workload and float(r["round_trip_ms"]) <= 50]
        xs = [float(r["round_trip_ms"]) for r in curve]
        ax.axhline(float(curve[0]["greedy_ms_per_token"]), color=TEXT, lw=1.4, ls=(0, (4, 3)))
        for column, colour in (("sd_ms_per_token", SD), ("ssd_ms_per_token", SSD)):
            ax.plot(xs, [float(r[column]) for r in curve], color=colour, lw=2.2, solid_capstyle="round")
        for r in measured:
            if r["workload"] == workload and float(r["round_trip_ms"]) <= 50:
                ax.plot(float(r["round_trip_ms"]), float(r["measured_ms_per_token"]), "o", ms=6.5,
                        color=SD if r["mode"] == "sd" else SSD, mec="white", mew=1.3, zorder=5, clip_on=False)
        for r in real:
            if r["workload"] == workload:
                ax.plot(SSH_ROUND_TRIP_MS, float(r["drafting_ms_per_token"]), "D", ms=7.5, mfc="white", mec=TEXT,
                        mew=1.7, zorder=6)
        ax.set_title(f"{workload}   {NAMES[workload]}", loc="left", fontsize=10.5, color=TEXT, pad=8)
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 28)
        ax.set_xticks(range(0, 51, 10))
        ax.set_yticks(range(0, 26, 5))
        ax.set_xlabel("Round trip to the drafter (ms)")
    axes[0].set_ylabel("Decode time per token (ms)")
    at = lambda column, rt: next(float(r[column]) for r in predicted if r["workload"] == "A" and float(r["round_trip_ms"]) == rt)
    axes[0].text(42, at("sd_ms_per_token", 40) - 2.4, "SD", color=TEXT, fontsize=10.5, fontweight="bold", ha="center")
    axes[0].text(38.5, at("ssd_ms_per_token", 40) + 0.6, "SSD", color=TEXT, fontsize=10.5, fontweight="bold", ha="right")
    axes[0].text(1, at("greedy_ms_per_token", 0) + 0.5, "no drafting", color=TEXT, fontsize=9, va="bottom")
    axes[0].text(33.2, 7.6, "real v6e drafter\nover our SSH link", color=TEXT, fontsize=8.5, va="top", ha="center",
                 linespacing=1.2)
    axes[2].text(20, 11.5, "SD and SSD coincide:\nSSD rarely forecasts here", color=MUTED, fontsize=9, va="top",
                 linespacing=1.25)
    fig.suptitle("Splitting the drafter from the verifier is a distance problem: every millisecond costs, and SSD loses first",
                 x=0.065, y=1.14, ha="left", fontsize=13.5, fontweight="bold")
    fig.text(0.065, 0.965, "Lines: predicted from measured colocated runs, one round trip added per drafter call. "
             "Dots: real A100 runs with that delay injected.\nDiamonds: ordinary drafting with the drafter on a real v6e "
             "across the real link. One stream at a time, draft depth 5.", ha="left", va="bottom", fontsize=9.5,
             color=MUTED, linespacing=1.3)
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(HERE / "figures/latency.png")
    plt.close(fig)


if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    bandwidth()
    latency()
