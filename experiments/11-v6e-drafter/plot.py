"""The real v6e drafter across the SSH link, beside the emulated-delay line for ordinary drafting.

    ~/andrew/plot-venv/bin/python experiments/11-v6e-drafter/plot.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SD = "#f47230"                                    # the drafter's colour in experiments 08 and 09
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {"A": "short prompt, long answer", "B": "long prompt, medium answer",
         "C": "long prompt, short answer"}
LINK_ROUND_TRIP_MS = 33.2

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    line = rows(HERE.parent / "09-ssd-link/results/predicted.csv")
    emulated = [r for r in rows(HERE.parent / "09-ssd-link/results/measured.csv") if r["mode"] == "sd"]
    emulated += [dict(workload=r["workload"], round_trip_ms=r["round_trip_ms"], measured_ms_per_token=r["measured_ms_per_token"])
                 for r in rows(HERE.parent / "08-link-map/results/gpu_drafter.csv") if r["round_trip_ms"] != "break-even"]
    real = rows(HERE / "results/measured.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.7), sharey=True)
    for ax, workload in zip(axes, "ABC"):
        curve = [r for r in line if r["workload"] == workload and float(r["round_trip_ms"]) <= 50]
        greedy = float(curve[0]["greedy_ms_per_token"])
        ax.axhline(greedy, color=TEXT, lw=1.4, ls=(0, (4, 3)))
        ax.plot([float(r["round_trip_ms"]) for r in curve], [float(r["sd_ms_per_token"]) for r in curve],
                color=SD, lw=2.2, solid_capstyle="round")
        for r in emulated:
            if r["workload"] == workload and float(r["round_trip_ms"]) <= 50:
                ax.plot(float(r["round_trip_ms"]), float(r["measured_ms_per_token"]), "o", ms=6, color=SD,
                        mec="white", mew=1.2, zorder=4, clip_on=False)
        for r in real:
            if r["workload"] == workload:
                ax.plot(LINK_ROUND_TRIP_MS, float(r["drafting_ms_per_token"]), "D", ms=8, mfc="white", mec=TEXT,
                        mew=1.8, zorder=6)
        ax.set_title(f"{workload}   {NAMES[workload]}", loc="left", fontsize=10.5, color=TEXT, pad=8)
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 28)
        ax.set_xticks(range(0, 51, 10))
        ax.set_yticks(range(0, 26, 5))
        ax.set_xlabel("Round trip to the drafter (ms)")
    axes[0].set_ylabel("Decode time per token (ms)")
    axes[0].text(1, 13.7, "no drafting", color=TEXT, fontsize=9, va="bottom")
    axes[0].text(33.2, 15.8, "real v6e drafter\nacross our SSH link", color=TEXT, fontsize=9, va="bottom",
                 ha="center", linespacing=1.2)
    axes[0].text(12, 5.2, "A100 drafter,\nround trip emulated", color=MUTED, fontsize=9, va="top", linespacing=1.2)
    fig.suptitle("A real v6e drafter one region away lands close to where the emulated delay put it",
                 x=0.065, y=1.14, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.065, 0.965, "Line: predicted for ordinary drafting; dots: A100 runs with the delay injected. Diamonds: the "
             "drafter on a v6e over the real link, two passes.\nA100 target with the fast verifier, draft depth 5, "
             "one stream at a time.", ha="left", va="bottom", fontsize=9.5, color=MUTED, linespacing=1.3)
    fig.subplots_adjust(wspace=0.1)
    fig.savefig(HERE / "figures/v6e_drafter.png")
