"""Draw SD and SSD against the round trip, predictions as lines and GPU runs as dots.

    ~/andrew/plot-venv/bin/python experiments/09-ssd-link/plot.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SD, SSD = "#f47230", "#00b894"                   # SD keeps the drafter's colour from experiment 08's map
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {"A": "short prompt, long answer", "B": "long prompt, medium answer",
         "C": "long prompt, short answer"}
X_MAX = {"A": 50, "B": 50, "C": 50}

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


if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    predicted, measured = rows("predicted.csv"), rows("measured.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.7), sharey=True)
    for ax, workload in zip(axes, "ABC"):
        curve = [r for r in predicted if r["workload"] == workload and float(r["round_trip_ms"]) <= X_MAX[workload]]
        xs = [float(r["round_trip_ms"]) for r in curve]
        greedy = float(curve[0]["greedy_ms_per_token"])
        ax.axhline(greedy, color=TEXT, lw=1.4, ls=(0, (4, 3)))
        for column, colour in (("sd_ms_per_token", SD), ("ssd_ms_per_token", SSD)):
            ax.plot(xs, [float(r[column]) for r in curve], color=colour, lw=2.2, solid_capstyle="round")
        for r in measured:
            if r["workload"] == workload:
                ax.plot(float(r["round_trip_ms"]), float(r["measured_ms_per_token"]), "o", ms=7,
                        color=SD if r["mode"] == "sd" else SSD, mec="white", mew=1.5, zorder=5, clip_on=False)
        ax.set_title(f"{workload}   {NAMES[workload]}", loc="left", fontsize=10.5, color=TEXT, pad=8)
        ax.set_xlim(0, X_MAX[workload])
        ax.set_ylim(0, 22)
        ax.set_xticks(range(0, X_MAX[workload] + 1, 10))
        ax.set_yticks(range(0, 21, 5))
        ax.set_xlabel("Round trip to the drafter (ms)")
    axes[0].set_ylabel("Decode time per token (ms)")
    first = [r for r in predicted if r["workload"] == "A"]
    at = lambda column, rt: next(float(r[column]) for r in first if float(r["round_trip_ms"]) == rt)
    axes[0].text(41, at("sd_ms_per_token", 40) - 1.6, "SD", color=TEXT, fontsize=10.5, fontweight="bold")
    axes[0].text(33, at("ssd_ms_per_token", 40) + 0.2, "SSD", color=TEXT, fontsize=10.5, fontweight="bold", ha="right")
    axes[0].text(1, at("greedy_ms_per_token", 0) + 0.5, "no drafting", color=TEXT, fontsize=9, va="bottom")
    axes[2].text(17, 12, "SD and SSD coincide:\nSSD forecasts in one\nround in ten", color=MUTED, fontsize=9,
                 va="top", linespacing=1.25)
    fig.suptitle("SSD is the faster scheme beside the verifier and the first to lose across a link",
                 x=0.065, y=1.14, ha="left", fontsize=14, fontweight="bold")
    note = "Lines: predicted from measured colocated runs, one round trip added per drafter call."
    note += (" Dots: real A100 runs with that delay injected." if measured else " No GPU runs yet.")
    fig.text(0.065, 0.965, note + "\nFour A100s, draft depth 5, one stream at a time.", ha="left", va="bottom",
             fontsize=9.5, color=MUTED, linespacing=1.3)
    fig.subplots_adjust(wspace=0.1)
    fig.savefig(HERE / "figures/ssd.png")
