"""Draw the two predicted goodput curves and the runs on real hardware.

    ~/andrew/plot-venv/bin/python experiments/10-v6e-prefill/plot.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
COLOUR = {"A100": "#257de0", "v6e": "#12355b"}   # A100 prefill keeps the cache split's blue from experiment 08
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOCATED = 10.68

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


if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.axhline(1.0, color=TEXT, lw=1.4)
    ax.text(10.8, 1.05, "colocated", color=TEXT, fontsize=10, va="bottom")
    for prefill, colour in COLOUR.items():
        curve = [(float(r["bandwidth_gbps"]), float(r["goodput_over_colocated"]))
                 for r in rows("curves.csv") if r["prefill"] == prefill]
        ax.plot(*zip(*curve), color=colour, lw=2.4, solid_capstyle="round")
        ax.text(760, curve[-1][1], f"{prefill} prefill", color=TEXT, fontsize=10, fontweight="bold", va="center",
                clip_on=False)
    for r in rows("measured.csv"):
        passed = float(r["attainment_pct"]) >= 90
        colour = COLOUR[r["prefill"]]
        # Both fast-link runs sit at the right edge; the A100 one is drawn a little to the left.
        x = 430 if r["prefill"] == "A100" else float(r["bandwidth_gbps"])
        ax.plot(x, float(r["rate_rps"]) / COLOCATED, "s" if r["prefill"] == "A100" else "o",
                ms=8, mfc=colour if passed else "white", mec=colour, mew=1.8, zorder=5, clip_on=False)
        if r["prefill"] == "A100":
            ax.text(x / 1.12, float(r["rate_rps"]) / COLOCATED, f"A100 prefill: {float(r['attainment_pct']):.0f}%",
                    color=TEXT, fontsize=8.5, ha="right", va="center")
    ax.text(26, 22 / COLOCATED + 0.12, "22 requests/s", color=MUTED, fontsize=9, ha="left")
    ax.text(37, 0.9, "10.68 requests/s", color=MUTED, fontsize=9, ha="left", va="top")
    ax.set_xscale("log")
    ax.set_xlim(10, 700)
    ax.set_xticks([10, 30, 100, 300, 674])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "fast" if v == 674 else f"{v:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.tick_params(which="minor", length=0)
    ax.set_ylim(0, 2.6)
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Link bandwidth between prefill and decode (Gb/s)")
    ax.set_ylabel("Sustainable request rate ÷ colocated")
    ax.set_title("Faster remote prefill does not lower the bandwidth a split needs;\n"
                 "it raises what the split can earn", loc="left", fontsize=12.5, fontweight="bold", color=TEXT, pad=40)
    ax.text(0, 1.03, "Workload C, three prefill chips and one A100 decoder. Lines: predicted from measured profiles.\n"
            "Marks: runs on real hardware at that rate and link, filled where 90% of requests met both limits.",
            transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom", linespacing=1.3)
    fig.savefig(HERE / "figures/v6e_prefill.png")
