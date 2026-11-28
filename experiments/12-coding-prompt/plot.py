"""Draw drafting on the real coding prompt against the round trip.

    ~/andrew/plot-venv/bin/python experiments/12-coding-prompt/plot.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SD = "#f47230"                                    # the drafter's colour in experiments 08, 09 and 11
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LINK_ROUND_TRIP_MS = 33.2

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    with open(HERE / "results/measured.csv") as f:
        rows = list(csv.DictReader(f))
    greedy = float(next(r for r in rows if r["arm"] == "greedy")["ms_per_token"])
    drafting = [(float(r["round_trip_ms"]), float(r["ms_per_token"]), float(r["predicted"]))
                for r in rows if r["arm"] == "drafting"]
    xs, measured, predicted = zip(*drafting)
    below = max(p for p in drafting if p[1] < greedy)
    above = min(p for p in drafting if p[1] >= greedy)
    even = below[0] + (greedy - below[1]) * (above[0] - below[0]) / (above[1] - below[1])
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    ax.axhline(greedy, color=TEXT, lw=1.4, ls=(0, (4, 3)))
    ax.text(0.8, greedy + 0.35, "no drafting", color=TEXT, fontsize=9, va="bottom")
    ax.plot(xs, predicted, color=MUTED, lw=1.4)
    ax.text(xs[-1] + 0.8, predicted[-1] + 0.2, "predicted", color=MUTED, fontsize=9, va="bottom")
    ax.plot(xs, measured, color=SD, lw=2.2, solid_capstyle="round")
    ax.plot(xs, measured, "o", ms=7.5, color=SD, mec="white", mew=1.5, zorder=5, clip_on=False)
    ax.text(xs[-1] + 0.8, measured[-1] - 0.2, "measured", color=TEXT, fontsize=9.5, fontweight="bold", va="top")
    ax.plot([even] * 2, [0, greedy], color=TEXT, lw=1)
    ax.text(even - 0.8, 1.0, f"{even:.0f} ms", color=TEXT, fontsize=11, fontweight="bold", ha="right")
    ax.plot([LINK_ROUND_TRIP_MS] * 2, [0, 20], color=MUTED, lw=1, ls=(0, (2, 2)))
    ax.text(LINK_ROUND_TRIP_MS + 0.8, 1.0, "our SSH link", color=MUTED, fontsize=9, ha="left")
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 20)
    ax.set_xticks(range(0, 51, 10))
    ax.set_yticks(range(0, 21, 5))
    ax.set_xlabel("Round trip to the drafter (ms)")
    ax.set_ylabel("Decode time per token (ms)")
    ax.set_title(f"On a real coding prompt a remote drafter stops\npaying at a round trip of about {even:.0f} ms",
                 loc="left", fontsize=12.5, fontweight="bold", color=TEXT, pad=40)
    ax.text(0, 1.03, "One real 8,192-token coding prompt, 1,024 tokens out, served three times at each point.\n"
            "Four A100s, fast verifier, draft depth 5, delay injected on every drafter call.",
            transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom", linespacing=1.3)
    fig.savefig(HERE / "figures/coding.png")
