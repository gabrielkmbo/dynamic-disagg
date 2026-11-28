"""Draw the link formula against Gabe's real cross-host KV transfers.

    ~/andrew/plot-venv/bin/python experiments/06-link-threshold/plot_handoffs.py
"""

import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from validate_handoffs import ROUND_TRIP_MS, gbps, handoffs, medians

HERE = Path(__file__).resolve().parent
COLOURS = {"G->T": "#257de0", "T->G": "#f47230"}
NAMES = {"G->T": "GPU to TPU", "T->G": "TPU to GPU"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white", "legend.frameon": False,
})

if __name__ == "__main__":
    fitted = {w: medians(handoffs(w)) for w in "BC"}
    tested = medians(handoffs("A"))
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for direction, colour in COLOURS.items():
        rate = statistics.mean(gbps(size, ms) for w in "BC" for (d, _), (size, ms, *_) in fitted[w].items()
                               if d == direction)
        line = lambda mb: (ROUND_TRIP_MS + mb * 8e6 / rate / 1e6) / 1000
        ax.plot([0, 320], [line(0), line(320)], color=colour, lw=2)
        ax.text(323, line(320), NAMES[direction], color=TEXT, fontsize=10, va="center", clip_on=False)
        for w in "BC":
            for (d, _), (size, ms, *_) in fitted[w].items():
                if d == direction:
                    ax.plot([size / 1e6], [ms / 1000], "o", ms=8, mfc="white", mec=colour, mew=2, zorder=4)
        for (d, _), (size, ms, *_) in tested.items():
            if d == direction:
                ax.plot([size / 1e6], [ms / 1000], "o", ms=9, color=colour, mec="white", mew=1.5, zorder=5)
    ax.plot([], [], "o", ms=9, color=MUTED, mec="white", mew=1.5, label="predicted first, then measured")
    ax.plot([], [], "o", ms=8, mfc="white", mec=MUTED, mew=2, label="used to fit the line")
    ax.legend(loc="upper left", fontsize=9, handletextpad=0.4)
    ax.set_xlim(0, 320)
    ax.set_ylim(0, 7.5)
    ax.set_xticks(range(0, 321, 80))
    ax.set_yticks(range(0, 8, 2))
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("KV cache size (MB)")
    ax.set_ylabel("Transfer time (s)")
    fig.savefig(HERE / "figures/handoff.png")
