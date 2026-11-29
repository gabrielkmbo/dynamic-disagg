"""Draw the pilot's two views: lone transfers against the line, queued ones against the pipe.

    python3 experiments/13-link-pilot/score.py
    ~/andrew/plot-venv/bin/python experiments/13-link-pilot/plot.py
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
STREAMS = {8: ("#257de0", "o", -5), 16: ("#f47230", "s", 0), 32: ("#00b894", "^", 5)}   # colour, marker, dodge (MB)
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def table(name):
    with open(HERE / "results" / name) as f:
        return list(csv.DictReader(f))


def lone(n):
    rows = [json.loads(line) for line in (HERE / "results" / f"cross-{n}.jsonl").read_text().splitlines()]
    return [(r["bytes"] / 1e6, 1e3 * (r["done_t"] - r["start_t"])) for r in rows if r["stage"] in ("lone1", "lone2")]


if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    fits = {int(r["streams"]): r for r in table("summary.csv") if r["run"].startswith("cross") and r.get("rho")}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"wspace": 0.28})

    for n, (colour, marker, dodge) in STREAMS.items():
        gbps, latency = float(fits[n]["gbps"]), float(fits[n]["latency_ms"])
        left.plot([0, 310], [latency, latency + 310 * 8 / gbps], color=colour, lw=2, solid_capstyle="round")
        xs, ys = zip(*lone(n))
        left.plot([x + dodge for x in xs], ys, marker, ms=6.5, mfc=colour, mec="white", mew=0.8, ls="none",
                  label=f"{n} streams: {gbps:.1f} Gb/s + {latency:.0f} ms")
    left.set_xlim(0, 320)
    left.set_ylim(0, 580)
    left.set_xticks([84.9, 254.8, 292.6], ["A\n85", "B\n255", "C\n293"])
    left.set_xlabel("cache size (MB)")
    left.set_ylabel("transfer time (ms)")
    left.set_title("Lone transfers, 10 per size; lines are least-squares fits", loc="left", fontsize=10.5,
                   color=TEXT, pad=10)
    left.legend(loc="upper left", frameon=False, fontsize=9, handletextpad=0.3, borderaxespad=0.2)

    top = 8.5
    right.plot([0, top], [0, top], color=TEXT, lw=1.2)
    right.text(6.3, 6.0, "measured = model", color=MUTED, fontsize=9, rotation=40, ha="center", va="top")
    queued = table("replay.csv")
    for n, (colour, marker, _) in STREAMS.items():
        pts = [(float(r["model_s"]), float(r["measured_s"])) for r in queued if int(r["streams"]) == n]
        right.plot(*zip(*pts), marker, ms=5, mfc=colour, mec="white", mew=0.6, ls="none", label=f"{n} streams")
    right.set_xlim(0, top)
    right.set_ylim(0, top)
    right.set_aspect("equal")
    right.set_xlabel("handoff delay the pipe model gives (s)")
    right.set_ylabel("measured handoff delay (s)")
    right.set_title("100 queued C-sized transfers per stream count, same arrivals", loc="left", fontsize=10.5,
                    color=TEXT, pad=10)
    right.legend(loc="lower right", frameon=False, fontsize=9, handletextpad=0.3)

    fig.suptitle("Link pilot: KV-sized buffers from the TPU VM's memory to the GPU host's, 29 Nov 2026",
                 x=0.07, ha="left", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(HERE / "figures" / "pilot.png")
