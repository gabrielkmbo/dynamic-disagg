"""DRAFT figure for the conclusion of the link story (REVIEW.md, Part 4). Not part of the story yet.

    draft-map.png   link bandwidth against round trip, one panel per workload, with only the break-evens:
                    PD disagg (a bandwidth, Part 2), remote SD and SSD drafters (a round trip, Part 3),
                    and our link.

Drawn from committed tables: 07-link-goodput/results/goodput.csv and 09-ssd-link/results/predicted.csv.

    ~/andrew/plot-venv/bin/python experiments/link-story/map_draft.py
"""

import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from figsave import save

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
PD, SD, SSD, TEXT, MUTED, GRID, LABEL = "#257de0", "#f47230", "#00a383", "#191919", "#666666", "#e6e6e6", "#3d3d3d"
OUR_LINK = (10.0, 33.0)                         # Gb/s, ms round trip

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": TEXT, "mathtext.fontset": "dejavusans",
    "axes.edgecolor": GRID, "axes.labelcolor": LABEL, "axes.labelsize": 11.5, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 3, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def table(relative):
    with open(EXPERIMENTS / relative) as f:
        return list(csv.DictReader(f))


def bandwidth_break_even():
    """Workload -> Gb/s at which the median goodput ratio reaches 1 (none for A)."""
    ratios = {}
    for r in table("07-link-goodput/results/goodput.csv"):
        if r["sharing"] == "fifo" and not r["note"]:
            ratios.setdefault(r["workload"], {}).setdefault(float(r["bandwidth_gbps"]), []).append(float(r["ratio"]))
    out = {}
    for w, by in ratios.items():
        line = sorted((b, statistics.median(v)) for b, v in by.items())
        out[w] = next((x0 + (1 - y0) * (x1 - x0) / (y1 - y0) for (x0, y0), (x1, y1) in zip(line, line[1:])
                       if y0 < 1 <= y1), None)
    return out


def round_trip_break_even():
    """Workload -> (SD, SSD) round trip in ms at which the TPOT speedup over greedy reaches 1."""
    rows, out = table("09-ssd-link/results/predicted.csv"), {}
    for w in "ABC":
        pts = [(float(r["round_trip_ms"]), float(r["greedy_ms_per_token"]), float(r["sd_ms_per_token"]),
                float(r["ssd_ms_per_token"])) for r in rows if r["workload"] == w]
        out[w] = tuple(next(a[0] + (a[1] - a[k]) * (b[0] - a[0]) / (b[k] - a[k]) for a, b in zip(pts, pts[1:])
                            if a[k] < a[1] <= b[k]) for k in (2, 3))
    return out


def main():
    gbps, trips = bandwidth_break_even(), round_trip_break_even()
    names = {"A": "A   short prompt, long answer", "B": "B   long prompt, medium answer", "C": "C   long prompt, short answer"}
    detail = {"A": "576 → 1,472 tokens", "B": "1,728 → 320 tokens", "C": "1,984 → 64 tokens"}
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.2), sharex=True, sharey=True)
    for ax, w in zip(axes, "ABC"):
        sd, ssd = trips[w]
        same = abs(sd - ssd) < 1.5
        ax.axhline(ssd, color=SSD, lw=4.4 if same else 2.6, solid_capstyle="round")
        ax.axhline(sd, color=SD, lw=1.8 if same else 2.6, solid_capstyle="round")
        bold = dict(color=TEXT, fontsize=11, fontweight="bold", ha="left")
        if same:
            ax.text(0.36, sd + 1.6, f"{int(sd + 0.5)} ms", va="bottom", **bold)
        else:
            ax.text(0.36, sd + 1.2, f"{int(sd + 0.5)} ms", va="bottom", **bold)
            ax.text(0.36, ssd - 1.4, f"{int(ssd + 0.5)} ms", va="top", **bold)
        if gbps[w]:
            ax.axvline(gbps[w], color=PD, lw=2.6)
            ax.annotate(f"{gbps[w]:.0f}", (gbps[w], 0), (0, -6), textcoords="offset points", color=TEXT, fontsize=11,
                        fontweight="bold", ha="center", va="top", annotation_clip=False)
        else:
            ax.text(92, 2.5, "PD disagg never pays", color=TEXT, fontsize=10.5, ha="right", va="bottom")
        ax.plot(*OUR_LINK, "o", ms=8.5, mfc=TEXT, mec="white", mew=1.6, zorder=6)
        ax.set_title(f"{names[w]}\n{detail[w]}", loc="left", fontsize=10.5, color=TEXT, pad=8, linespacing=1.4)
        ax.set_xscale("log")
        ax.set_xlim(0.3, 100)
        ax.set_ylim(0, 60)
        ax.set_xticks([1, 10, 100], ["1", "10", "100"])
        ax.tick_params(which="minor", color=GRID)
        ax.set_yticks([0, 20, 40, 60])
        ax.grid(which="minor", axis="x", color="#f0f0f0", lw=0.7)
    axes[0].set_ylabel("Round trip, $R$ (ms)")
    fig.supxlabel("Link bandwidth (Gb/s)", fontsize=11.5, color=LABEL, y=0.035)
    handles = [Line2D([], [], color=PD, lw=2.6, label="PD disagg break-even"),
               Line2D([], [], color=SD, lw=2.6, label="SD break-even"),
               Line2D([], [], color=SSD, lw=2.6, label="SSD break-even"),
               Line2D([], [], color=TEXT, lw=0, marker="o", ms=8.5, mec="white", mew=1.6, label="our link (10 Gb/s, 33 ms)")]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.9, 0.45), frameon=False, fontsize=10.5,
               handlelength=1.6, labelspacing=0.9)
    fig.suptitle("Modelled: PD disagg needs bandwidth; a remote drafter needs a short round trip", x=0.012, y=1.06,
                 ha="left", va="top", fontsize=13, fontweight="bold")
    fig.text(0.012, 0.965, "The break-evens of Parts 2 and 3 on one plane. PD disagg pays to the right of its line; "
             "a remote drafter pays below its line.", color=MUTED, fontsize=10.5, va="top")
    fig.subplots_adjust(top=0.74, wspace=0.1, bottom=0.17, right=0.885)
    save(fig, HERE / "figures" / "draft-map.png")
    print({w: (round(gbps[w], 1) if gbps[w] else None, tuple(round(v, 1) for v in trips[w])) for w in "ABC"})


if __name__ == "__main__":
    main()
