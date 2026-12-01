"""DRAFT figures for the drafter step of the link story (REVIEW.md, Part 3). Not part of the story yet.

    draft-drafter-point.png   how the line is made: colocated time plus one round trip per drafter call (workload A, SD)
    draft-drafter-lines.png   the lines alone: decode speedup over no drafting against round trip, SD and SSD

Drawn from committed tables: 09-ssd-link/results/predicted.csv (the lines: greedy, SD and SSD decode
time per token at 16 round trips, medians over ten requests) and 08-link-map/results/drafter_requests.csv
(calls and decode time per request, for the slope).

    ~/andrew/plot-venv/bin/python experiments/link-story/drafter_draft.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from figsave import save

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
SD, SSD, TEXT, MUTED, GRID, LABEL = "#f47230", "#00a383", "#191919", "#666666", "#e6e6e6", "#3d3d3d"
SPEEDUP = r"TPOT speedup  $t_{\mathrm{greedy}}\,/\,t_{\mathrm{draft}}$"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": TEXT, "mathtext.fontset": "dejavusans",
    "axes.edgecolor": GRID, "axes.labelcolor": LABEL, "axes.labelsize": 11.5, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def lines():
    """workload -> list of (round trip ms, greedy, SD, SSD) decode ms per token."""
    out = {}
    with open(EXPERIMENTS / "09-ssd-link/results/predicted.csv") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["workload"], []).append((float(r["round_trip_ms"]), float(r["greedy_ms_per_token"]),
                                                      float(r["sd_ms_per_token"]), float(r["ssd_ms_per_token"])))
    return out


def break_even(points, column):
    """Round trip at which drafting is as slow as no drafting."""
    for a, b in zip(points, points[1:]):
        if a[column] < a[1] <= b[column]:
            return a[0] + (a[1] - a[column]) * (b[0] - a[0]) / (b[column] - a[column])


def drop(ax, x, top, colour):
    ax.plot([x, x], [0, top], color=colour, lw=1.2, ls=(0, (1, 2.2)), zorder=4)


def axis_marks(ax, marks, last=60):
    """Plain ticks at the ends; each break-even written on the axis in bold."""
    ax.set_xticks([0, last], ["0", f"{last}"])
    ax.xaxis.set_minor_locator(MultipleLocator(10))      # a vertical guide every 10 ms, without a label
    ax.tick_params(axis="x", which="minor", length=0)
    ax.grid(which="minor", axis="x", color=GRID, lw=1)
    for x, align in marks:
        ax.annotate(f"{int(x + 0.5)}", (x, 0), (0, -6), textcoords="offset points", color=TEXT, fontsize=11,
                    fontweight="bold", ha=align, va="top", annotation_clip=False)


def point():
    pts = lines()["A"]
    xs, greedy = [p[0] for p in pts], pts[0][1]
    sd = [p[2] for p in pts]
    star = break_even(pts, 2)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.6, 4.3), gridspec_kw={"wspace": 0.34})
    handles = left.plot(xs, sd, color=SD, lw=2.4, solid_capstyle="round", label=r"SD, modelled:  $t_0 + c\,R$")
    handles += left.plot([0, 60], [greedy, greedy], color=TEXT, lw=1.4, label=r"greedy, measured:  $t_{\mathrm{greedy}}$")
    left.text(1.8, sd[0] - 0.2, r"$t_0$", color=TEXT, fontsize=12, va="top")
    left.text(22, 8.0, r"slope $c$", color=TEXT, fontsize=11, ha="left", va="top")
    drop(left, star, greedy, TEXT)
    left.plot(star, greedy, "o", ms=7.5, mfc=SD, mec="white", mew=1.4, zorder=5)
    left.set_xlim(0, 60)
    left.set_ylim(0, 18)
    left.set_yticks(range(0, 19, 5))
    left.tick_params(axis="y", pad=9)
    axis_marks(left, [(star, "center")])
    left.set_xlabel("Round trip to the drafter, $R$ (ms)")
    left.set_ylabel("TPOT, $t$ (ms)")
    left.set_title("TPOT with a local drafter, plus one\nround trip per drafter call", loc="left", fontsize=11, color=TEXT, pad=10,
                   linespacing=1.35)
    left.legend(handles=handles, loc="upper left", frameon=False, fontsize=10.5, handlelength=1.6, borderaxespad=0.2)

    right.axhline(1.0, color=TEXT, lw=1.4)
    right.plot(xs, [greedy / v for v in sd], color=SD, lw=2.4, solid_capstyle="round")
    drop(right, star, 1.0, TEXT)
    right.plot(star, 1.0, "o", ms=7.5, mfc=SD, mec="white", mew=1.4, zorder=5)
    right.text(59, 1.06, "greedy", color=TEXT, fontsize=10.5, ha="right", va="bottom")
    right.set_xlim(0, 60)
    right.set_ylim(0, 3)
    right.set_yticks([0, 1, 2, 3])
    axis_marks(right, [(star, "center")])
    right.set_xlabel("Round trip to the drafter, $R$ (ms)")
    right.set_ylabel(SPEEDUP)
    right.set_title("The same, as a speedup\nover greedy", loc="left", fontsize=11, color=TEXT,
                    pad=10, linespacing=1.35)
    fig.suptitle("How the line is made: one round trip per drafter call", x=0.012, y=1.06, ha="left", va="top",
                 fontsize=13, fontweight="bold")
    fig.text(0.012, 0.955, r"Workload A, SD, one request at a time. $t_0$: TPOT with a local drafter. "
             "$c$: drafter calls per output token.\n"
             r"Both are measured on A100s, as is $t_{\mathrm{greedy}}$.", color=MUTED, fontsize=10.5, va="top",
             linespacing=1.4)
    fig.subplots_adjust(top=0.72)
    save(fig, HERE / "figures" / "draft-drafter-point.png", headings=[left, right])


def prediction():
    data = lines()
    names = {"A": "A   short prompt, long answer", "B": "B   long prompt, medium answer", "C": "C   long prompt, short answer"}
    detail = {"A": "576 → 1,472 tokens", "B": "1,728 → 320 tokens", "C": "1,984 → 64 tokens"}
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.1), sharey=True)
    handles = []
    for ax, w in zip(axes, "ABC"):
        pts = data[w]
        xs, greedy = [p[0] for p in pts], pts[0][1]
        ax.axhline(1.0, color=TEXT, lw=1.4)
        sd, ssd = break_even(pts, 2), break_even(pts, 3)
        same = abs(sd - ssd) < 1.5              # the two lines coincide: draw SD thin over a wide SSD
        handles = ax.plot(xs, [greedy / p[3] for p in pts], color=SSD, lw=4.4 if same else 2.6, solid_capstyle="round",
                          label="SSD")
        handles = ax.plot(xs, [greedy / p[2] for p in pts], color=SD, lw=1.8 if same else 2.6, solid_capstyle="round",
                          label="SD") + handles
        if w == "A":
            legend = handles
        if same:
            drop(ax, sd, 1.0, SD)
            ax.plot(sd, 1.0, "o", ms=7.5, mfc=SD, mec="white", mew=1.4, zorder=5)
            marks = [(sd, "center")]
        else:
            drop(ax, ssd, 1.0, SSD)
            drop(ax, sd, 1.0, SD)
            ax.plot(ssd, 1.0, "o", ms=7.5, mfc=SSD, mec="white", mew=1.4, zorder=5)
            ax.plot(sd, 1.0, "o", ms=7.5, mfc=SD, mec="white", mew=1.4, zorder=5)
            close = sd - ssd < 6
            marks = [(ssd, "right" if close else "center"), (sd, "left" if close else "center")]
        axis_marks(ax, marks)
        ax.set_title(f"{names[w]}\n{detail[w]}", loc="left", fontsize=10.5, color=TEXT, pad=8, linespacing=1.4)
        ax.set_xlim(0, 60)
        ax.set_ylim(0, 4.6)
        ax.set_yticks([0, 1, 2, 3, 4])
    axes[0].set_ylabel(SPEEDUP)
    axes[0].text(59, 1.08, "greedy", color=TEXT, fontsize=10.5, ha="right", va="bottom")
    fig.supxlabel("Round trip to the drafter, $R$ (ms)", fontsize=11.5, color=LABEL, y=0.035)
    fig.legend(handles=legend, loc="center left", bbox_to_anchor=(0.9, 0.45), frameon=False, fontsize=11,
               handlelength=1.6, labelspacing=0.7)
    fig.suptitle("Modelled: a remote drafter pays within a round trip of 44, 24 and 7 ms; SSD needs it closer",
                 x=0.012, y=1.06, ha="left", va="top", fontsize=13, fontweight="bold")
    fig.text(0.012, 0.965, "$t$: one request's TPOT. $t_{\\mathrm{greedy}}$: greedy decoding, with no drafter, measured.\n"
             "$t_{\\mathrm{draft}}$: with a remote drafter one round trip away, modelled from A100 runs with a local "
             "drafter.", color=MUTED,
             fontsize=10.5, va="top", linespacing=1.4)
    fig.subplots_adjust(top=0.7, wspace=0.1, bottom=0.17, right=0.885)
    save(fig, HERE / "figures" / "draft-drafter-lines.png")
    for w in "ABC":
        print(w, "break-even SD", round(break_even(data[w], 2), 1), "SSD", round(break_even(data[w], 3), 1),
              "speedup at 0:", round(data[w][0][1] / data[w][0][2], 2), round(data[w][0][1] / data[w][0][3], 2))


if __name__ == "__main__":
    point()
    prediction()
