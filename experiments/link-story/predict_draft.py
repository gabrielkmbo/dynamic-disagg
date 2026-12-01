"""DRAFT figures for the prediction step of the link story (REVIEW.md). Not part of the story yet.

    draft-predict-point.png   how one point of the blue line is made, and what the y axis is (workload B)
    draft-predict-lines.png   the blue lines alone: sustainable rate, split / colocated, against bandwidth

Two steps, because the calculator and matplotlib live in different environments:

    source ~/andrew/gpu_env.sh
    CUDA_VISIBLE_DEVICES= PYTHONPATH=. nice -n 19 python experiments/link-story/predict_draft.py --compute
    ~/andrew/plot-venv/bin/python experiments/link-story/predict_draft.py

--compute runs experiment 07's calculator (CPU only) for workload B at three bandwidths over a ladder
of request rates, one arrival seed, and writes results/predict_curves.csv. The lines themselves are
experiment 07's committed goodput.csv; the colocated ladder is Jan's measured tpot26/goodput.csv.
"""

import csv
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
CURVES = HERE / "results" / "predict_curves.csv"
SHOWN = (5.0, 10.0, 14.0, 17.0, 26.0)        # bandwidths drawn for workload B
SEED = 1234
SPLIT = {"A": ("1p3d", "576"), "B": ("2p2d", "1728"), "C": ("3p1d", "1984")}


def compute():
    sys.path.insert(0, str(EXPERIMENTS / "07-link-goodput"))
    import sweep
    w = sweep.load_workloads()["B"]
    with open(CURVES, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["workload", "bandwidth_gbps", "seed", "rate", "attainment_pct"])
        for gbps in SHOWN:
            for k in range(4, 57):              # 1.0 to 14.0 requests per second
                rate = k / 4
                row = w.evaluate(rate, SEED, ("fifo", gbps, sweep.LATENCY_S))
                out.writerow(["B", gbps, SEED, rate, f"{row['attainment_pct']:.3f}"])


def crossing(points, level=90.0):
    """Where attainment falls through `level`: Jan's goodput, interpolated between pass and fail."""
    for (r0, a0), (r1, a1) in zip(points, points[1:]):
        if a0 >= level > a1:
            return r0 + (a0 - level) * (r1 - r0) / (a0 - a1)
    return None


def table(relative):
    with open(EXPERIMENTS / relative) as f:
        return list(csv.DictReader(f))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figsave import save
    from matplotlib.ticker import FuncFormatter

    line_blue, text, muted, grid = "#257de0", "#191919", "#666666", "#e6e6e6"
    shade = dict(zip(SHOWN, ("#bcd8f8", "#8bb9ef", "#5996e4", "#2c72cf", "#113c82")))
    label = "#3d3d3d"
    ratio_label = r"Goodput ratio  $G_{\mathrm{disagg}}\,/\,G_{\mathrm{coloc}}$"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": text, "mathtext.fontset": "dejavusans",
        "axes.edgecolor": grid, "axes.labelcolor": label, "axes.labelsize": 11.5, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.color": muted, "ytick.color": muted,
        "axes.grid": True, "grid.color": grid, "grid.linewidth": 1, "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 3, "savefig.dpi": 200, "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })
    ratios = {}
    for r in table("07-link-goodput/results/goodput.csv"):
        if r["sharing"] == "fifo" and not r["note"]:
            ratios.setdefault(r["workload"], {}).setdefault(float(r["bandwidth_gbps"]), []).append(float(r["ratio"]))
    lines = {w: sorted((b, statistics.median(v)) for b, v in by.items()) for w, by in ratios.items()}
    jan = {(r["layout"], r["isl"]): r for r in table("04-workload-split-flash2/tpot26/goodput.csv")}
    coloc = jan["coloc", "1728"]
    coloc_pts = list(zip(map(float, coloc["rates_tested"].split()), map(float, coloc["attainments"].split())))
    coloc_rate = float(coloc["goodput_rps"])
    curves = {}
    for r in table("link-story/results/predict_curves.csv"):
        curves.setdefault(float(r["bandwidth_gbps"]), []).append((float(r["rate"]), float(r["attainment_pct"])))

    # -- how one point is made: six goodputs, five of the split and one colocated -------------
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.6, 4.4), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.34})
    left.axhline(90, color=text, lw=1.1, ls=(0, (4, 3)))
    marks, handles = [], []
    for gbps in SHOWN:
        pts = sorted(curves[gbps])
        rate = crossing(pts)
        handles += left.plot(*zip(*pts), color=shade[gbps], lw=2.4, solid_capstyle="round",
                             label=f"disagg, {gbps:g} Gb/s link:  $G$ = {rate:.1f}")
        marks.append((gbps, rate))
        left.plot([rate, rate], [0, 90], color=shade[gbps], lw=1, ls=(0, (1, 2)))
        left.plot(rate, 90, "o", ms=8, mfc="white", mec=shade[gbps], mew=2, zorder=5)
    handles += left.plot(*zip(*coloc_pts), color=text, lw=1.6, marker="o", ms=4.5, zorder=4,
                         label=f"coloc:  $G$ = {coloc_rate:.1f}")
    left.plot([coloc_rate, coloc_rate], [0, 90], color=text, lw=1, ls=(0, (1, 2)))
    left.plot(coloc_rate, 90, "o", ms=8, mfc="white", mec=text, mew=2, zorder=6)
    left.set_xlim(1, 14.3)
    left.set_ylim(0, 105)
    left.set_yticks([0, 25, 50, 75, 90, 100])
    left.set_xticks(range(2, 15, 2))
    left.set_xlabel(r"Request rate $\lambda$ (RPS)")
    left.set_ylabel(r"SLO attainment $A(\lambda)$ (%)")
    left.set_title("Goodput $G$ (the sustainable rate): the highest\nrequest rate with $A(\\lambda) \\geq$ 90%", loc="left", fontsize=11,
                   color=text, pad=10, linespacing=1.35)

    right.axhline(1.0, color=text, lw=1.4)
    right.plot([b for b, _ in lines["B"]], [v for _, v in lines["B"]], color=line_blue, lw=2.2, solid_capstyle="round")
    for gbps, rate in marks:
        right.plot(gbps, rate / coloc_rate, "o", ms=9, mfc=shade[gbps], mec="white", mew=1.4, zorder=5)
    right.text(0.33, 1.03, "colocated", color=text, fontsize=10.5, va="bottom")
    right.set_xscale("log")
    right.set_xlim(0.3, 100)
    right.set_ylim(0, 2.05)
    right.set_xticks([1, 10, 100], ["1", "10", "100"])
    right.tick_params(which="minor", color=grid)
    right.set_yticks([0, 0.5, 1.0, 1.5, 2.0], ["0", "0.5", "1", "1.5", "2"])
    right.grid(which="minor", axis="x", color="#f0f0f0", lw=0.7)
    right.set_xlabel("Link bandwidth (Gb/s)")
    right.set_ylabel(ratio_label)
    right.set_title("Each goodput, over the colocated\ngoodput, is one point of the line", loc="left", fontsize=11,
                    color=text, pad=10, linespacing=1.35)
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.905, 0.48), frameon=False, fontsize=10.5,
               handlelength=1.6, labelspacing=0.75, title="Disagg is modelled; coloc is\nmeasured runs. $G$ in RPS.",
               title_fontsize=9.5, alignment="left")
    fig.suptitle("How the line is made: one goodput per bandwidth", x=0.012, y=1.04, ha="left", va="top", fontsize=13,
                 fontweight="bold")
    fig.text(0.012, 0.955, "Workload B on four A100s (2 prefill + 2 decode when disaggregated).", color=muted, fontsize=10.5,
             va="top")
    fig.subplots_adjust(top=0.77, right=0.89)
    save(fig, HERE / "figures" / "draft-predict-point.png", headings=[left, right])

    # -- the lines alone ---------------------------------------------------------------------
    names = {"A": "A   short prompt, long answer", "B": "B   long prompt, medium answer", "C": "C   long prompt, short answer"}
    detail = {"A": "576 → 1,472 tokens", "B": "1,728 → 320 tokens", "C": "1,984 → 64 tokens"}
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.1), sharex=True, sharey=True)
    for ax, w in zip(axes, "ABC"):
        xs, ys = zip(*lines[w])
        ax.axhline(1.0, color=text, lw=1.4)
        ax.plot(xs, ys, color=line_blue, lw=2.6, solid_capstyle="round")
        cross = next((x0 + (1 - y0) * (x1 - x0) / (y1 - y0) for (x0, y0), (x1, y1) in zip(lines[w], lines[w][1:])
                      if y0 < 1 <= y1), None)
        if cross:   # where the line reaches colocated: a dotted drop to the x axis, labelled there
            ax.plot([cross, cross], [0, 1.0], color=text, lw=1.1, ls=(0, (1, 2.2)), zorder=4)
            ax.plot(cross, 1.0, "o", ms=7.5, mfc=line_blue, mec="white", mew=1.4, zorder=5)
            ax.annotate(f"{cross:.0f}", (cross, 0), (0, -6), textcoords="offset points", color=text, fontsize=11,
                        fontweight="bold", ha="center", va="top", annotation_clip=False)
        below = ys[-1] < 1      # keep the level's label clear of the colocated line
        ax.text(95, ys[-1] + (-0.05 if below else 0.05), f"{ys[-1]:.2f}", color=text, fontsize=10.5, ha="right",
                va="top" if below else "bottom")
        ax.set_title(f"{names[w]}\n{detail[w]}", loc="left", fontsize=10.5, color=text, pad=8, linespacing=1.4)
        ax.set_xscale("log")
        ax.set_xlim(0.3, 100)
        ax.set_ylim(0, 2.05)
        ax.set_xticks([1, 10, 100], ["1", "10", "100"])
        ax.tick_params(which="minor", color=grid)
        ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0], ["0", "0.5", "1", "1.5", "2"])
        ax.grid(which="minor", axis="x", color="#f0f0f0", lw=0.7)
    axes[0].set_ylabel(ratio_label)
    axes[0].text(0.36, 1.04, "colocated", color=text, fontsize=10.5, va="bottom")
    fig.supxlabel("Link bandwidth (Gb/s)", fontsize=11.5, color=label, y=0.035)
    fig.suptitle("Modelled: disaggregating prefill and decode pays above about 20 Gb/s for B, 29 for C",
                 x=0.012, y=1.06, ha="left", va="top", fontsize=13, fontweight="bold")
    fig.text(0.012, 0.965, "Goodput $G$: the highest request rate (RPS) at which at least 90% of requests meet the SLO.\n"
             "$G_{\\mathrm{disagg}}$ is modelled; $G_{\\mathrm{coloc}}$ is measured on the same four A100s.",
             color=muted, fontsize=10.5, va="top", linespacing=1.4)
    fig.subplots_adjust(top=0.7, wspace=0.1, bottom=0.17)
    save(fig, HERE / "figures" / "draft-predict-lines.png")
    print("crossings, workload B, seed", SEED, [(g, round(r, 2), round(r / coloc_rate, 3)) for g, r in marks])


if __name__ == "__main__":
    compute() if "--compute" in sys.argv else plot()
