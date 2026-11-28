"""Rebuild the two workload comparison figures from the saved CS349E measurements."""

import csv
from experiment_paths import HERE, RESULTS

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

JAN = HERE.parent / "04-workload-split-flash2" / "tpot26"
CASES = {
    "A": (576, 1472, 5, 900, "1P/3D"),
    "B": (1728, 320, 8.5, 510, "2P/2D"),
    "C": (1984, 64, 11.5, 690, "2P/2D"),
}
INK, SECONDARY, GRID = "#172d3a", "#4a6270", "#dee5e8"
LAYOUTS = {
    "1p3d": ("1P / 3D", "#11867e"),
    "2p2d": ("2P / 2D", "#d58a17"),
    "3p1d": ("3P / 1D", "#c6553f"),
    "coloc": ("4 colocated", "#344e68"),
}
HUES = {"a100": "#344e68", "mixed": "#137c77", "repeat": "#bb552d", "tpu": "#78689b"}


def read_csv(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def load_rows():
    rows = read_csv(RESULTS / "serving/fixed-rate-results.csv")
    for row in rows:
        for key in ("ttft_p90_ms", "tpot_p90_ms", "joint_pct", "ttft_slo_ms"):
            row[key] = float(row[key])
    return rows


def style():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#89999f",
            "text.color": INK,
            "xtick.color": SECONDARY,
            "ytick.color": SECONDARY,
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.unicode_minus": False,
        }
    )


def title(fig, heading, sub, x=0.078):
    fig.text(x, 0.973, heading, fontsize=21, weight="bold", va="top")
    fig.text(x, 0.911, sub, fontsize=11, color=SECONDARY, va="top")


def footer(fig, lines, x=0.078):
    fig.text(x, 0.025, lines, va="bottom", fontsize=9, color=SECONDARY, linespacing=1.5)


def rate_figure(rows):
    table = read_csv(JAN / "goodput.csv")
    assert len(table) == 52 and all(r["goodput_kind"] == "~" for r in table)
    fig = plt.figure(figsize=(12.2, 7.0))
    title(
        fig,
        "Jan’s four-A100 sweep and Gabe’s mixed-system trials",
        "Curves show the rate at 90% joint SLO attainment. Diamonds mark the three rates tested on the mixed system.",
    )
    ax = fig.add_axes([0.078, 0.237, 0.825, 0.503])
    ax.set_axisbelow(True)
    ax.grid(axis="both", color=GRID, linewidth=0.65)
    ax.set_xscale("log")
    ax.set_xlim(2250, 26)
    ax.set_ylim(0, 21.7)
    ax.set_xticks(
        [2048, 1024, 512, 256, 128, 64, 32],
        ["2,048", "1,024", "512", "256", "128", "64", "32"],
    )
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(np.arange(0, 21, 2.5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_xlabel("Output length (tokens, log scale)", labelpad=8)
    ax.set_ylabel("Goodput (requests/s)", labelpad=8)
    top = ax.secondary_xaxis("top")
    unique = sorted({int(r["osl"]) for r in table}, reverse=True)
    top.set_xticks(
        unique, [f"{2048 - n:,}" for n in unique], rotation=52, ha="left", fontsize=8
    )
    top.xaxis.set_minor_locator(NullLocator())
    top.set_xlabel("Input length (tokens)", labelpad=4)
    right = ax.secondary_yaxis(
        "right", functions=(lambda r: r * 2.048, lambda k: k / 2.048)
    )
    right.set_yticks([0, 10, 20, 30, 40])
    right.set_ylabel("Input + output (thousand tokens/s)", labelpad=9)
    for key, (label, color) in LAYOUTS.items():
        group = sorted(
            (r for r in table if r["layout"] == key), key=lambda r: int(r["isl"])
        )
        x = [int(r["osl"]) for r in group]
        y = [float(r["goodput_rps"]) for r in group]
        ax.plot(x, y, color=color, lw=2.2, zorder=2)
        for r, xi, yi in zip(group, x, y):
            ax.scatter(
                xi,
                yi,
                marker={"TTFT": "o", "TPOT": "^"}[r["fail_cause"]],
                s=45,
                color=color,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
    for w, (isl, osl, rate, n, layout) in CASES.items():
        orig = next(r for r in rows if r["workload"] == w and r["system"] == "mixed")
        ax.axvline(osl, color="#779098", ls=(0, (3, 4)), lw=0.9, zorder=1)
        ax.scatter(
            osl,
            rate,
            marker="D",
            s=88,
            edgecolor=INK,
            linewidth=1.8,
            facecolor="white",
            zorder=5,
        )
        ax.text(
            osl * 0.965,
            21.10,
            f"{w}   {rate:g}/s",
            fontsize=11,
            weight="bold",
            va="top",
            color=INK,
        )
        desc = f"{orig['joint_pct']:.1f}% joint".replace(".0%", "%")
        if w == "C":
            repeat = next(r for r in rows if r["system"] == "repeat")
            if repeat["joint_pct"] == orig["joint_pct"]:
                desc += " · both runs"
        ax.text(osl * 0.965, 19.8, desc, fontsize=9.2, color=INK, va="top")
    keys = [
        Line2D([], [], color=color, lw=2.4, label=label)
        for label, color in LAYOUTS.values()
    ]
    keys += [
        Line2D([], [], marker=m, ms=6, linestyle="", color="#667880", label=t)
        for m, t in [("o", "TTFT fails first"), ("^", "TPOT fails first")]
    ]
    fig.legend(
        handles=keys,
        loc="center",
        bbox_to_anchor=(0.495, 0.105),
        ncol=6,
        frameon=False,
        fontsize=9.5,
        handlelength=1.8,
        columnspacing=1.6,
    )
    footer(
        fig,
        "Every request has 2,048 total tokens. Mixed placements use TPU prefill for A and B, and TPU decode for C.\nJan’s curves interpolate the 90% crossing between measured rates. Each labeled mixed point is a single offered rate.",
    )
    return fig


def metrics_figure(rows):
    fig = plt.figure(figsize=(13.4, 7.45))
    title(
        fig,
        "Latency and SLO attainment at the selected rates",
        "Each row uses Jan’s trace and seed. P and D count prefill and decode replicas. Dashed marks show the SLO targets.",
        x=0.045,
    )
    top, bottom = 0.79, 0.19
    columns = [(0.045, 0.237), (0.295, 0.225), (0.555, 0.18), (0.778, 0.185)]
    axes = [fig.add_axes([l, bottom, width, top - bottom]) for l, width in columns]
    lab, ttft, tpot, joint = axes
    ypos = {}
    sections = {}
    y = 0
    for w in CASES:
        sections[w] = y
        for r in (r for r in rows if r["workload"] == w):
            y += 1
            ypos[(w, r["system"])] = y
        y += 1.45
    ymax = y - 0.6
    for a in axes:
        a.set_ylim(ymax, -0.5)
        a.set_yticks([])
        for side in ("left", "right", "top"):
            a.spines[side].set_visible(False)
        for w, ys in sections.items():
            if w != "A":
                a.axhline(ys - 0.65, color=GRID, lw=0.85, zorder=0)
        a.tick_params(axis="x", labelsize=9, length=3, pad=5, color="#8da0a8")
    lab.set_xlim(0, 1)
    lab.set_axis_off()
    for a, caption in zip(
        axes,
        [
            "Workload and placement",
            "p90 TTFT (ms, log scale)",
            "p90 TPOT (ms)",
            "Joint attainment (%)",
        ],
    ):
        a.set_title(caption, fontsize=12, loc="left", pad=12, weight="bold")
    ttft.set_xscale("log")
    ttft.set_xlim(10, 750000)
    ttft.xaxis.set_minor_locator(NullLocator())
    ttft.set_xticks([10, 100, 1000, 10000, 100000], ["10", "100", "1k", "10k", "100k"])
    tpot.set_xlim(0, 112)
    tpot.set_xticks([0, 25, 50, 75, 100])
    joint.set_xlim(-6, 113)
    joint.set_xticks([0, 25, 50, 75, 100])
    for a in axes[1:]:
        a.grid(axis="x", color=GRID, linewidth=0.65, zorder=0)
    guide = dict(color="#88979c", lw=1.25, linestyle=(0, (3, 3)), zorder=1)
    for w, ys in sections.items():
        isl, osl, rate, count, layout = CASES[w]
        group = [r for r in rows if r["workload"] == w]
        lab.text(
            0,
            ys,
            f"{w}   {rate:g} req/s   ·   {layout}",
            fontsize=11.1,
            weight="bold",
            va="center",
        )
        for a, slo in ((ttft, group[0]["ttft_slo_ms"]), (tpot, 26), (joint, 90)):
            a.plot([slo, slo], [ys + 0.55, ys + len(group) + 0.45], **guide)
        for r in group:
            yy = ypos[(w, r["system"])]
            c = HUES[r["system"]]
            lab.text(0.045, yy, r["label"], fontsize=10, color=c, va="center")
            for a, k in (
                (ttft, "ttft_p90_ms"),
                (tpot, "tpot_p90_ms"),
                (joint, "joint_pct"),
            ):
                val = r[k]
                a.scatter(
                    val,
                    yy,
                    s=40,
                    color=c,
                    marker="D" if r["system"] == "repeat" else "o",
                    zorder=3,
                    edgecolor="white",
                    linewidth=0.7,
                )
                label = (
                    f"{val:,.0f}" if val >= 1000 else f"{val:.1f}".removesuffix(".0")
                )
                if a is joint:
                    label += "%"
                align = (
                    "right"
                    if (a is joint and val >= 95)
                    or (a is ttft and val > 50000)
                    or (a is tpot and val > 85)
                    else "left"
                )
                a.annotate(
                    label,
                    (val, yy),
                    xytext=(-6 if align == "right" else 6, 0),
                    textcoords="offset points",
                    ha=align,
                    va="center",
                    fontsize=9.3,
                    color=c,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.3),
                    zorder=4,
                )
    footer(
        fig,
        "TPOT target 26 ms. TTFT targets for A, B and C are 171, 443 and 509 ms. Joint target 90%.\nA/B four-A100 results are Jan’s. His published C at 12/s scored 95.14%. The four-A100 C control here ran at 11.5/s.\nTPU decoders used 16 slots and A100 decoders used 64. Mixed runs modeled KV at 100 Gb/s + 0.05 ms. The four-A100 C control used native NCCL.\nThe first mixed C run shared hosts with B on separate chips. The C repeat ran alone.",
        x=0.045,
    )
    return fig


def main():
    style()
    rows = load_rows()
    with PdfPages(HERE / "figures/serving/baseline-comparison.pdf") as pdf:
        for render in (rate_figure, metrics_figure):
            fig = render(rows)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
