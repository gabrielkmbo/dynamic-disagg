"""Figures for experiment 2 (styled like scripts/plot.py)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import COLORS, LABELS, SPLITS, S, cells, crossing

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


OUT = HERE  # analyze.py points this elsewhere for re-scored figure sets
TAG = ""    # e.g. "TPOT SLO 26 ms (re-scored)", appended to each figure's title


def save(fig, name):
    if TAG:
        sup = fig._suptitle.get_text() if fig._suptitle else None
        if sup:
            fig.suptitle(f"{sup}\n{TAG}", fontsize=fig._suptitle.get_fontsize())
        else:
            fig.suptitle(TAG, fontsize=9, color="0.3")
    fig.savefig(OUT / f"{name}.png", dpi=180)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def tent(rho, n_p, n_d):
    return np.minimum(n_p / rho, n_d) * (1 + rho) / 4


def seed_ranges(rows, table, ekey="eta", fkey="fungible_rps"):
    """eta range per (layout, isl) over seeds that were run (confirm stage); bracketed seeds only."""
    out = {}
    for t in table:
        etas = [t[ekey]] if t[ekey] is not None else []
        for seed in sorted({r["seed"] for r in rows} - {1234}):
            runs = cells(rows, seed).get((t["layout"], t["isl"]))
            if runs:
                g, kind = crossing([(r["rate"], r["attainment_pct"]) for r in runs])
                if kind == "~":  # a bound at another seed would be drawn as if it were measured
                    etas.append(g / t[fkey])
        if len(etas) > 1:
            out[(t["layout"], t["isl"])] = (min(etas), max(etas))
    return out


def phase_balance(rows, table, layouts, xkey, ekey, fkey, name):
    ranges = seed_ranges(rows, table, ekey, fkey)
    rhos = [t[xkey] for t in table]
    grid = np.geomspace(min(rhos) / 1.3, max(rhos) * 1.3, 400)

    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    for lay in layouts:
        pts = sorted((t for t in table if t["layout"] == lay and t[ekey] is not None),
                     key=lambda t: t[xkey])
        c = COLORS[lay]
        ax.plot([t[xkey] for t in pts], [t[ekey] for t in pts], "-", color=c, lw=1.6,
                label=LABELS[lay])
        for t in pts:
            hollow = t["goodput_kind"] != "~"
            ax.plot(t[xkey], t[ekey], "o", ms=6, color=c, mfc="white" if hollow else c, mew=1.5)
            if (lay, t["isl"]) in ranges:
                lo, hi = ranges[(lay, t["isl"])]
                ax.errorbar(t[xkey], t[ekey], yerr=[[t[ekey] - lo], [hi - t[ekey]]], color=c,
                            capsize=3, lw=1)
        if lay in SPLITS:
            n_p, n_d = SPLITS[lay]
            ax.plot(grid, tent(grid, n_p, n_d), "-", color=c, lw=0.8, alpha=0.45)
            ax.axvline(n_p / n_d, color=c, ls="--", lw=1, alpha=0.8)
    ax.plot([], [], "-", color="0.5", lw=0.8, alpha=0.6, label="tent model")
    if any(t["goodput_kind"] != "~" for t in table):
        ax.plot([], [], "o", color="0.3", mfc="white", label="bound (≥ / <)")
    ax.set_xscale("log")
    ax.set_xlabel("phase demand ratio ρ = T_p / T_d" + (" (calibration model)" if xkey == "rho" else " (refit to core sweep)"))
    ax.set_ylabel("η = goodput / fungible bound 4/(T_p+T_d)")
    ax.set_ylim(0, max(1.15, max(t[ekey] or 0 for t in table) * 1.08))
    ax.grid(alpha=0.15)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_title("Goodput vs phase balance (S = ISL + OSL = 2048)")
    save(fig, name)


# Single-hue sequential ramp (light -> dark blue); markers get a thin gray edge so the lightest step reads on white.
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95",
            "#104281", "#0d366b"]


def goodput_isl_osl(table, layouts):
    """One panel per layout: ISL vs OSL, marker color = goodput on one shared scale."""
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    pts = [t for t in table if t["goodput_rps"] is not None and t["layout"] in layouts]
    norm = Normalize(min(t["goodput_rps"] for t in pts), max(t["goodput_rps"] for t in pts))
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.6), layout="constrained", sharex=True, sharey=True)
    for ax, lay in zip(axes.flat, layouts):
        cell = sorted((t for t in pts if t["layout"] == lay), key=lambda t: t["isl"])
        ax.plot([0, S], [S, 0], "-", color="0.85", lw=1, zorder=0)
        ax.scatter([t["isl"] for t in cell], [S - t["isl"] for t in cell],
                   c=[t["goodput_rps"] for t in cell], cmap=cmap, norm=norm, s=90,
                   edgecolors="0.55", linewidths=0.6, zorder=2)
        best = max(cell, key=lambda t: t["goodput_rps"])
        ax.scatter([best["isl"]], [S - best["isl"]], s=230, facecolors="none", edgecolors="0.15",
                   linewidths=1.2, zorder=3)
        ax.annotate(f"max {best['goodput_rps']:.1f} rps\nISL {best['isl']} / OSL {S - best['isl']}",
                    (best["isl"], S - best["isl"]), xytext=(0.62, 0.78), textcoords="axes fraction",
                    ha="left", va="bottom", fontsize=8, color="0.2",
                    arrowprops=dict(arrowstyle="-", color="0.5", lw=0.8, shrinkB=9))
        if lay in SPLITS:
            n_p, n_d = SPLITS[lay]
            ax.set_title(f"{LABELS[lay]}  (ρ* = {n_p / n_d:.3g})", fontsize=10)
        else:
            ax.set_title(LABELS[lay], fontsize=10)
        ax.set_xlim(0, S)
        ax.set_ylim(0, S)
        ax.set_aspect("equal")
        ax.grid(alpha=0.15)
    for ax in axes[1]:
        ax.set_xlabel("ISL (prompt tokens)")
    for ax in axes[:, 0]:
        ax.set_ylabel("OSL (output tokens)")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=0.8,
                      label="goodput (rps at 90% joint attainment; same scale in all panels)")
    cb.outline.set_visible(False)
    fig.suptitle("Goodput by workload (every workload has ISL + OSL = 2048)", fontsize=11)
    save(fig, "goodput_isl_osl")


def phase_balance_vs_coloc(rows, table, xkey, ekey, fkey, name="phase_balance_vs_coloc"):
    """Each split's goodput divided by colocated goodput at the same workload (model-free y-axis)."""
    coloc = {t["isl"]: t["goodput_rps"] for t in table if t["layout"] == "coloc" and t["goodput_rps"]}
    coloc_kind = {t["isl"]: t["goodput_kind"] for t in table if t["layout"] == "coloc"}
    if not coloc:
        return
    ranges = seed_ranges(rows, table, ekey, fkey)
    xs_all = [t[xkey] for t in table if t["isl"] in coloc]
    grid = np.geomspace(min(xs_all) / 1.3, max(xs_all) * 1.3, 400)
    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    ax.axhline(1, color="0.35", lw=1, label="colocated (= 1)")
    ymax = 1.0
    for lay, (n_p, n_d) in SPLITS.items():
        pts = sorted((t for t in table if t["layout"] == lay and t["goodput_rps"] and t["isl"] in coloc),
                     key=lambda t: t[xkey])
        c = COLORS[lay]
        x = [t[xkey] for t in pts]
        y = [t["goodput_rps"] / coloc[t["isl"]] for t in pts]
        ymax = max(ymax, *y)
        ax.plot(x, y, "-", color=c, lw=1.6, label=LABELS[lay])
        for t, xi, yi in zip(pts, x, y):
            bound = t["goodput_kind"] != "~" or coloc_kind.get(t["isl"]) != "~"
            ax.plot(xi, yi, "o", ms=6, color=c, mfc="white" if bound else c, mew=1.5)
            if (lay, t["isl"]) in ranges:
                # seed range of the split's eta, rescaled to this axis (colocated has one seed)
                lo, hi = ranges[(lay, t["isl"])]
                scale = yi / t[ekey]
                ax.errorbar(xi, yi, yerr=[[yi - lo * scale], [hi * scale - yi]], color=c, capsize=3, lw=1)
        # Model counterpart: split capacity / fungible bound (= colocated prediction) is the tent.
        ax.plot(grid, tent(grid, n_p, n_d), "-", color=c, lw=0.8, alpha=0.45)
        ax.axvline(n_p / n_d, color=c, ls="--", lw=1, alpha=0.8)
    ax.plot([], [], "-", color="0.5", lw=0.8, alpha=0.6, label="tent model")
    if any(t["goodput_kind"] != "~" for t in table):
        ax.plot([], [], "o", color="0.3", mfc="white", label="split or colocated value is a bound")
    ax.set_xscale("log")
    ax.set_xlabel("phase demand ratio ρ = T_p / T_d" + (" (calibration model)" if xkey == "rho" else " (refit to core sweep)"))
    ax.set_ylabel("goodput / colocated goodput at the same workload")
    ax.set_ylim(0, max(1.1, ymax * 1.08))
    ax.grid(alpha=0.15)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower center")
    ax.set_title("Split goodput relative to 4 colocated GPUs (S = ISL + OSL = 2048)")
    save(fig, name)


CAUSE_MARKER = {"TTFT": "o", "TPOT": "^"}


def goodput_abs_causes(table, layouts, name="goodput_abs_causes"):
    """goodput_abs without model lines; marker shape = what fails at the cell's first failing rate."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    for lay in layouts:
        pts = sorted((t for t in table if t["layout"] == lay and t["goodput_rps"] is not None),
                     key=lambda t: t["isl"])
        c = COLORS[lay]
        ax.plot([t["isl"] for t in pts], [t["goodput_rps"] for t in pts], "-", color=c, lw=1.6,
                label=LABELS[lay])
        for t in pts:
            ax.plot(t["isl"], t["goodput_rps"], CAUSE_MARKER.get(t["fail_cause"], "s"), ms=7, color=c,
                    mfc="white" if t["goodput_kind"] != "~" else c, mec="white" if t["goodput_kind"] == "~" else c,
                    mew=1.2, zorder=3)
    for cause, mk in CAUSE_MARKER.items():
        ax.plot([], [], mk, color="0.35", ms=7, ls="none", label=f"fails {cause} first")
    if any(t["goodput_kind"] != "~" for t in table):
        ax.plot([], [], "o", color="0.35", mfc="white", ls="none", label="bound (≥ / <)")
    ax.set_xlabel("ISL (tokens)")
    ax.set_ylabel("goodput (rps at 90% joint attainment)")
    ax.grid(alpha=0.15)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    isls = sorted({t["isl"] for t in table})
    top = ax.secondary_xaxis("top")
    top.set_xticks(isls, [str(S - i) for i in isls], fontsize=6, rotation=90)
    top.set_xlabel("OSL (tokens)")
    right = ax.secondary_yaxis("right", functions=(lambda r: r * S / 1e3, lambda k: k * 1e3 / S))
    right.set_ylabel("goodput × 2048 (k tokens/s)")
    save(fig, name)


def make_all(rows, table, workloads, xkey="rho"):
    layouts = [lay for lay in ["1p3d", "2p2d", "3p1d", "coloc"] if any(t["layout"] == lay for t in table)]
    goodput_isl_osl(table, layouts)
    goodput_abs_causes(table, layouts)
    if xkey == "rho_refit":
        phase_balance_vs_coloc(rows, table, "rho_refit", "eta_refit", "fungible_refit_rps")
        phase_balance(rows, table, layouts, "rho_refit", "eta_refit", "fungible_refit_rps", "phase_balance")
        phase_balance(rows, table, layouts, "rho", "eta", "fungible_rps", "phase_balance_calibration")
    else:
        phase_balance(rows, table, layouts, "rho", "eta", "fungible_rps", "phase_balance")

    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    for lay in layouts:
        pts = sorted((t for t in table if t["layout"] == lay and t["goodput_rps"] is not None),
                     key=lambda t: t["isl"])
        c = COLORS[lay]
        ax.plot([t["isl"] for t in pts], [t["goodput_rps"] for t in pts], "-", color=c, lw=1.6,
                label=LABELS[lay])
        for t in pts:
            ax.plot(t["isl"], t["goodput_rps"], "o", ms=6, color=c,
                    mfc="white" if t["goodput_kind"] != "~" else c, mew=1.5)
        ax.plot([t["isl"] for t in pts], [t["predicted_rps"] for t in pts], ":", color=c, lw=1)
    ax.plot([], [], ":", color="0.4", label="predicted")
    ax.set_xlabel("ISL (tokens)")
    ax.set_ylabel("goodput (rps at 90% joint attainment)")
    ax.grid(alpha=0.15)
    ax.legend(frameon=False, fontsize=8)
    isls = sorted({t["isl"] for t in table})
    top = ax.secondary_xaxis("top")
    top.set_xticks(isls, [str(S - i) for i in isls], fontsize=6, rotation=90)
    top.set_xlabel("OSL (tokens)")
    right = ax.secondary_yaxis("right", functions=(lambda r: r * S / 1e3, lambda k: k * 1e3 / S))
    right.set_ylabel("goodput × 2048 (k tokens/s)")
    save(fig, "goodput_abs")

    panels = [lay for lay in layouts]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.5), layout="constrained",
                             sharey=True, sharex=True, squeeze=False)
    for ax, lay in zip(axes[0], panels):
        pts = sorted((t for t in table if t["layout"] == lay and t["top_pass_prefill_busy"] is not None),
                     key=lambda t: t[xkey])
        x = [t[xkey] for t in pts]
        ax.plot(x, [t["top_pass_prefill_busy"] for t in pts], "o-", color="#3d5a80",
                label="prefill busy fraction")
        ax.plot(x, [t["top_pass_decode_batch"] / 64 for t in pts], "s-", color="#c75c48",
                label="decode mean batch / 64")
        if lay in SPLITS:
            ax.axvline(SPLITS[lay][0] / SPLITS[lay][1], color=COLORS[lay], ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.05)
        ax.set_title(LABELS[lay] + " at highest passing rate", fontsize=9)
        ax.set_xlabel("ρ")
        ax.grid(alpha=0.15)
    axes[0][0].legend(frameon=False, fontsize=8)
    save(fig, "utilization")

    fig, ax = plt.subplots(figsize=(5, 4.6), layout="constrained")
    hi = 0
    for lay in layouts:
        pts = [t for t in table if t["layout"] == lay and t["goodput_rps"] is not None]
        for t in pts:
            ax.plot(t["predicted_rps"], t["goodput_rps"], "o", color=COLORS[lay], ms=6,
                    mfc="white" if t["goodput_kind"] != "~" else COLORS[lay], mew=1.5)
            hi = max(hi, t["predicted_rps"], t["goodput_rps"])
            if t.get("predicted_refit_rps") is not None:
                ax.plot(t["predicted_refit_rps"], t["goodput_rps"], "x", color=COLORS[lay], ms=5, alpha=0.6)
        ax.plot([], [], "o", color=COLORS[lay], label=LABELS[lay])
    if any(t.get("predicted_refit_rps") is not None for t in table):
        ax.plot([], [], "x", color="0.4", label="refit prediction")
    ax.plot([0, hi * 1.1], [0, hi * 1.1], "-", color="0.5", lw=0.8, label="y = x")
    ax.set_xlabel("predicted capacity (rps)")
    ax.set_ylabel("measured goodput (rps)")
    ax.grid(alpha=0.15)
    ax.legend(frameon=False, fontsize=8)
    save(fig, "model_check")
