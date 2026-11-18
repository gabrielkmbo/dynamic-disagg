"""Figures for experiment 2 (styled like scripts/plot.py)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import COLORS, LABELS, SPLITS, S, cells, crossing, fail_cause, write_csv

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


def goodput_abs_causes_logosl(table, layouts, name="goodput_abs_causes_logosl", roofline=False,
                              norm=False, roof_frac=1.0):
    """As goodput_abs_causes, but x = OSL on a log axis (reversed: decode-heavy on the left), ISL on top.

    roofline=True adds each layout's single-GPU roofline ceiling (roofline.py) as a light line.
    norm=True divides everything by the colocated roofline ceiling 4/(T_p+T_d) at that workload.
    roof_frac scales the drawn roofline lines only (e.g. 0.5 = ceilings at 50% of hardware peak).
    """
    from matplotlib.ticker import FixedLocator, NullFormatter
    import roofline as rl
    scale = (lambda isl: rl.capacity(isl, S - isl, "coloc")) if norm else (lambda isl: 1.0)
    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    if roofline or norm:
        osl_grid = np.geomspace(min(S - t["isl"] for t in table), max(S - t["isl"] for t in table), 200)
        for lay in layouts:
            ax.plot(osl_grid, [roof_frac * rl.capacity(S - o, o, lay) / scale(S - o) for o in osl_grid], "-",
                    color=COLORS[lay], lw=0.9, alpha=0.45, zorder=1)
        ax.plot([], [], "-", color="0.5", lw=0.9, alpha=0.6,
                label="roofline ceiling" + ("" if roof_frac == 1 else f" × {roof_frac:g}"))
    for lay in layouts:
        pts = sorted((t for t in table if t["layout"] == lay and t["goodput_rps"] is not None),
                     key=lambda t: t["isl"])
        c = COLORS[lay]
        ax.plot([S - t["isl"] for t in pts], [t["goodput_rps"] / scale(t["isl"]) for t in pts], "-", color=c,
                lw=1.6, label=LABELS[lay])
        for t in pts:
            ax.plot(S - t["isl"], t["goodput_rps"] / scale(t["isl"]), CAUSE_MARKER.get(t["fail_cause"], "s"),
                    ms=7, color=c,
                    mfc="white" if t["goodput_kind"] != "~" else c, mec="white" if t["goodput_kind"] == "~" else c,
                    mew=1.2, zorder=3)
    for cause, mk in CAUSE_MARKER.items():
        ax.plot([], [], mk, color="0.35", ms=7, ls="none", label=f"fails {cause} first")
    if any(t["goodput_kind"] != "~" for t in table):
        ax.plot([], [], "o", color="0.35", mfc="white", ls="none", label="bound (≥ / <)")
    ax.set_xscale("log")
    osls = sorted({S - t["isl"] for t in table})
    ax.set_xlim(max(osls) * 1.25, min(osls) / 1.25)  # reversed
    ax.xaxis.set_major_locator(FixedLocator([32, 64, 128, 256, 512, 1024, 2048]))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("OSL (tokens), log scale")
    if norm:
        ax.set_ylabel("goodput / colocated roofline 4/(T_p+T_d)")
        top_y = max(max(np.asarray(l.get_ydata(), float), default=0) for l in ax.get_lines())
        ax.set_ylim(0, top_y * 1.06)
    else:
        ax.set_ylabel("goodput (rps at 90% joint attainment)")
    ax.grid(alpha=0.15)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left" if norm else "best")
    top = ax.secondary_xaxis("top")
    top.set_xticks(osls, [str(S - o) for o in osls], fontsize=6, rotation=90)
    top.xaxis.set_minor_locator(FixedLocator([]))
    top.set_xlabel("ISL (tokens)")
    if not norm:
        right = ax.secondary_yaxis("right", functions=(lambda r: r * S / 1e3, lambda k: k * 1e3 / S))
        right.set_ylabel("goodput × 2048 (k tokens/s)")
    save(fig, name)


def goodput_abs_causes(table, layouts, name="goodput_abs_causes", logx=False):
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
    ax.set_xlabel("ISL (tokens)" + (", log scale" if logx else ""))
    ax.set_ylabel("goodput (rps at 90% joint attainment)")
    ax.grid(alpha=0.15)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    isls = sorted({t["isl"] for t in table})
    if logx:
        from matplotlib.ticker import FixedLocator, NullFormatter
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([300, 500, 750, 1000, 1500, 2000]))
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
        ax.xaxis.set_minor_formatter(NullFormatter())
    top = ax.secondary_xaxis("top")
    if logx:  # keep OSL labels at least ~2.8% apart in log ISL so they don't overlap
        kept = []
        for i in reversed(isls):
            if not kept or np.log10(kept[-1] / i) >= 0.012:
                kept.append(i)
        top.set_xticks(isls, [str(S - i) if i in kept else "" for i in isls], fontsize=6, rotation=90)
        top.xaxis.set_minor_locator(FixedLocator([]))
    else:
        top.set_xticks(isls, [str(S - i) for i in isls], fontsize=6, rotation=90)
    top.set_xlabel("OSL (tokens)")
    right = ax.secondary_yaxis("right", functions=(lambda r: r * S / 1e3, lambda k: k * 1e3 / S))
    right.set_ylabel("goodput × 2048 (k tokens/s)")
    save(fig, name)


CONFIG_MARKER = {"coloc": "o", "1p3d": "s", "2p2d": "^", "3p1d": "D"}


def _interp_at(runs, rate, key):
    """Linear interpolation of a per-run metric at `rate`; (value, clamped) where clamped means the
    rate lies below the lowest tested rate and the lowest run's value is used (an upper bound)."""
    xs = [r["rate"] for r in runs]
    ys = [r[key] for r in runs]
    if rate <= xs[0]:
        return ys[0], rate < xs[0] * 0.999
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if x0 <= rate <= x1:
            return y0 + (y1 - y0) * (rate - x0) / (x1 - x0), False
    return ys[-1], rate > xs[-1] * 1.001  # above the highest tested rate: a lower bound


def _common_rate(good, isl, lays, pick):
    """pick = min / max over the configs' goodputs, or a layout name to use that config's goodput."""
    return good[(pick, isl)] if isinstance(pick, str) else pick(good[(lay, isl)] for lay in lays)


def _pick_label(pick):
    return ("lowest goodput of its 4 configs" if pick is min else
            "highest goodput of its 4 configs" if pick is max else f"goodput of {LABELS[pick]}")


def latency_pareto(rows, table, name="latency_pareto", pick=min):
    """p90 TPOT (x) vs p90 TTFT (y) per workload (color) and config (marker), all at a common rate:
    the lowest (pick=min) or highest (pick=max) goodput of the 4 configs at that workload.
    Each workload's Pareto front is drawn. Hollow = the common rate is outside the config's tested
    rates, so its nearest run is used: an upper bound below the range, a lower bound above it."""
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    grouped = cells(rows)
    good = {(t["layout"], t["isl"]): t["goodput_rps"] for t in table}
    isls = sorted({t["isl"] for t in table})
    rho = {t["isl"]: t.get("rho_refit", t["rho"]) for t in table}
    norm = LogNorm(min(rho.values()), max(rho.values()))
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(8.6, 6.4), layout="constrained")
    any_clamped = any_fail = False
    for isl in isls:
        lays = [lay for lay in CONFIG_MARKER if (lay, isl) in good and (lay, isl) in grouped]
        if len(lays) < 2:
            continue
        rate = _common_rate(good, isl, lays, pick)
        c = cmap(norm(rho[isl]))
        pts = []
        for lay in lays:
            runs = grouped[(lay, isl)]
            tpot, c1 = _interp_at(runs, rate, "tpot_p90_ms")
            ttft, c2 = _interp_at(runs, rate, "ttft_p90_ms")
            pts.append((tpot, ttft, lay, c1 or c2))
        # Only configs that serve this load within the SLO (goodput >= rate) and are measured
        # (not a bound) can be on the front; the rest are drawn as excluded.
        ok = [p for p in pts if good[(p[2], isl)] >= rate * 0.999 and not p[3]]
        front = sorted((p for p in ok if not any(q[0] <= p[0] and q[1] <= p[1] and q[:2] != p[:2] for q in ok)),
                       key=lambda p: p[0])
        ax.plot([p[0] for p in front], [p[1] for p in front], "-", color=c, lw=1.4, alpha=0.85, zorder=2)
        for tpot, ttft, lay, clamped in pts:
            any_clamped |= clamped
            fails = good[(lay, isl)] < rate * 0.999
            any_fail |= fails and not clamped
            on_front = any(f[2] == lay for f in front)
            if fails or clamped:  # cannot serve this load within the SLO: excluded from the front
                ax.plot(tpot, ttft, CONFIG_MARKER[lay], ms=6, color=c, mfc="white", mec=c, mew=1.0,
                        alpha=0.45 if clamped else 0.7, ls="none", zorder=2)
                continue
            ax.plot(tpot, ttft, CONFIG_MARKER[lay], ms=7 if on_front else 6, color=c, mfc=c,
                    mec="0.15" if on_front else "white", mew=1.0, alpha=1 if on_front else 0.55, zorder=3)
    from matplotlib.ticker import FixedLocator, NullFormatter
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator([10, 15, 20, 25, 30, 40, 50, 60, 80]))
    ax.yaxis.set_major_locator(FixedLocator([30, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000]))
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(lambda v, _: f"{v:g}")
        a.set_minor_formatter(NullFormatter())
    ax.set_xlabel("p90 TPOT (ms)")
    ax.set_ylabel("p90 TTFT (ms)")
    ax.grid(alpha=0.15, which="major")
    handles = [Line2D([], [], marker=m, ls="none", color="0.35", ms=7, label=LABELS[lay])
               for lay, m in CONFIG_MARKER.items()]
    handles.append(Line2D([], [], color="0.35", lw=1.4, label="Pareto front (per workload)"))
    handles.append(Line2D([], [], marker="o", ls="none", color="0.35", mfc="0.35", mec="0.15", ms=7,
                          label="on the front (dark edge; others faded)"))
    if any_clamped or any_fail:
        handles.append(Line2D([], [], marker="o", ls="none", color="0.35", mfc="white", ms=7,
                              label="fails SLO at this load (excluded)"))
    fig.legend(handles=handles, frameon=False, fontsize=8, loc="outside lower center", ncol=4)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
    cb.set_label("workload: ρ (refit); ISL / OSL on ticks")
    cb.set_ticks([rho[i] for i in isls])
    cb.set_ticklabels([f"{i}/{S - i}" for i in isls], fontsize=6)
    cb.ax.minorticks_off()
    cb.outline.set_visible(False)
    ax.set_title(f"Latency at equal load: each workload at the {_pick_label(pick)}", fontsize=10)
    save(fig, name)


def latency_pareto_rates(table, name="latency_pareto_rates", pick=min):
    """Companion to latency_pareto: the common rate used per workload (lowest or highest goodput of
    the 4 configs), colored like latency_pareto; marker = config that sets it. Faint: every config's goodput."""
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    good = {(t["layout"], t["isl"]): t["goodput_rps"] for t in table}
    isls = sorted({t["isl"] for t in table})
    rho = {t["isl"]: t.get("rho_refit", t["rho"]) for t in table}
    norm = LogNorm(min(rho.values()), max(rho.values()))
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(8.6, 4.8), layout="constrained")
    xs, ys = [], []
    for x, isl in enumerate(isls):
        lays = [lay for lay in CONFIG_MARKER if (lay, isl) in good]
        for lay in lays:
            ax.plot(x, good[(lay, isl)], CONFIG_MARKER[lay], ms=5, color="0.6", alpha=0.6, zorder=1)
        lim = pick if isinstance(pick, str) else pick(lays, key=lambda lay: good[(lay, isl)])
        xs.append(x)
        ys.append(good[(lim, isl)])
        ax.plot(x, ys[-1], CONFIG_MARKER[lim], ms=9, color=cmap(norm(rho[isl])), mec="0.15", mew=1.0, zorder=3)
        ax.annotate(f"{ys[-1]:.2f}", (x, ys[-1]), xytext=(0, -13 if pick is min else 9), textcoords="offset points", ha="center",
                    fontsize=7, color="0.25")
    ax.plot(xs, ys, "-", color="0.55", lw=1, zorder=2)
    ax.set_xticks(range(len(isls)), [f"{i}/{S - i}" for i in isls], rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("workload ISL / OSL (decode-heavy → prefill-heavy)")
    ax.set_ylabel("rate (rps)")
    ax.set_ylim(0, None)
    ax.grid(alpha=0.15, axis="y")
    handles = [Line2D([], [], marker=m, ls="none", color="0.35", mec="0.15", ms=8,
                      label=f"common rate, set by {LABELS[lay]}") for lay, m in CONFIG_MARKER.items()]
    handles.append(Line2D([], [], marker="o", ls="none", color="0.6", alpha=0.6, ms=5,
                          label="each config's own goodput (shape = config)"))
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left")
    ax.set_title(f"Rate used in {name.replace('_rates', '')}: {_pick_label(pick)}, per workload", fontsize=10)
    save(fig, name)


def _pass_completed(r, slo):
    """% of *completed* requests meeting `slo` ("ttft" / "tpot"). {slo}_pass_pct is over planned
    requests, so in an early-stopped run the never-dispatched requests would count as failing both
    SLOs; this attributes the failure only to the SLO the completed requests actually miss."""
    return r[f"{slo}_pass_pct"] * r["n"] / r["completed"] if r["completed"] else 0.0


def _latency_at_fail(rows, layouts, fail, val, name, yticks):
    """p90 `val` latency at the rate where `fail` attainment crosses 90%, per (workload, config).

    fail, val in {"ttft", "tpot"}. The crossing is interpolated the same way `crossing` interpolates
    goodput, applied to the {fail} pass rate among completed requests (_pass_completed); p90 {val} is then linearly interpolated at that rate.
    The bar spans p90 {val} of the last {fail}-passing run and the first {fail}-failing run. Hollow =
    {fail} never failed in the tested range, so the point is the highest tested rate (a lower bound
    on the failure rate). Marker shape = what fails first at the cell's first jointly failing rate
    (as in goodput_abs_causes)."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullFormatter
    F, V = fail.upper(), val.upper()
    grouped = cells(rows)
    isls = sorted({isl for (_, isl) in grouped})
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(10, 7.4), sharex=True, layout="constrained",
                                  gridspec_kw={"height_ratios": [2.2, 1]})
    slo = {}
    out = []
    for lay in layouts:
        c = COLORS[lay]
        xs, ys, rs = [], [], []
        for x, isl in enumerate(isls):
            runs = grouped.get((lay, isl))
            if not runs:
                continue
            slo[isl] = runs[0][f"{val}_slo_ms"]
            rate, kind = crossing([(r["rate"], _pass_completed(r, fail)) for r in runs])
            if kind == "missing":
                continue
            y, _ = _interp_at(runs, rate, f"{val}_p90_ms")
            first = next((r for r in runs if _pass_completed(r, fail) < 90), None)
            ok = [r for r in runs if _pass_completed(r, fail) >= 90 and (first is None or r["rate"] < first["rate"])]
            lo = ok[-1][f"{val}_p90_ms"] if ok else None
            hi = first[f"{val}_p90_ms"] if first else None
            measured = kind == "~"
            cause = fail_cause(next((r for r in runs if r["attainment_pct"] < 90), None))["fail_cause"]
            mk = CAUSE_MARKER.get(cause, "s")
            style = dict(color=c, mfc=c if measured else "white", mec="white" if measured else c, mew=1.2, zorder=3)
            if lo is not None and hi is not None:
                ax.vlines(x, min(lo, hi), max(lo, hi), color=c, lw=1.2, alpha=0.45, zorder=1)
                for v in (lo, hi):
                    ax.plot(x, v, "_", color=c, ms=5, mew=1.2, alpha=0.6, zorder=1)
            ax.plot(x, y, mk, ms=7, **style)
            axr.plot(x, rate, mk, ms=6, **style)
            xs.append(x)
            ys.append(y)
            rs.append(rate)
            out.append({"layout": lay, "isl": isl, "osl": S - isl, f"{fail}_fail_rate": rate, "kind": kind,
                        f"{val}_p90_ms": y, f"{val}_p90_last_{fail}_pass_ms": lo,
                        f"{val}_p90_first_{fail}_fail_ms": hi, f"{val}_slo_ms": slo[isl], "fail_cause": cause})
        ax.plot(xs, ys, "-", color=c, lw=0.8, alpha=0.35, zorder=2)
        axr.plot(xs, rs, "-", color=c, lw=0.8, alpha=0.35, zorder=2)
    for x, isl in enumerate(isls):
        ax.hlines(slo[isl], x - 0.45, x + 0.45, color="0.25", ls="--", lw=1, zorder=2)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(f"p90 {V} (ms)")
    ax.grid(alpha=0.15, axis="y", which="major")
    ax.set_title(f"p90 {V} at the rate where {F} attainment (of completed requests) drops below 90%", fontsize=10)
    axr.set_ylabel(f"{F}-failure rate (rps)")
    axr.set_ylim(0, None)
    axr.grid(alpha=0.15, axis="y")
    axr.set_xticks(range(len(isls)), [f"{i}/{S - i}" for i in isls], rotation=45, ha="right", fontsize=8)
    axr.set_xlabel("workload ISL / OSL (decode-heavy → prefill-heavy)")
    handles = [Line2D([], [], marker="s", ls="none", color=COLORS[lay], ms=7, label=LABELS[lay])
               for lay in layouts]
    handles += [Line2D([], [], marker=mk, ls="none", color="0.35", mec="white", ms=7, label=f"fails {cause} first")
                for cause, mk in CAUSE_MARKER.items()]
    handles += [Line2D([], [], color="0.25", ls="--", lw=1, label=f"{V} SLO"),
                Line2D([], [], color="0.5", lw=1.2, alpha=0.6,
                       label=f"p90 {V}: last {F}-pass run → first {F}-fail run"),
                Line2D([], [], marker="o", ls="none", color="0.35", mfc="white", ms=7,
                       label=f"{F} never failed: highest tested rate (lower bound)")]
    fig.legend(handles=handles, frameon=False, fontsize=8, loc="outside lower center", ncol=4)
    save(fig, name)
    write_csv(OUT / f"{name}.csv", out)
    return out


def ttft_at_tpot_fail(rows, layouts, name="ttft_at_tpot_fail"):
    return _latency_at_fail(rows, layouts, "tpot", "ttft", name,
                            [30, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000])


def tpot_at_ttft_fail(rows, layouts, name="tpot_at_ttft_fail"):
    return _latency_at_fail(rows, layouts, "ttft", "tpot", name,
                            [10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200])


def mfu_mbu_fig(cells, layouts, name="mfu_mbu", busy=False):
    """Analytic MFU / MBU per pool at each cell's highest passing rate (mfu_mbu.py).
    busy=True plots the in-call versions (work / busy time) instead of time-averaged ones."""
    sfx = "_busy" if busy else ""
    series = [("prefill", "#3d5a80", "o", "prefill GPUs"), ("decode", "#c75c48", "s", "decode GPUs"),
              ("all", "0.25", "^", "all 4 GPUs")]
    fig, axes = plt.subplots(2, len(layouts), figsize=(3.4 * len(layouts), 5.8), layout="constrained",
                             sharex=True, sharey="row", squeeze=False)
    for j, lay in enumerate(layouts):
        for i, metric in enumerate(["mfu", "mbu"]):
            ax = axes[i][j]
            for pool, col, mk, lab in series:
                pts = sorted((r for r in cells if r["layout"] == lay and r["pool"] == pool),
                             key=lambda r: r["isl"])
                share = lay == "coloc" and pool != "all"
                ax.plot([r["isl"] for r in pts], [100 * r[metric + sfx] for r in pts], marker=mk, ms=4, lw=1.3,
                        color=col, ls="--" if share else "-",
                        label=f"{pool} share of 4 GPUs" if share else lab)
            ax.set_ylim(0, 100)
            ax.grid(alpha=0.15)
            if i == 0:
                ax.set_title(LABELS[lay] + " at highest passing rate", fontsize=9)
            else:
                ax.set_xlabel("ISL (tokens)  [OSL = 2048 − ISL]")
            if j == 0:
                ax.set_ylabel(("MFU" if metric == "mfu" else "MBU")
                              + (" (% of peak, while busy)" if busy else " (% of peak, time-avg)"))
        axes[0][j].legend(frameon=False, fontsize=7)
    fig.suptitle("Model FLOPs / bandwidth utilization (analytic, "
                 + ("in-call: work / busy time" if busy else "time-averaged over the window") + ")", fontsize=10)
    save(fig, name)


def busy_fig(cells, layouts, name="busy"):
    """Busy fraction per pool at each cell's highest passing rate (same cells as mfu_mbu_fig)."""
    series = [("prefill", "#3d5a80", "o", "prefill GPUs"), ("decode", "#c75c48", "s", "decode GPUs"),
              ("all", "0.25", "^", "all 4 GPUs")]
    fig, axes = plt.subplots(1, len(layouts), figsize=(3.4 * len(layouts), 3.3), layout="constrained",
                             sharex=True, sharey=True, squeeze=False)
    for ax, lay in zip(axes[0], layouts):
        for pool, col, mk, lab in series:
            pts = sorted((r for r in cells if r["layout"] == lay and r["pool"] == pool), key=lambda r: r["isl"])
            share = lay == "coloc" and pool != "all"
            ax.plot([r["isl"] for r in pts], [100 * r["busy"] for r in pts], marker=mk, ms=4, lw=1.3,
                    color=col, ls="--" if share else "-", label=f"{pool} share of 4 GPUs" if share else lab)
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.15)
        ax.set_title(LABELS[lay] + " at highest passing rate", fontsize=9)
        ax.set_xlabel("ISL (tokens)  [OSL = 2048 − ISL]")
        ax.legend(frameon=False, fontsize=7)
    axes[0][0].set_ylabel("busy fraction (% of wall time)")
    fig.suptitle("Time inside prefill / decode calls (busy-time meters, same window as mfu_mbu)", fontsize=10)
    save(fig, name)


def utilization_fig(table, layouts, xkey, name="utilization", isl_axis=False):
    """Prefill busy fraction and decode mean batch / 64 at each cell's highest passing rate.
    isl_axis=True puts ISL on a linear x axis (as in mfu_mbu.png); the dashed line is then the ISL
    where the split's ρ (xkey) crosses ρ* = nP/nD, interpolated in log ρ."""
    fig, axes = plt.subplots(1, len(layouts), figsize=((3.4 if isl_axis else 3.6) * len(layouts), 3.5),
                             layout="constrained", sharey=True, sharex=True, squeeze=False)
    for ax, lay in zip(axes[0], layouts):
        pts = sorted((t for t in table if t["layout"] == lay and t["top_pass_prefill_busy"] is not None),
                     key=lambda t: t["isl"] if isl_axis else t[xkey])
        x = [t["isl"] if isl_axis else t[xkey] for t in pts]
        ax.plot(x, [t["top_pass_prefill_busy"] for t in pts], "o-", color="#3d5a80",
                label="prefill busy fraction")
        ax.plot(x, [t["top_pass_decode_batch"] / 64 for t in pts], "s-", color="#c75c48",
                label="decode mean batch / 64")
        if lay in SPLITS:
            star = SPLITS[lay][0] / SPLITS[lay][1]
            if not isl_axis:
                ax.axvline(star, color=COLORS[lay], ls="--", lw=1)
            else:
                for a, b in zip(pts, pts[1:]):
                    if (a[xkey] - star) * (b[xkey] - star) <= 0 and a[xkey] != b[xkey]:
                        f = (np.log(star) - np.log(a[xkey])) / (np.log(b[xkey]) - np.log(a[xkey]))
                        ax.axvline(a["isl"] + f * (b["isl"] - a["isl"]), color=COLORS[lay], ls="--", lw=1,
                                   label="ISL where ρ = ρ*")
                        break
        if isl_axis:
            ax.set_xlabel("ISL (tokens)  [OSL = 2048 − ISL]")
        else:
            ax.set_xscale("log")
            ax.set_xlabel("ρ")
        ax.set_ylim(0, 1.05)
        ax.set_title(LABELS[lay] + " at highest passing rate", fontsize=9)
        ax.grid(alpha=0.15)
    axes[0][0].legend(frameon=False, fontsize=8)
    save(fig, name)


def make_all(rows, table, workloads, xkey="rho"):
    layouts = [lay for lay in ["1p3d", "2p2d", "3p1d", "coloc"] if any(t["layout"] == lay for t in table)]
    goodput_isl_osl(table, layouts)
    latency_pareto(rows, table)
    latency_pareto_rates(table)
    latency_pareto(rows, table, "latency_pareto_coloc", pick="coloc")
    latency_pareto_rates(table, "latency_pareto_coloc_rates", pick="coloc")
    ttft_at_tpot_fail(rows, layouts)
    tpot_at_ttft_fail(rows, layouts)
    goodput_abs_causes(table, layouts)
    goodput_abs_causes(table, layouts, "goodput_abs_causes_logx", logx=True)
    goodput_abs_causes_logosl(table, layouts)
    goodput_abs_causes_logosl(table, layouts, "goodput_abs_causes_logosl_roofline", roofline=True)
    goodput_abs_causes_logosl(table, layouts, "goodput_abs_causes_logosl_roofline_norm", norm=True)
    goodput_abs_causes_logosl(table, layouts, "goodput_abs_causes_logosl_roofline_norm_half", norm=True,
                              roof_frac=0.5)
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

    utilization_fig(table, layouts, xkey)
    utilization_fig(table, layouts, xkey, "utilization_isl", isl_axis=True)
    import mfu_mbu
    mfu_cells = mfu_mbu.cell_rows(table, rows)
    mfu_mbu_fig(mfu_cells, layouts)
    mfu_mbu_fig(mfu_cells, layouts, "mfu_mbu_busy", busy=True)
    busy_fig(mfu_cells, layouts)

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
