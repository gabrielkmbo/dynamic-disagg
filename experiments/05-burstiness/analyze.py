"""Experiment 5 tables and figures from raw/cv/*.jsonl.

    PYTHONPATH=<repo>:<plot overlay> python experiments/05-burstiness/analyze.py

Writes cv.csv (one row per run), p90_{A,B,C}.{png,pdf}, p90_all.{png,pdf} and attainment_cv.{png,pdf}.
"""

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKLOADS = {"A": (576, 1472), "B": (1728, 320), "C": (1984, 64)}
LAYOUTS = ["coloc", "1p3d", "2p2d", "3p1d"]
COLORS = {"coloc": "#264653", "1p3d": "#2a9d8f", "2p2d": "#e9a33b", "3p1d": "#c75c48"}
MARKERS = {"coloc": "o", "1p3d": "s", "2p2d": "^", "3p1d": "D"}
LABELS = {"coloc": "4 colocated", "1p3d": "1P / 3D", "2p2d": "2P / 2D", "3p1d": "3P / 1D"}
CVS = [0.5, 1, 2, 4, 8]
TPOT_SLO_MS = 26.0


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def busy(util, t0, t1):
    """Mean busy fraction of prefill and decode pools over [t0, t1) from the per-second bins."""
    span, pre, dec = t1 - t0, [], []
    for u in util:
        bp = sum(v[0] for k, v in u["bins"].items() if t0 <= int(k) < t1)
        bd = sum(v[1] for k, v in u["bins"].items() if t0 <= int(k) < t1)
        if u["role"] in ("prefill", "mixed"):
            pre.append(bp / span)
        if u["role"] in ("decode", "mixed"):
            dec.append(bd / span)
    mean = lambda v: sum(v) / len(v) if v else float("nan")  # noqa: E731
    return mean(pre), mean(dec)


def load(stage="cv"):
    rows = []
    for path in sorted((HERE / "raw" / stage).glob("*.jsonl")):
        with path.open() as f:
            h = json.loads(next(f))
            recs = [json.loads(line) for line in f]
        c, s = h["config"], h["summary"]
        done = [r for r in recs if r["done_t"] > 0 and len(r["tokens"]) == r["output_len"]]
        ttft, tpot = [r["ttft"] for r in done], [r["tpot"] for r in done]
        t0, last = c["t0"], max(r["arrival_t"] for r in recs)
        pb, db = busy(c["utilization"], t0, last)
        st = s.get("stability", {})
        rows.append(dict(
            tag=c["tag"], layout=c["layout"], workload=c["workload"], cv=c["cv"], isl=c["isl"], osl=c["osl"],
            rate=c["rate"], realized_rate=c["realized_rate"], realized_gap_cv=c["realized_gap_cv"],
            n=c["n_planned"], completed=len(done), drain_timed_out=c["drain_timed_out"],
            # scored at TPOT 26 ms; the recorded tpot_slo_s is slo.py's 97.2 ms (copied unchanged from exp. 4)
            attainment_pct=100 * sum(a <= c["ttft_slo_s"] and b <= TPOT_SLO_MS / 1e3
                                     for a, b in zip(ttft, tpot)) / c["n_planned"],
            ttft_pass_pct=100 * sum(x <= c["ttft_slo_s"] for x in ttft) / c["n_planned"],
            tpot_pass_pct=100 * sum(x <= TPOT_SLO_MS / 1e3 for x in tpot) / c["n_planned"],
            ttft_slo_ms=c["ttft_slo_s"] * 1e3, tpot_slo_ms=TPOT_SLO_MS,
            **{f"ttft_p{q}_ms": pct(ttft, q / 100) * 1e3 for q in (50, 90, 99)},
            **{f"tpot_p{q}_ms": pct(tpot, q / 100) * 1e3 for q in (50, 90, 99)},
            drain_s=s["drain_s"], mean_decode_batch=s["mean_decode_batch"],
            prefill_busy_frac=pb, decode_busy_frac=db,
            dispatch_lag_p99_ms=s["dispatch_lag_p99"] * 1e3, dispatch_lag_max_ms=s["dispatch_lag_max"] * 1e3,
            # threshold 2 (deviation, user decision) re-applied to the stored numbers; the design doc's 3 for comparison
            unstable=(st["q4_q2_ttft_ratio"] > 2 and st["drain_frac"] > 0.25) if c["cv"] == 1 else "",
            unstable_rule3=(st["q4_q2_ttft_ratio"] > 3 and st["drain_frac"] > 0.25) if c["cv"] == 1 else "",
            drain_frac=st.get("drain_frac") if c["cv"] == 1 else "",
            q4_q2_ttft_ratio=st.get("q4_q2_ttft_ratio") if c["cv"] == 1 else "",
            arrival_sha256=c["arrival_sha256"], source_sha256=c["source_sha256"], engine=c["engine"],
            nccl_max_p2p_nchannels=c["nccl_max_p2p_nchannels"], model_revision=c["model_revision"]))
    return rows


def unstable_cells(rows):
    return {(r["workload"], r["layout"]) for r in rows if r["cv"] == 1 and r["unstable"]}


def panel(ax, rows, w, bad):
    ttft_slo = next((r["ttft_slo_ms"] for r in rows if r["workload"] == w), None)
    stable = [r for r in rows if r["workload"] == w and (w, r["layout"]) not in bad]
    xs = [r["tpot_p90_ms"] for r in stable] + [TPOT_SLO_MS]
    ys = [r["ttft_p90_ms"] for r in stable] + [ttft_slo or 100]
    xmax, ymax, ymin = max(xs) * 1.12, max(ys) * 2.0, min(ys) / 1.6
    k = 0
    for lay in LAYOUTS:
        if (w, lay) in bad:
            # hollow marker at the right edge, stacked from the top; identity via the legend entry
            k += 1
            ax.scatter([xmax], [ymax / 1.35 ** k], facecolors="none", edgecolors=COLORS[lay], marker=MARKERS[lay],
                       s=80, lw=2, zorder=4, clip_on=False, label=f"{LABELS[lay]}: unstable (CV 1 only)")
            continue
        pts = sorted((r for r in stable if r["layout"] == lay), key=lambda r: r["cv"])
        if not pts:
            continue
        ax.plot([r["tpot_p90_ms"] for r in pts], [r["ttft_p90_ms"] for r in pts], color=COLORS[lay], lw=2,
                marker=MARKERS[lay], ms=8, mec="white", mew=1.5, label=LABELS[lay], zorder=3)
        for r in pts:
            ax.annotate(f"{r['cv']:g}", (r["tpot_p90_ms"], r["ttft_p90_ms"]), fontsize=7, color="#333",
                        xytext=(5, 4), textcoords="offset points")
    if ttft_slo:
        ax.axhline(ttft_slo, ls="--", color="#777", lw=1)
    ax.axvline(TPOT_SLO_MS, ls="--", color="#777", lw=1)
    ax.set_yscale("log")
    ax.set_xlim(min(xs) / 1.12, xmax)
    ax.set_ylim(ymin, ymax)
    isl, osl = WORKLOADS[w]
    ax.set_title(f"Workload {w} (ISL {isl}, OSL {osl})", fontsize=10)
    ax.set_xlabel("p90 TPOT (ms)")
    ax.set_ylabel("p90 TTFT (ms, log)")
    ax.grid(alpha=0.25, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7.5, loc="best", frameon=True, framealpha=0.9, edgecolor="none")


def figures(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bad = unstable_cells(rows)
    note = "points labelled with CV; dashed lines: TTFT SLO and TPOT SLO 26 ms"
    for w in WORKLOADS:
        fig, ax = plt.subplots(figsize=(5.6, 4.4))
        panel(ax, rows, w, bad)
        fig.text(0.01, 0.005, note, fontsize=7, color="#555")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(HERE / f"p90_{w}.{ext}", dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, w in zip(axes, WORKLOADS):
        panel(ax, rows, w, bad)
    fig.text(0.01, 0.005, note, fontsize=7, color="#555")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"p90_all.{ext}", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, w in zip(axes, WORKLOADS):
        for lay in LAYOUTS:
            pts = sorted((r for r in rows if r["workload"] == w and r["layout"] == lay), key=lambda r: r["cv"])
            if not pts:
                continue
            hollow = (w, lay) in bad
            ax.plot([r["cv"] for r in pts], [r["attainment_pct"] for r in pts], color=COLORS[lay], lw=2,
                    marker=MARKERS[lay], ms=8, mfc="none" if hollow else COLORS[lay], mec=COLORS[lay] if hollow
                    else "white", mew=1.5, label=LABELS[lay] + (" (unstable, CV 1 only)" if hollow else ""))
        ax.axhline(90, ls="--", color="#777", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(CVS, [f"{c:g}" for c in CVS])
        ax.set_ylim(0, 102)
        ax.set_xlabel("CV of inter-arrival gaps")
        ax.set_title(f"Workload {w}", fontsize=10)
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    axes[0].set_ylabel("joint attainment (%), TTFT SLO and TPOT 26 ms")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"attainment_cv.{ext}", dpi=150)
    plt.close(fig)


def main():
    rows = load()
    rows.sort(key=lambda r: ("ABC".index(r["workload"]), LAYOUTS.index(r["layout"]), r["cv"]))
    with (HERE / "cv.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.4g}" if isinstance(v, float) and math.isfinite(v) else v) for k, v in r.items()})
    figures(rows)
    print(f"{len(rows)} runs; source_sha256 {sorted({r['source_sha256'][:8] for r in rows})}; "
          f"unstable {sorted(unstable_cells(rows))}")


if __name__ == "__main__":
    main()
