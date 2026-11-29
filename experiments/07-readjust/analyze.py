"""Experiment 7 analysis: fixed layouts vs per-window upper bounds vs a lagged (Dynamo-like) controller.

    PYTHONPATH=<repo>:<plot overlay> python experiments/07-readjust/analyze.py

Per segment, from raw/seg{k}/{layout}_seg{k}.jsonl (every layout replays exactly the same requests, matched by rid):
- static(l) = scored requests passing on layout l / N;
- U(W) = sum over windows of max_l pass_w(l), / N (optimistic: best of 4 noisy estimates);
- U_half(W): per window, a random half A picks the layout scored on half B, and vice versa (seed 1234);
- L(T): each window uses the layout that did best in the previous window; the first uses the best fixed layout.
Writes readjust.csv, layouts.csv, readjust_vs_window_seg{k}.{png,pdf}, timeline_seg{k}.{png,pdf}.
"""

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAYOUTS = ["coloc", "1p3d", "2p2d", "3p1d"]
COLORS = {"coloc": "#264653", "1p3d": "#2a9d8f", "2p2d": "#e9a33b", "3p1d": "#c75c48"}
LABELS = {"coloc": "4 colocated", "1p3d": "1P / 3D", "2p2d": "2P / 2D", "3p1d": "3P / 1D"}
WINDOWS = [15, 30, 60, 120, 180, 300, 600, 1800]
SEED = 1234


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def load_segment(k, p):
    """{layout: (header, records)} for the runs of segment k at thinning p (latest matching version)."""
    out = {}
    for lay in LAYOUTS:
        for path in sorted((HERE / "raw" / f"seg{k}").glob(f"{lay}_seg{k}*.jsonl")):
            with path.open() as f:
                h = json.loads(next(f))
                if abs((h["config"].get("p") or 0) - p) > 1e-9 or h["config"].get("cut_s") is not None:
                    continue
                out[lay] = (h, [json.loads(line) for line in f])
    return out


def passes(h, recs):
    """(t from segment start, pass) per scored request, in rid order."""
    t0, lead = h["config"]["t0"], 60.0
    rows = []
    for r in recs:
        if not r["scored"]:
            continue
        done = r["done_t"] > 0 and len(r["token_times"]) == r["output_len"]
        ok = done and r["ttft"] <= r["ttft_slo_s"] and r["tpot"] <= r["tpot_slo_s"]
        rows.append((r["rid"], r["arrival_t"] - t0 - lead, ok))
    rows.sort()
    return np.array([t for _, t, _ in rows]), np.array([o for _, _, o in rows], bool), [rid for rid, _, _ in rows]


def bounds(t, P, best_fixed, W):
    """U, U_half, L for window length W. P is [layout, request] bool; t is arrival from segment start."""
    w = np.clip((t // W).astype(int), 0, None)
    nw = w.max() + 1
    counts = np.stack([np.bincount(w, weights=P[i], minlength=nw) for i in range(len(LAYOUTS))])  # [layout, window]
    N = P.shape[1]
    U = counts.max(0).sum() / N
    half = np.random.default_rng(SEED).random(N) < 0.5
    cA = np.stack([np.bincount(w[half], weights=P[i][half], minlength=nw) for i in range(len(LAYOUTS))])
    cB = counts - cA
    pickA, pickB = cA.argmax(0), cB.argmax(0)  # ties go to LAYOUTS order
    Uh = (cB[pickA, np.arange(nw)].sum() + cA[pickB, np.arange(nw)].sum()) / N
    bf = LAYOUTS.index(best_fixed)
    lag = [bf] + [int(counts[:, i - 1].argmax()) if counts[:, i - 1].max() > counts[bf, i - 1] else bf
                  for i in range(1, nw)]
    L = counts[lag, np.arange(nw)].sum() / N
    return U, Uh, L, counts, lag


def segment_rows(k, seg, runs):
    rids = None
    P, T = {}, None
    for lay in LAYOUTS:
        if lay not in runs:
            continue
        t, ok, r = passes(*runs[lay])
        assert rids is None or r == rids, "layouts must replay the same requests"
        rids, T = r, t
        P[lay] = ok
    # A layout without a result (1P3D: killed by the launch timeout, overloaded) counts as 0 passes; it can never be
    # a window's max, so U, U_half and L are unchanged by it.
    P = np.array([P.get(lay, np.zeros(len(rids), bool)) for lay in LAYOUTS])
    static = {lay: P[i].mean() for i, lay in enumerate(LAYOUTS)}
    best = max(static, key=static.get)
    out = []
    for W in WINDOWS:
        U, Uh, L, _, _ = bounds(T, P, best, W)
        out.append(dict(segment=k, kind=seg["kind"], W_s=W, U=U, U_half=Uh, L=L, best_fixed=best,
                        best_fixed_att=static[best], N=P.shape[1], **{f"static_{lay}": static[lay] for lay in LAYOUTS}))
    return out, T, P, static, best


def figures(k, seg, rows, T, P, static, best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pc = lambda x: 100 * np.asarray(x)  # noqa: E731
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    Ws = [r["W_s"] for r in rows]
    for key, lab, mk in (("U", "U(W): best per window", "o"), ("U_half", "U½(W): split-half bound", "s"),
                         ("L", "L(T = W): lagged controller", "^")):
        ax.plot(Ws, pc([r[key] for r in rows]), marker=mk, lw=2, ms=7, color={"U": "#555", "U_half": "#111",
                "L": "#7b2cbf"}[key], label=lab)
    groups = {}
    for lay in LAYOUTS:  # layouts with the same fixed attainment (e.g. 0%) share one label
        ax.axhline(pc(static[lay]), color=COLORS[lay], lw=1.4, ls=":")
        groups.setdefault(round(float(pc(static[lay])), 2), []).append(LABELS[lay])
    for y, labs in groups.items():
        ax.annotate(" and ".join(labs) + f" fixed ({y:.1f}%)", (Ws[-1], y), fontsize=7, ha="right", va="bottom",
                    color="#333")
    ax.set_xscale("log")
    ax.set_xticks(Ws, [str(w) for w in Ws])
    ax.axvline(180, color="#999", lw=0.8, ls="--")
    ax.set_xlabel("window / readjustment interval W (s)")
    ax.set_ylabel("joint attainment over the segment (%)")
    ax.set_title(f"Segment {k} ({seg['kind']}, {seg['start_utc'][:16]} UTC)", fontsize=10)
    ax.grid(alpha=0.25, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="center left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"readjust_vs_window_seg{k}.{ext}", dpi=150)
    plt.close(fig)

    _, _, _, counts, lag = bounds(T, P, best, 60)
    n = np.bincount(np.clip((T // 60).astype(int), 0, None), minlength=counts.shape[1])
    x = np.arange(counts.shape[1])
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 2]))
    a.plot(x, n / 60, color="#111", lw=2)
    a.set_ylabel("scored req/s")
    b.plot(x, 100 * np.array(seg["code_share"][:len(x)]), color="#111", lw=2)
    b.set_ylabel("code share (%)")
    for i, lay in enumerate(LAYOUTS):
        c.plot(x, 100 * counts[i] / np.maximum(n, 1), color=COLORS[lay], lw=2, marker="o", ms=4, label=LABELS[lay])
    top = 100 * counts.max(0) / np.maximum(n, 1)
    c.scatter(x, top + 3, marker="v", s=40, c=[COLORS[LAYOUTS[j]] for j in counts.argmax(0)], label="measured best")
    pred = seg["predicted_best"][:len(x)]
    c.scatter(x, np.full(len(x), 2), marker="s", s=22, c=[COLORS[p] for p in pred], label="predicted best (model)")
    c.set_ylabel("attainment in minute (%)")
    c.set_ylim(0, 108)
    c.set_xlabel("minute in segment")
    c.legend(fontsize=7.5, frameon=False, ncol=3, loc="lower right")
    for ax in (a, b, c):
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(f"Segment {k} ({seg['kind']}): 60 s windows; marker colors = layout", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"timeline_seg{k}.{ext}", dpi=150)
    plt.close(fig)


def layout_table(k, runs):
    out = []
    for lay in LAYOUTS:
        if lay not in runs:
            out.append(dict(segment=k, layout=lay, N=0, attainment=0.0, note="no result (launch timeout); counted as 0"))
            continue
        h, recs = runs[lay]
        sc = [r for r in recs if r["scored"] and r["done_t"] > 0]
        dec = [r["tpot"] for r in sc if r["output_len"] > 1]
        _, ok, _ = passes(h, recs)
        out.append(dict(segment=k, layout=lay, N=len(ok), attainment=ok.mean(),
                        ttft_p50_ms=pct([r["ttft"] for r in sc], .5) * 1e3, ttft_p90_ms=pct([r["ttft"] for r in sc], .9) * 1e3,
                        tpot_p50_ms=pct(dec, .5) * 1e3, tpot_p90_ms=pct(dec, .9) * 1e3,
                        ttft_pass=np.mean([r["ttft"] <= r["ttft_slo_s"] for r in sc]),
                        tpot_pass=np.mean([r["tpot"] <= r["tpot_slo_s"] for r in sc]),
                        drain_s=h["summary"]["drain_s"], completed=h["summary"]["n_completed"], n=h["config"]["n_planned"],
                        source_sha256=h["config"]["source_sha256"][:8], engine=h["config"]["engine"],
                        nccl=h["config"]["nccl_max_p2p_nchannels"]))
    return out


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.5g}" if isinstance(v, (float, np.floating)) else v for k, v in r.items()})


def main():
    meta = json.loads((HERE / "segments.json").read_text())
    allrows, lay_rows = [], []
    for k, seg in enumerate(meta["segments"], 1):
        if seg.get("dropped"):
            continue
        runs = load_segment(k, seg["p"])
        missing = sorted(set(LAYOUTS) - set(runs))
        if len(runs) < 2:
            print(f"seg{k}: only {sorted(runs)}; skipped")
            continue
        if missing:
            print(f"seg{k}: no result for {missing}; counted as 0 passes")
        rows, T, P, static, best = segment_rows(k, seg, runs)
        figures(k, seg, rows, T, P, static, best)
        allrows += rows
        lay_rows += layout_table(k, runs)
        r = {x["W_s"]: x for x in rows}
        print(f"seg{k}: best fixed {best} {100*static[best]:.2f}%; U½(15) {100*r[15]['U_half']:.2f} "
              f"U½(180) {100*r[180]['U_half']:.2f} L(180) {100*r[180]['L']:.2f} | fast readjust "
              f"{100*(r[15]['U_half']-r[180]['U_half']):+.2f} pp, lag cost {100*(r[180]['U_half']-r[180]['L']):+.2f} pp, "
              f"total {100*(r[15]['U_half']-r[180]['L']):+.2f} pp, L(180) vs fixed {100*(r[180]['L']-static[best]):+.2f} pp")
    if allrows:
        write_csv(HERE / "readjust.csv", allrows)
        write_csv(HERE / "layouts.csv", lay_rows)


if __name__ == "__main__":
    main()
