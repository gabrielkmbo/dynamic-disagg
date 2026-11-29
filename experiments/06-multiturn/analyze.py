"""Experiment 6 figures and mt.csv from the run headers in raw/<stage>/*.jsonl.

    python experiments/06-multiturn/analyze.py                       # stages round1 + round2 -> figures/
    python experiments/06-multiturn/analyze.py --raw DIR --stages cpu --out DIR

Goodput is the highest rate (conversations/s) at which at least 90% of scored turns meet both SLOs.
Colocated has two series, R and local cache (run as BF); its local result fills both the BF and PK columns.

1. goodput_grid        layout x policy heatmap, numbers written in
2. attainment_vs_rate  one panel per layout, one curve per policy
3. kv_memory           at each series' highest passing rate: peak KV memory (the sample with the largest total
                       on any rank of that role), stacked decode-active / stored / in-flight, P and D ranks apart
4. kv_traffic          GB per turn moved P->D and D->P
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
LAYOUTS = ["coloc", "1p3d", "2p2d", "3p1d"]
POLICIES = ["R", "BF", "PK"]
NAMES = {"coloc": "Colocated", "1p3d": "1P3D", "2p2d": "2P2D", "3p1d": "3P1D"}
COLORS = {"R": "#257de0", "BF": "#f47230", "PK": "#00b894"}   # categorical slots 1-3
PARTS = [("active", "decode-active", "#257de0"), ("stored", "stored", "#f47230"), ("inflight", "in-flight", "#00b894")]
TEXT, MUTED = "#191919", "#666666"
GB = 1e9


def label(layout, policy):
    return "local" if layout == "coloc" and policy != "R" else policy


def load(raw, stages):
    runs = []
    for stage in stages:
        for path in sorted((Path(raw) / stage).glob("*.jsonl")):
            with path.open() as fh:
                h = json.loads(fh.readline())
            if h.get("summary", {}).get("done"):
                runs.append(h)
    return runs


def series(runs):
    """{(layout, policy): runs sorted by rate}; a rate measured twice keeps the later stage's run."""
    out = {}
    for h in runs:
        c = h["config"]
        out.setdefault((c["layout"], c["policy"]), {})[c["rate"]] = h
    return {k: [v[r] for r in sorted(v)] for k, v in out.items()}


def goodput(rs):
    passing = [h["config"]["rate"] for h in rs if h["summary"]["attainment_pct"] >= 90]
    return max(passing, default=0.0)


def best_run(rs):
    """The run at the highest passing rate, else the lowest rate."""
    g = goodput(rs)
    return next((h for h in rs if h["config"]["rate"] == g), rs[0])


def peak_parts(h, role):
    """Components (GB) of the largest-total sample on any rank of this role; None if no such rank."""
    best = None
    for r in h["ranks"]:
        if r.get("role") != role:
            continue
        for s in r["memory"]["samples"]:
            if best is None or sum(s[1:]) > sum(best[1:]):
                best = s
    return None if best is None else [x / GB for x in best[1:]]


def roles(layout):
    return [("mixed", "GPU")] if layout == "coloc" else [("prefill", "P"), ("decode", "D")]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_goodput(S, out):
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    grid = [[goodput(S.get((lay, "BF" if lay == "coloc" and p == "PK" else p), [])) for p in POLICIES]
            for lay in LAYOUTS]
    im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(max(r) for r in grid) * 1.25 or 1)
    for i, lay in enumerate(LAYOUTS):
        for j, p in enumerate(POLICIES):
            name = label(lay, p) + (" (same)" if lay == "coloc" and p == "PK" else "")
            ax.text(j, i, f"{grid[i][j]:.2g}\n{name}", ha="center", va="center", fontsize=9, color=TEXT)
    ax.set_xticks(range(3), POLICIES)
    ax.set_yticks(range(4), [NAMES[lay] for lay in LAYOUTS])
    ax.set_title("Goodput (conversations/s, >= 90% of turns pass)", color=TEXT, fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out / "goodput_grid.png", dpi=150)
    plt.close(fig)


def fig_attainment(S, out):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, lay in zip(axes, LAYOUTS):
        for p in POLICIES:
            rs = S.get((lay, p))
            if not rs:
                continue
            ax.plot([h["config"]["rate"] for h in rs], [h["summary"]["attainment_pct"] for h in rs],
                    marker="o", markersize=5, linewidth=2, color=COLORS[p], label=label(lay, p))
        ax.axhline(90, color=MUTED, linewidth=1, linestyle="--")
        ax.set_title(NAMES[lay], color=TEXT, fontsize=10)
        ax.set_xlabel("conversations/s", color=TEXT)
        ax.set_ylim(0, 103)
        style(ax)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("turns passing both SLOs (%)", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "attainment_vs_rate.png", dpi=150)
    plt.close(fig)


def fig_memory(S, out):
    bars = []
    for lay in LAYOUTS:
        for p in POLICIES:
            if (lay, p) in S:
                h = best_run(S[(lay, p)])
                for role, short in roles(lay):
                    parts = peak_parts(h, role)
                    if parts is not None:
                        bars.append((f"{NAMES[lay]} {label(lay, p)}\n{short} @{h['config']['rate']:.3g}", parts))
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(bars) + 2), 4.2))
    bottom = [0.0] * len(bars)
    for k, (_, name, color) in enumerate(PARTS):
        vals = [b[1][k] for b in bars]
        ax.bar(range(len(bars)), vals, bottom=bottom, color=color, label=name, width=0.7,
               edgecolor="white", linewidth=1)
        bottom = [a + b for a, b in zip(bottom, vals)]
    ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=7, rotation=90)
    ax.set_ylabel("peak KV memory per GPU (GB)", color=TEXT)
    ax.set_title("KV memory at each series' highest passing rate", color=TEXT, fontsize=10)
    style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "kv_memory.png", dpi=150)
    plt.close(fig)


def fig_traffic(S, out):
    keys = [(lay, p) for lay in LAYOUTS for p in POLICIES if (lay, p) in S]
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(keys) + 2), 4))
    for off, field, name, color in ((-0.2, "gb_fwd_per_turn", "P->D", "#257de0"),
                                    (0.2, "gb_ret_per_turn", "D->P", "#f47230")):
        vals = [best_run(S[k])["summary"][field] for k in keys]
        ax.bar([i + off for i in range(len(keys))], vals, width=0.38, color=color, label=name)
    ax.set_xticks(range(len(keys)), [f"{NAMES[lay]}\n{label(lay, p)}" for lay, p in keys], fontsize=8)
    ax.set_ylabel("GB moved per turn", color=TEXT)
    ax.set_title("KV traffic per turn", color=TEXT, fontsize=10)
    style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "kv_traffic.png", dpi=150)
    plt.close(fig)


def write_csv(runs, out):
    fields = ["stage", "layout", "policy", "label", "rate", "n_conv", "attainment_pct", "conv_all_pass_pct",
              "turns_per_s", "out_tok_per_s", "ttft_p90", "tpot_p90", "hits", "misses", "miss_rate",
              "store_evictions", "late_returns", "returns_skipped", "gb_fwd_per_turn", "gb_ret_per_turn", "peak_p_gb", "peak_d_gb",
              "store_budget_gb", "prefill_busy_s", "early_stopped"]
    with (out / "mt.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for h in sorted(runs, key=lambda h: (h["config"]["layout"], h["config"]["policy"], h["config"]["rate"])):
            c, s = h["config"], h["summary"]
            peak = {role: max((r["memory"]["total_peak"] for r in h["ranks"] if r["role"] in role), default=0) / GB
                    for role in (("prefill", "mixed"), ("decode",))}
            budgets = [r["store"]["budget"] for r in h["ranks"] if r["role"] != "decode"]
            w.writerow(dict(
                stage=c["stage"], layout=c["layout"], policy=c["policy"], label=label(c["layout"], c["policy"]),
                rate=c["rate"], n_conv=c["n_conv"], **{k: s.get(k) for k in (
                    "attainment_pct", "conv_all_pass_pct", "turns_per_s", "out_tok_per_s", "ttft_p90", "tpot_p90",
                    "hits", "misses", "store_evictions", "late_returns", "returns_skipped", "gb_fwd_per_turn", "gb_ret_per_turn",
                    "early_stopped")},
                miss_rate=s["misses"] / max(s["hits"] + s["misses"], 1),
                peak_p_gb=peak[("prefill", "mixed")], peak_d_gb=peak[("decode",)],
                store_budget_gb=min(budgets, default=0) / GB,
                prefill_busy_s=[round(r["prefill_busy_s"], 2) for r in h["ranks"]]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(HERE / "raw"))
    ap.add_argument("--stages", nargs="+", default=["round1", "round2"])
    ap.add_argument("--out", default=str(HERE / "figures"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load(args.raw, args.stages)
    S = series(runs)
    write_csv(runs, out)
    fig_goodput(S, out)
    fig_attainment(S, out)
    fig_memory(S, out)
    fig_traffic(S, out)
    for (lay, p), rs in sorted(S.items()):
        print(f"{NAMES[lay]:9s} {label(lay, p):5s} goodput {goodput(rs):.3g}  rates {[h['config']['rate'] for h in rs]}")


if __name__ == "__main__":
    main()
