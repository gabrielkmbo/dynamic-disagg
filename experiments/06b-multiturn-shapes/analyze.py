"""Experiment 6b figures and CSVs from the run headers in raw/<stage>/*.jsonl, per conversation shape.

    python experiments/06b-multiturn-shapes/analyze.py                     # stage ladder -> figures/<shape>/, CSVs
    python experiments/06b-multiturn-shapes/analyze.py --raw DIR --stages cpu --out DIR

Goodput is the highest rate (conversations/s) at which at least 90% of scored turns meet both SLOs; the 90%
crossing is interpolated linearly between that rate and the lowest failing rate above it (ladder.crossing).
Colocated has two series, R and local cache (run as BF); its local result fills both the BF and PK columns.
Shape orig starts from experiment 6's bracket; those two points come from its plan's `known` (no run here).

Per shape (figures/<shape>/):
1. goodput_grid        layout x policy heatmap: highest pass and crossing written in
2. attainment_vs_rate  one panel per layout, one curve per policy
3. kv_memory           at each series' highest passing rate: peak KV memory (the sample with the largest total
                       on any rank of that role), stacked decode-active / stored / in-flight, P and D ranks apart
4. kv_traffic          GB per turn moved P->D and D->P
Across shapes (figures/): goodput_vs_shape. CSVs: mt6b.csv (one row per run), goodput.csv (one row per series),
single_turn.csv (BF and PK goodput against experiment 4's single-turn goodput at the same ISL).
"""

import argparse
import csv
import json
from pathlib import Path

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ladder  # noqa: E402

SHAPES = ["mtA", "mtB", "mtC", "orig"]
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
    """{(shape, layout, policy): runs sorted by rate}; a rate measured twice keeps the later stage's run."""
    out = {}
    for h in runs:
        c = h["config"]
        out.setdefault((c.get("shape", "orig"), c["layout"], c["policy"]), {})[c["rate"]] = h
    return {k: [v[r] for r in sorted(v)] for k, v in out.items()}


def known_points(plans_dir):
    """{(shape, layout, policy): {rate: attainment}} from plans' `known` (orig: experiment 6's bracket)."""
    out = {}
    for path in Path(plans_dir).glob("ladder_*.json"):
        plan = json.loads(path.read_text())
        notes = plan.get("known_note", {})
        # A rate that crashed twice is a failed rung for the ladder only; it has no attainment to interpolate from.
        pts = {float(r): a for r, a in plan.get("known", {}).items() if "crashed" not in notes.get(r, "")}
        if pts:
            out[(plan["shape"], plan["layout"], plan["policy"])] = pts
    return out


def attainments(rs, known=None):
    return {**(known or {}), **{h["config"]["rate"]: h["summary"]["attainment_pct"] for h in rs}}


def bracket(att):
    """(highest pass, lowest fail above it, interpolated 90% crossing)."""
    P = max((r for r, a in att.items() if a >= 90), default=None)
    F = min((r for r, a in att.items() if a < 90 and (P is None or r > P)), default=None)
    return P, F, ladder.crossing(att, P, F)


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


def fig_goodput(S, out, B, shape):
    """B: {(layout, policy): (pass, fail, crossing)} for this shape."""
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    key = lambda lay, p: (lay, "BF" if lay == "coloc" and p == "PK" else p)  # noqa: E731
    grid = [[(B.get(key(lay, p), (None,))[0] or 0.0) for p in POLICIES] for lay in LAYOUTS]
    im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(max(r) for r in grid) * 1.6 or 1)
    for i, lay in enumerate(LAYOUTS):
        for j, p in enumerate(POLICIES):
            name = label(lay, p) + (" (same)" if lay == "coloc" and p == "PK" else "")
            P, F, X = B.get(key(lay, p), (None, None, None))
            txt = "—" if P is None else f"{P:.2g}" + (f" (x {X:.2f})" if X is not None else " (>)")
            ax.text(j, i, f"{txt}\n{name}", ha="center", va="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(3), POLICIES)
    ax.set_yticks(range(4), [NAMES[lay] for lay in LAYOUTS])
    ax.set_title(f"{shape}: goodput, conv/s (highest pass; x = 90% crossing)", color=TEXT, fontsize=10)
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
            rs = sorted(rs, key=lambda h: h["config"]["rate"])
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


def input_share(shape):
    """Unique input tokens / all unique tokens of one conversation: the shape's prefill/decode work split."""
    from conversations import SHAPES as TOKENS, TURNS
    first, user, out_len = TOKENS[shape]
    isl, osl = first + (TURNS - 1) * user, TURNS * out_len
    return isl / (isl + osl)


def fig_vs_shape(B, out):
    """Goodput (highest pass) per (layout, policy) against the shape's input share.

    mtA/mtB/mtC are one family (final context 2048, 64-token user messages), so they are joined by lines. orig
    (experiment 6's shape: 1792 final context, 128-token messages) is not on that family: it is drawn as an unjoined
    hollow marker at its own input share instead of continuing the lines."""
    family = [sh for sh in ("mtA", "mtB", "mtC") if any(k[0] == sh for k in B)]
    has_orig = any(k[0] == "orig" for k in B)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    for ax, lay in zip(axes, LAYOUTS):
        for p in (["R", "BF"] if lay == "coloc" else POLICIES):
            ys = [(B.get((sh, lay, p), (None,))[0]) for sh in family]
            ax.plot([input_share(sh) for sh in family], [y if y is not None else float("nan") for y in ys],
                    marker="o", markersize=6, linewidth=2, color=COLORS[p], label=label(lay, p))
            y = B.get(("orig", lay, p), (None,))[0] if has_orig else None
            if y is not None:
                ax.plot([input_share("orig")], [y], marker="o", markersize=7, linestyle="none",
                        markerfacecolor="white", markeredgewidth=1.8, color=COLORS[p])
        ticks = family + (["orig"] if has_orig else [])
        ax.set_xticks([input_share(sh) for sh in ticks],
                      [f"{sh}\n{100 * input_share(sh):.0f}%" for sh in ticks], fontsize=8)
        ax.set_xlim(0.2, 1.02)
        ax.set_title(NAMES[lay], color=TEXT, fontsize=10)
        ax.set_xlabel("input share of conversation tokens", color=TEXT)
        style(ax)
        ax.legend(frameon=False, fontsize=8)
    if has_orig:
        fig.text(0.01, 0.005, "hollow markers: experiment 6's shape (orig, 640/128/192, final context 1792), "
                 "not part of the mtA–mtC family", color=MUTED, fontsize=8)
    axes[0].set_ylabel("goodput (conversations/s)", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "goodput_vs_shape.png", dpi=150)
    plt.close(fig)


def write_goodput(B, out, exp4):
    rows = []
    for (sh, lay, p), (P, F, X) in sorted(B.items(), key=lambda kv: (SHAPES.index(kv[0][0]), LAYOUTS.index(kv[0][1]),
                                                                       POLICIES.index(kv[0][2]))):
        rows.append(dict(shape=sh, layout=lay, policy=p, label=label(lay, p), goodput_pass=P, first_fail=F,
                         crossing=None if X is None else round(X, 3)))
    with (out / "goodput.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    single = []
    for r in rows:
        ref = exp4.get(r["shape"], {}).get(r["layout"])
        if r["policy"] in ("BF", "PK") and ref:
            single.append(dict(shape=r["shape"], isl=exp4[r["shape"]]["isl"], layout=r["layout"], policy=r["label"],
                               multiturn_conv_s=r["goodput_pass"], multiturn_crossing=r["crossing"],
                               exp4_single_turn_req_s=ref,
                               ratio=None if r["goodput_pass"] is None else round(r["goodput_pass"] / ref, 3)))
    if single:
        with (out / "single_turn.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(single[0]))
            w.writeheader()
            w.writerows(single)
    return rows


def write_csv(runs, out):
    fields = ["stage", "shape", "layout", "policy", "label", "rate", "n_conv", "attainment_pct", "conv_all_pass_pct",
              "turns_per_s", "out_tok_per_s", "ttft_p90", "tpot_p90", "hits", "misses", "miss_rate",
              "store_evictions", "late_returns", "returns_skipped", "gb_fwd_per_turn", "gb_ret_per_turn", "peak_p_gb", "peak_d_gb",
              "store_budget_gb", "prefill_busy_s", "early_stopped"]
    with (out / "mt6b.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for h in sorted(runs, key=lambda h: (h["config"].get("shape", ""), h["config"]["layout"], h["config"]["policy"],
                                             h["config"]["rate"])):
            c, s = h["config"], h["summary"]
            peak = {role: max((r["memory"]["total_peak"] for r in h["ranks"] if r["role"] in role), default=0) / GB
                    for role in (("prefill", "mixed"), ("decode",))}
            budgets = [r["store"]["budget"] for r in h["ranks"] if r["role"] != "decode"]
            w.writerow(dict(
                stage=c["stage"], shape=c.get("shape"), layout=c["layout"], policy=c["policy"], label=label(c["layout"], c["policy"]),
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
    ap.add_argument("--stages", nargs="+", default=["ladder"])
    ap.add_argument("--out", default=str(HERE / "figures"))
    ap.add_argument("--plans", default=str(HERE / "plans"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load(args.raw, args.stages)
    S = series(runs)
    known = known_points(args.plans)
    B = {k: bracket(attainments(rs, known.get(k))) for k, rs in S.items()}
    write_csv(runs, out)
    pred = Path(args.plans) / "predicted.json"
    exp4 = json.loads(pred.read_text())["exp4_goodput"] if pred.exists() else {}
    write_goodput(B, out, exp4)
    for shape in sorted({k[0] for k in S}, key=lambda sh: SHAPES.index(sh) if sh in SHAPES else 99):
        sub = out / shape
        sub.mkdir(exist_ok=True)
        S1 = {(lay, p): rs for (sh, lay, p), rs in S.items() if sh == shape}
        B1 = {(lay, p): b for (sh, lay, p), b in B.items() if sh == shape}
        fig_goodput(S1, sub, B1, shape)
        fig_attainment(S1, sub)
        fig_memory(S1, sub)
        fig_traffic(S1, sub)
    fig_vs_shape(B, out)
    for (sh, lay, p), (P, F, X) in sorted(B.items()):
        rates = [h["config"]["rate"] for h in S[(sh, lay, p)]]
        print(f"{sh:4s} {NAMES[lay]:9s} {label(lay, p):5s} pass {P}  fail {F}  crossing "
              f"{'-' if X is None else f'{X:.3f}'}  runs {rates}")


if __name__ == "__main__":
    main()
