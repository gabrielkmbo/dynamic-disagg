"""Post-hoc: re-score every recorded run under tighter TPOT SLOs (TTFT SLO unchanged).

The course rule is TPOT SLO = 2 x the single-request decode step. On our engine that step is
13.0 ms (calibration_decode_small.json), so the rule gives about 26 ms instead of the staff HF 97.2 ms.

Caveat: the rate ladders, ladder stops and early stops were decided under 97.2 ms, so a
cell whose lowest tested rate already fails is reported as a bound ("<").

Writes tpot_rescore/goodput_tpot.csv and tpot_rescore/*.png.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import analyze
from analyze import COLORS, LABELS, SPLITS, crossing

HERE = Path(__file__).resolve().parent
OUT = HERE / "tpot_rescore"


def load(stages_skip=("smoke", "fixed_rate")):
    """Per run: layout, isl, rate, seed, n_planned, and (ttft, tpot, ttft_slo) for completed requests."""
    runs = []
    for path in sorted((HERE / "raw").glob("*/*.jsonl")):
        if path.parent.name in stages_skip:
            continue
        with path.open() as f:
            c = json.loads(next(f))["config"]
            reqs = []
            for line in f:
                r = json.loads(line)
                if len(r["tokens"]) == r["output_len"] and r["done_t"] > 0:
                    reqs.append((r["ttft"], r["tpot"]))
        runs.append(dict(layout=c["layout"], isl=c["isl"], rate=c["rate"], seed=c["seed"],
                         n=c["n_planned"], ttft_slo=c["ttft_slo_s"], tag=c["tag"],
                         ttft=np.array([x[0] for x in reqs]), tpot=np.array([x[1] for x in reqs])))
    return runs


def table(runs, tpot_slo, fung):
    cells = {}
    for r in runs:
        if r["seed"] != 1234:
            continue
        ok = int(((r["ttft"] <= r["ttft_slo"]) & (r["tpot"] <= tpot_slo)).sum())
        cells.setdefault((r["layout"], r["isl"]), {})[r["rate"]] = 100 * ok / r["n"]
    rows = []
    for (lay, isl), pts in sorted(cells.items()):
        g, kind = crossing(sorted(pts.items()))
        rows.append(dict(tpot_slo_ms=tpot_slo * 1e3, layout=lay, isl=isl, osl=2048 - isl,
                         goodput_rps=g, goodput_kind=kind, eta_refit=g / fung[isl],
                         rates=" ".join(f"{x:g}" for x in sorted(pts)),
                         attainments=" ".join(f"{pts[x]:.1f}" for x in sorted(pts))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slos-ms", type=float, nargs="+", default=[26.0, 40.0, 60.0, 97.2])
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    wr = json.loads((HERE / "workloads_refit.json").read_text())
    m = analyze.model_for(wr)
    runs = load()
    isls = sorted({r["isl"] for r in runs})
    fung = {i: m.fungible(i) for i in isls}
    rho = {i: m.rho(i) for i in isls}
    allrows = []
    for s in args.slos_ms:
        allrows += table(runs, s / 1e3, fung)
    analyze.write_csv(OUT / "goodput_tpot.csv", allrows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    slos = args.slos_ms
    fig, axes = plt.subplots(1, len(slos), figsize=(3.9 * len(slos), 3.9), sharey=True,
                             layout="constrained", squeeze=False)
    for ax, s in zip(axes[0], slos):
        for lay in [*SPLITS, "coloc"]:
            pts = sorted((r for r in allrows if r["tpot_slo_ms"] == s and r["layout"] == lay),
                         key=lambda r: r["isl"])
            x = [rho[r["isl"]] for r in pts]
            ax.plot(x, [r["goodput_rps"] for r in pts], "-", color=COLORS[lay], lw=1.6, label=LABELS[lay])
            for r, xi in zip(pts, x):
                ax.plot(xi, r["goodput_rps"], "o", ms=5, color=COLORS[lay],
                        mfc="white" if r["goodput_kind"] != "~" else COLORS[lay], mew=1.3)
        ax.set_xscale("log")
        ax.set_title(f"TPOT SLO {s:g} ms" + ("  (staff, used)" if s == 97.2 else "  (2× our b=1 step)" if s == 26 else ""),
                     fontsize=9)
        ax.set_xlabel("ρ (refit)")
        ax.grid(alpha=0.15)
    axes[0][0].set_ylabel("goodput (rps); hollow = upper bound (<)")
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("Re-scored goodput under tighter TPOT SLOs (same runs, TTFT SLO unchanged)", fontsize=10)
    fig.savefig(OUT / "goodput_vs_tpot_slo.png", dpi=180)
    fig.savefig(OUT / "goodput_vs_tpot_slo.pdf", metadata={"CreationDate": None, "ModDate": None})

    for s in slos:
        print(f"\n== TPOT SLO {s:g} ms ==")
        print("ISL   rho   " + "  ".join(f"{lay:>9s}" for lay in [*SPLITS, "coloc"]) + "   best split / coloc")
        for i in isls:
            r = {x["layout"]: x for x in allrows if x["tpot_slo_ms"] == s and x["isl"] == i}
            lab = lambda x: f"{'' if x['goodput_kind'] == '~' else x['goodput_kind']}{x['goodput_rps']:.2f}"
            best = max(r[l]["goodput_rps"] for l in SPLITS)
            print(f"{i:4d} {rho[i]:6.2f} " + "  ".join(f"{lab(r[l]):>9s}" for l in [*SPLITS, "coloc"])
                  + f"   {best / r['coloc']['goodput_rps']:.2f}")


if __name__ == "__main__":
    main()
