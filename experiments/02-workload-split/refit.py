"""§7 refit: fit U_P from prefill-bound cells and a decode efficiency from decode-bound cells.

Reads the core-stage goodput table and calibration.json, writes refit.json, and
(with --write) workloads_refit.json with ρ and capacities recomputed under the fit.
"""

import argparse
import json
from pathlib import Path
import statistics as st

import analyze
from model import EXTRA_ISLS, Model, SPLITS, load_calibration

HERE = Path(__file__).resolve().parent


def fit(table, m, min_margin=1.15):
    """Per-cell fits from bracketed core cells whose calibrated bottleneck is clear."""
    up, de = [], []
    for t in table:
        if t["layout"] not in SPLITS or t["goodput_kind"] != "~":
            continue
        n_p, n_d = SPLITS[t["layout"]]
        cp, cd = n_p / m.t_p(t["isl"]), n_d / m.t_d(t["isl"])
        if max(cp, cd) / min(cp, cd) < min_margin:
            continue
        g = t["goodput_rps"]
        if cp < cd:
            up.append(dict(layout=t["layout"], isl=t["isl"], u_p=g * m.prefill(t["isl"]) / n_p))
        else:
            de.append(dict(layout=t["layout"], isl=t["isl"],
                           decode_eff=g * m.t_d(t["isl"]) / n_d))
    return up, de


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--extra-isl", type=int, nargs="*",
                    default=sorted({i for v in EXTRA_ISLS.values() for i in v}))
    args = ap.parse_args()
    cal = load_calibration()
    wl = json.loads((HERE / "workloads.json").read_text())
    m0 = Model(cal, wl["u_p"], wl["decode_eff"])
    table = analyze.goodput_table(analyze.load_runs(["core"]), wl)
    for lay in SPLITS:
        r = [t["measured_over_predicted"] for t in table if t["layout"] == lay and t["goodput_kind"] == "~"]
        print(f"{lay} median measured/predicted {st.median(r):.3f} over {len(r)} bracketed cells")
    up, de = fit(table, m0)
    for x in up + de:
        print("  ", x)
    by_up = {lay: st.median(v) for lay in SPLITS if (v := [x["u_p"] for x in up if x["layout"] == lay])}
    by_de = {lay: st.median(v) for lay in SPLITS
             if (v := [x["decode_eff"] for x in de if x["layout"] == lay])}
    # Each split weighted equally: the pooled median would be 1P3D's (5 of 9 prefill-bound cells).
    out = dict(u_p=st.median(by_up.values()), decode_eff=st.median(by_de.values()),
               u_p_pooled=st.median(x["u_p"] for x in up),
               decode_eff_pooled=st.median(x["decode_eff"] for x in de),
               u_p_by_layout=by_up, decode_eff_by_layout=by_de, cells_u_p=up, cells_decode_eff=de)
    print({k: v for k, v in out.items() if not k.startswith("cells")})
    m1 = Model(cal, out["u_p"], out["decode_eff"])
    isls = sorted({w["isl"] for w in wl["workloads"]} | set(args.extra_isl))
    print("refit rho:", {i: round(m1.rho(i), 3) for i in isls})
    print("refit rho* ISL:", {lay: m1.invert(n_p / n_d) for lay, (n_p, n_d) in SPLITS.items()})
    (HERE / "refit.json").write_text(json.dumps(out, indent=2) + "\n")
    if args.write:
        rows = [m1.workload(i, next((w["target_rho"] for w in wl["workloads"] if w["isl"] == i), None))
                for i in isls]
        refit = dict(wl, u_p=out["u_p"], decode_eff=out["decode_eff"], workloads=rows,
                     rho_star_isl={lay: m1.invert(n_p / n_d) for lay, (n_p, n_d) in SPLITS.items()},
                     rho_range=[min(r["rho"] for r in rows), max(r["rho"] for r in rows)])
        (HERE / "workloads_refit.json").write_text(json.dumps(refit, indent=2) + "\n")


if __name__ == "__main__":
    main()
