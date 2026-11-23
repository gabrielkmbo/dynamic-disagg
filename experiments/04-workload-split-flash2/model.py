"""Phase-demand model: T_p, T_d, rho, predicted capacities, workload grid and rate ladders."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

import slo

HERE = Path(__file__).resolve().parent
S = 2048
SLOTS = 64
TARGETS = [1 / 6, 1 / 3, 0.6, 1, 1.7, 3, 6]
LADDER = [0.7, 0.85, 1.0, 1.15, 1.3]
SPLITS = {"1p3d": (1, 3), "2p2d": (2, 2), "3p1d": (3, 1)}
# Workloads beyond the 7-point grid, run with refit-model ladders (workloads_refit.json).
#   edge:   §7 "peak at grid edge" for 1P3D.
#   extend: refit tent peaks rho* = 1/3, 1, 3 (ISL 1136, 1648, 1888) and one point beyond each
#           end of the range (ISL 320, 2016), both outside the handoff's [512, 2000] clamp.
#           Prefill is flat (~37 ms) below 512 tokens, so rho bottoms out near 0.08: ISL 320
#           (rho 0.087) is only ~0.14 decades left of ISL 576, and going lower buys almost nothing.
EXTRA_ISLS = {"edge": [576], "extend": [320, 1136, 1648, 1888, 2016]}
# Prefill lengths for calibration_extra.json. 512 and 2000 repeat calibration.json as a drift check;
# only lengths outside calibration.json's [512, 2000] are merged, so existing predictions are unchanged.
EXTRA_PREFILL_LENS = [256, 320, 384, 448, 512, 2000, 2016, 2032]
# Post-hoc TPOT SLOs (ms) whose re-scored cells the 'bracket' stage makes bracketed. 26 ms is the
# course rule (2 x single-request decode step) applied to this engine (13.0 ms step,
# calibration_decode_small.json). Runs still use the staff 97.2 ms config, so they are valid for both.
BRACKET_TPOT_SLOS_MS = [26.0]


def load_calibration(path=HERE / "calibration.json", extra=HERE / "calibration_extra.json"):
    cal = json.loads(Path(path).read_text())
    if Path(extra).exists():
        lens = [int(k) for k in cal["prefill"]]
        for k, v in json.loads(Path(extra).read_text())["prefill"].items():
            if not min(lens) <= int(k) <= max(lens):
                cal["prefill"][k] = v
    return cal


def sig2(x):
    return float(f"{x:.2g}")


class Model:
    def __init__(self, cal, u_p=0.85, decode_eff=1.0, batch=SLOTS):
        self.u_p, self.decode_eff, self.batch = u_p, decode_eff, batch
        p = sorted((int(k), v["p50_s"]) for k, v in cal["prefill"].items())
        self.pl, self.pt = np.array([x for x, _ in p], float), np.array([y for _, y in p])
        d = cal["decode"]
        self.ctxs = sorted({r["ctx"] for r in d})
        self.bs = sorted({r["batch"] for r in d})
        self.grid = np.array([[next(r["p50_s"] for r in d if r["ctx"] == c and r["batch"] == b)
                               for b in self.bs] for c in self.ctxs])

    @staticmethod
    def _lin(xs, ys, x):
        xs = np.asarray(xs, float)
        i = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2))
        return ys[i] + (ys[i + 1] - ys[i]) * (x - xs[i]) / (xs[i + 1] - xs[i])

    def prefill(self, isl):
        return float(self._lin(self.pl, self.pt, isl))

    def step(self, batch, ctx):
        col = np.array([self._lin(self.ctxs, self.grid[:, j], ctx) for j in range(len(self.bs))])
        return float(self._lin(self.bs, col, batch))

    def t_p(self, isl):
        return self.prefill(isl) / self.u_p

    def t_d(self, isl):
        osl = S - isl
        return (osl - 1) * self.step(self.batch, isl + osl / 2) / self.batch / self.decode_eff

    def rho(self, isl):
        return self.t_p(isl) / self.t_d(isl)

    def capacity(self, isl, layout):
        tp, td = self.t_p(isl), self.t_d(isl)
        if layout == "coloc":
            return 4 / (tp + td)
        n_p, n_d = SPLITS[layout]
        return min(n_p / tp, n_d / td)

    def fungible(self, isl):
        return 4 / (self.t_p(isl) + self.t_d(isl))

    def invert(self, target):
        cands = range(512, 2001, 16)
        return min(cands, key=lambda L: abs(math.log(self.rho(L) / target)))

    def workload(self, isl, target=None):
        osl = S - isl
        pred = {lay: self.capacity(isl, lay) for lay in [*SPLITS, "coloc"]}
        return dict(target_rho=target, isl=isl, osl=osl, trace=f"traces/s{S}_i{isl}.jsonl",
                    prefill_p50_s=self.prefill(isl), step_b64_s=self.step(self.batch, isl + osl / 2),
                    t_p=self.t_p(isl), t_d=self.t_d(isl), rho=self.rho(isl),
                    fungible_rps=self.fungible(isl), **slo.slos(isl), predicted_rps=pred,
                    rates={lay: [sig2(f * c) for f in LADDER] for lay, c in pred.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", default=str(HERE / "calibration.json"))
    ap.add_argument("--u-p", type=float, default=0.85)
    ap.add_argument("--decode-eff", type=float, default=1.0)
    ap.add_argument("--extra-isl", type=int, nargs="*", default=[])
    ap.add_argument("--out", default=str(HERE / "workloads.json"))
    args = ap.parse_args()
    m = Model(load_calibration(args.calibration), args.u_p, args.decode_eff)
    picks = {}
    for t in TARGETS:
        isl = m.invert(t)
        while isl in picks.values():
            isl += 16
        picks[t] = isl
    rows = [m.workload(isl, t) for t, isl in picks.items()]
    rows += [m.workload(isl) for isl in args.extra_isl if isl not in picks.values()]
    rows.sort(key=lambda r: r["isl"])
    rhos = [r["rho"] for r in rows]
    stars = {lay: n_p / n_d for lay, (n_p, n_d) in SPLITS.items()}
    star_isl = {lay: m.invert(s) for lay, s in stars.items()}
    out = dict(u_p=args.u_p, decode_eff=args.decode_eff, slots=SLOTS, S=S, rho_star=stars,
               rho_star_isl=star_isl, rho_range=[min(rhos), max(rhos)], workloads=rows)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    for r in rows:
        print(f"target {r['target_rho'] or 0:5.3f}  ISL {r['isl']:4d} OSL {r['osl']:4d}  "
              f"T_p {r['t_p']*1e3:6.1f} ms  T_d {r['t_d']*1e3:6.1f} ms  rho {r['rho']:5.2f}  "
              f"TTFT {r['ttft_slo_s']*1e3:5.1f}  "
              + "  ".join(f"{k} {v:5.2f}" for k, v in r["predicted_rps"].items()))
    print("rho* ISL:", star_isl, "rho range:", out["rho_range"])
    assert len({r["isl"] for r in rows}) == len(rows)
    assert all(min(rhos) < s < max(rhos) for s in stars.values())


if __name__ == "__main__":
    main()
