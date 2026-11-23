"""Latency of every config at one fixed rate (stage.py fixed_rate) -> fixed_rate/.

Rule, per (config, workload), using the run at the fixed rate (not interpolated goodput):
  dropped  - misses the loose (recorded, 97.2 ms TPOT) SLO at this rate, i.e. the config is overloaded
             (at 97.2 ms almost every failure is TTFT queueing); cells whose 97.2 ms goodput is clearly
             below the rate are not run at all and are dropped too
  filled   - meets the 26 ms TPOT SLO
  hollow   - meets 97.2 ms but not 26 ms: stable, but TPOT too high
An SLO is met when >= 90% of planned requests meet both TTFT and TPOT (same rule as goodput).

    .venv/bin/python experiments/02-workload-split/fixed_rate.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import analyze  # noqa: E402
import plots  # noqa: E402
from analyze import LABELS, S  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "fixed_rate"
STRICT_TPOT_MS = 26.0
PASS_PCT = 90


def latest(rows):
    out = {}
    for r in rows:
        k = (r["layout"], r["isl"])
        if r["seed"] == 1234 and (k not in out or r["version"] > out[k]["version"]):
            out[k] = r
    return out


def table():
    cells = json.loads((HERE / "plans" / "fixed_rate_cells.json").read_text())
    loose = latest(analyze.load_runs(["fixed_rate"]))
    strict = latest(analyze.load_runs(["fixed_rate"], tpot_slo=STRICT_TPOT_MS / 1e3))
    out = []
    for c in cells:
        k = (c["layout"], c["isl"])
        r, r26 = loose.get(k), strict.get(k)
        row = dict(layout=c["layout"], isl=c["isl"], osl=S - c["isl"], rate=c["rate"],
                   run_seconds=c["run_seconds"], goodput_97_rps=c["goodput_97_rps"],
                   goodput_26_rps=c["goodput_26_rps"], planned_run=c["run"])
        if r is None:
            row.update(status="dropped" if not c["run"] else "missing",
                       reason="not run: 97.2 ms goodput below 0.9x rate" if not c["run"] else "run missing")
        else:
            a97, a26 = r["attainment_pct"], r26["attainment_pct"]
            status = ("dropped" if a97 < PASS_PCT else "filled" if a26 >= PASS_PCT else "hollow")
            row.update(status=status,
                       reason={"dropped": "misses 97.2 ms SLO at this rate",
                               "filled": "meets 26 ms SLO", "hollow": "meets 97.2 ms, not 26 ms"}[status],
                       attainment_97_pct=a97, attainment_26_pct=a26,
                       ttft_pass_pct=r["ttft_pass_pct"], tpot_pass_26_pct=r26["tpot_pass_pct"],
                       early_stopped=r["early_stopped"], completed=r["completed"], n=r["n"],
                       ttft_p50_ms=r["ttft_p50_ms"], ttft_p90_ms=r["ttft_p90_ms"],
                       tpot_p50_ms=r["tpot_p50_ms"], tpot_p90_ms=r["tpot_p90_ms"],
                       prefill_busy_frac=r["prefill_busy_frac"], decode_mean_batch_late=r["decode_mean_batch_late"],
                       tag=r["tag"])
        out.append(row)
    return out


def figure(rows, rate, name):
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullFormatter
    rho = {w["isl"]: w["rho"] for w in json.loads((HERE / "workloads_refit.json").read_text())["workloads"]}
    isls = sorted({r["isl"] for r in rows})
    norm = LogNorm(min(rho[i] for i in isls), max(rho[i] for i in isls))
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(8.6, 6.4), layout="constrained")
    n_drop = sum(r["status"] == "dropped" for r in rows)
    for isl in isls:
        pts = [r for r in rows if r["isl"] == isl and r["status"] in ("filled", "hollow")]
        c = cmap(norm(rho[isl]))
        ok = [p for p in pts if p["status"] == "filled"]
        dom = lambda q, p: q["tpot_p90_ms"] <= p["tpot_p90_ms"] and q["ttft_p90_ms"] <= p["ttft_p90_ms"] and q is not p
        front = sorted((p for p in ok if not any(dom(q, p) for q in ok)), key=lambda p: p["tpot_p90_ms"])
        ax.plot([p["tpot_p90_ms"] for p in front], [p["ttft_p90_ms"] for p in front], "-", color=c, lw=1.4,
                alpha=0.85, zorder=2)
        for p in pts:
            m = plots.CONFIG_MARKER[p["layout"]]
            if p["status"] == "hollow":
                ax.plot(p["tpot_p90_ms"], p["ttft_p90_ms"], m, ms=6, color=c, mfc="white", mec=c, mew=1.2,
                        ls="none", zorder=2)
                continue
            on = any(f is p for f in front)
            ax.plot(p["tpot_p90_ms"], p["ttft_p90_ms"], m, ms=7 if on else 6, color=c, mfc=c,
                    mec="0.15" if on else "white", mew=1.0, alpha=1 if on else 0.55, ls="none", zorder=3)
    ax.axvline(STRICT_TPOT_MS, color="0.5", lw=0.8, ls=":", zorder=1)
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
               for lay, m in plots.CONFIG_MARKER.items()]
    handles += [Line2D([], [], color="0.35", lw=1.4, label="Pareto front of filled points (per workload)"),
                Line2D([], [], marker="o", ls="none", color="0.35", mec="0.15", ms=7,
                       label="meets 26 ms TPOT SLO (dark edge = on the front)"),
                Line2D([], [], marker="o", ls="none", color="0.35", mfc="white", ms=7,
                       label="meets 97.2 ms SLO only"),
                Line2D([], [], color="0.5", lw=0.8, ls=":", label="26 ms TPOT")]
    fig.legend(handles=handles, frameon=False, fontsize=8, loc="outside lower center", ncol=3)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
    cb.set_label("workload: ρ (refit); ISL / OSL on ticks")
    cb.set_ticks([rho[i] for i in isls])
    cb.set_ticklabels([f"{i}/{S - i}" for i in isls], fontsize=6)
    cb.ax.minorticks_off()
    cb.outline.set_visible(False)
    ax.set_title(f"Latency at {rate:g} rps, every workload and config "
                 f"({n_drop} of {len(rows)} omitted: miss the 97.2 ms SLO, i.e. overloaded)", fontsize=10)
    plots.OUT = OUT
    plots.TAG = ""
    plots.save(fig, name)


def main():
    OUT.mkdir(exist_ok=True)
    rows = table()
    rate = rows[0]["rate"]
    analyze.write_csv(OUT / "fixed_rate.csv", rows)
    figure(rows, rate, f"latency_fixed_{rate:g}rps")
    for r in rows:
        extra = (f" att97 {r['attainment_97_pct']:5.1f} att26 {r['attainment_26_pct']:5.1f}"
                 f" p90 TTFT {r['ttft_p90_ms']:7.0f} TPOT {r['tpot_p90_ms']:5.1f}" if "tag" in r else "")
        print(f"{r['layout']:5s} ISL {r['isl']:4d} {r['status']:8s} (gp97 {r['goodput_97_rps']:5.2f}){extra}")
    counts = {s: sum(r["status"] == s for r in rows) for s in ("filled", "hollow", "dropped", "missing")}
    print(counts)


if __name__ == "__main__":
    main()
