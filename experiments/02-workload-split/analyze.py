"""Compact tables and figures for experiment 2 from raw/<stage>/*.jsonl."""

import argparse
import csv
import json
import math
from pathlib import Path

import mfu_mbu

HERE = Path(__file__).resolve().parent
SPLITS = {"1p3d": (1, 3), "2p2d": (2, 2), "3p1d": (3, 1)}
LAYOUTS = ["1p3d", "2p2d", "3p1d", "coloc"]
COLORS = {"coloc": "#264653", "1p3d": "#2a9d8f", "2p2d": "#e9a33b", "3p1d": "#c75c48"}
LABELS = {"coloc": "4 colocated", "1p3d": "1P / 3D", "2p2d": "2P / 2D", "3p1d": "3P / 1D"}
S = 2048
# Not part of any goodput cell: smoke (gate runs) and fixed_rate (one-rate latency view, fixed_rate.py).
EXCLUDED_STAGES = ("smoke", "fixed_rate")


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def window_util(util, t0, t1):
    """Busy fractions and mean decode batch inside [t0, t1] from per-second bins."""
    if t1 <= t0:
        return {}
    out = {"prefill": [], "decode": [], "batch": [], "occupancy": [], "step": []}
    for u in util:
        p = d = b = n = 0.0
        for k, (bp, bd, bb, bn) in u["bins"].items():
            if t0 <= int(k) < t1:
                p, d, b, n = p + bp, d + bd, b + bb, n + bn
        span = t1 - t0
        if u["role"] in ("prefill", "mixed"):
            out["prefill"].append(p / span)
        if u["role"] in ("decode", "mixed"):
            out["decode"].append(d / span)
            out["batch"].append(b / d if d else 0.0)
            out["occupancy"].append(b / span)
            if n:
                out["step"].append(d / n)
    return {k: sum(v) / len(v) if v else float("nan") for k, v in out.items()}


def load_runs(stages=None, tpot_slo=None):
    """tpot_slo (seconds) re-scores every run under that TPOT SLO instead of the recorded one."""
    rows = []
    for path in sorted((HERE / "raw").glob("*/*.jsonl")):
        if stages and path.parent.name not in stages:
            continue
        with path.open() as f:
            header = json.loads(next(f))
            records = [json.loads(line) for line in f]
        c, s = header["config"], header["summary"]
        n = c["n_planned"]
        complete = [r for r in records if len(r["tokens"]) == r["output_len"] and r["done_t"] > 0]
        ttft_ok = [r["ttft"] <= c["ttft_slo_s"] for r in complete]
        if tpot_slo is not None:
            c = dict(c, tpot_slo_s=tpot_slo)
        tpot_ok = [r["tpot"] <= c["tpot_slo_s"] for r in complete]
        ok = sum(a and b for a, b in zip(ttft_ok, tpot_ok))
        first_gaps = [r["token_times"][1] - r["token_times"][0] for r in complete]
        later = [(r["token_times"][-1] - r["token_times"][1]) / (r["output_len"] - 2)
                 for r in complete if r["output_len"] > 2]
        t0 = c["t0"]
        last_arrival = max((r["arrival_t"] for r in records), default=t0)
        # Skip the first 10 s ramp (decode fills up) for steady-state utilization.
        util = window_util(c["utilization"], min(t0 + 10, last_arrival - 1), last_arrival)
        util_all = window_util(c["utilization"], t0, last_arrival)
        # second half of the arrival window: decode is full here even when the batch fills slowly
        util_late = window_util(c["utilization"], t0 + (last_arrival - t0) / 2, last_arrival)
        # analytic MFU/MBU per pool over the same steady-state window (mfu_mbu.py)
        mfu = mfu_mbu.run_columns(c, records, min(t0 + 10, last_arrival - 1), last_arrival)
        base = c["tag"].split("_v")[0]
        rows.append(dict(
            tag=c["tag"], stage=c["stage"], layout=c["layout"], cell=base,
            version=int(c["tag"].split("_v")[1]) if "_v" in c["tag"] else 1,
            engine=c["engine"], chunk_size=c["chunk_size"], prefill_batch=c["prefill_batch"],
            max_slots=c["max_slots"], max_p2p_channels=int(c["nccl_max_p2p_nchannels"]),
            source_sha256=c["source_sha256"], model_revision=c["model_revision"],
            trace=Path(c["trace"]).stem, isl=c["isl"], osl=c["osl"], topology=c["layout"],
            seed=c["seed"], rate=c["rate"], run_seconds=c.get("run_seconds", 60), n=n,
            n_dispatched=c["n_dispatched"],
            completed=len(complete), early_stopped=c["early_stopped"],
            attainment_pct=100 * ok / n,
            attainment_dispatched_pct=100 * ok / max(c["n_dispatched"], 1),
            ttft_pass_pct=100 * sum(ttft_ok) / n, tpot_pass_pct=100 * sum(tpot_ok) / n,
            tpot_pass_of_ttft_pass_pct=100 * ok / max(sum(ttft_ok), 1),
            ttft_slo_ms=c["ttft_slo_s"] * 1e3, tpot_slo_ms=c["tpot_slo_s"] * 1e3,
            ttft_p50_ms=pct([r["ttft"] for r in complete], 0.5) * 1e3,
            ttft_p90_ms=pct([r["ttft"] for r in complete], 0.9) * 1e3,
            tpot_p50_ms=pct([r["tpot"] for r in complete], 0.5) * 1e3,
            tpot_p90_ms=pct([r["tpot"] for r in complete], 0.9) * 1e3,
            first_gap_p90_ms=pct(first_gaps, 0.9) * 1e3,
            after_second_tpot_p90_ms=pct(later, 0.9) * 1e3,
            max_gap_p90_ms=pct([r["max_gap"] for r in complete], 0.9) * 1e3,
            prefill_queue_mean_ms=sum(r["prefill_start_t"] - r["arrival_t"] for r in complete)
            * 1e3 / max(len(complete), 1),
            prefill_mean_ms=sum(r["prefill_end_t"] - r["prefill_start_t"] for r in complete)
            * 1e3 / max(len(complete), 1),
            transfer_mean_ms=s.get("mean_transfer_s", 0) * 1e3,
            prefill_busy_frac=util.get("prefill"), decode_busy_frac=util.get("decode"),
            decode_mean_batch=util.get("batch"), decode_occupancy=util.get("occupancy"),
            decode_step_ms=util.get("step", float("nan")) * 1e3,
            decode_mean_batch_late=util_late.get("batch"),
            decode_step_late_ms=util_late.get("step", float("nan")) * 1e3,
            prefill_busy_frac_all=util_all.get("prefill"),
            decode_mean_batch_all=util_all.get("batch"),
            prefill_busy_s=sum(u["prefill_s"] for u in c["utilization"]),
            decode_busy_s=sum(u["decode_s"] for u in c["utilization"]),
            decode_steps=sum(u["steps"] for u in c["utilization"]),
            wall_s=s.get("wall_s"), arrival_span_s=last_arrival - t0,
            **mfu,
        ))
    return rows


def crossing(points):
    """90% crossing between the last pass below the first failure and that failure."""
    points = sorted(points)
    if not points:
        return None, "missing"
    fails = [(x, y) for x, y in points if y < 90]
    if not fails:
        return points[-1][0], ">="
    x1, y1 = fails[0]
    below = [(x, y) for x, y in points if x < x1 and y >= 90]
    if not below:
        return x1, "<"
    x0, y0 = below[-1]
    return x0 + (y0 - 90) * (x1 - x0) / (y0 - y1), "~"


def cells(rows, seed=1234, max_run_seconds=None):
    """Latest version of each (layout, isl, rate) at one seed (smoke and fixed_rate excluded), grouped by (layout, isl).

    Within a cell only its longest runs count: the 'long' reruns (and any later runs at that length)
    supersede the 60 s runs, which never reach steady state for decode-bound cells.
    max_run_seconds restricts to runs no longer than that (e.g. 60 for the original values).
    """
    longest = {}
    for r in rows:
        if r["seed"] == seed and r["stage"] not in EXCLUDED_STAGES and (max_run_seconds is None
                                                             or r["run_seconds"] <= max_run_seconds):
            k = (r["layout"], r["isl"])
            longest[k] = max(longest.get(k, 0), r["run_seconds"])
    latest = {}
    for r in rows:
        if r["seed"] != seed or r["stage"] in EXCLUDED_STAGES:
            continue
        if r["run_seconds"] != longest.get((r["layout"], r["isl"])):
            continue
        key = (r["layout"], r["isl"], r["rate"])
        if key not in latest or r["version"] > latest[key]["version"]:
            latest[key] = r
    out = {}
    for (lay, isl, _), r in latest.items():
        out.setdefault((lay, isl), []).append(r)
    return {k: sorted(v, key=lambda r: r["rate"]) for k, v in out.items()}


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0])
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def fail_cause(run):
    """What fails at a cell's first failing rate: % of planned requests failing TTFT / TPOT."""
    if run is None:
        return dict(fail_ttft_pct=None, fail_tpot_pct=None, fail_cause=None)
    done = 100 * run["completed"] / run["n"]
    ttft, tpot = done - run["ttft_pass_pct"], done - run["tpot_pass_pct"]
    return dict(fail_ttft_pct=ttft, fail_tpot_pct=tpot, fail_cause="TTFT" if ttft >= tpot else "TPOT")


def model_for(workloads):
    from model import Model, load_calibration
    return Model(load_calibration(), workloads["u_p"],
                 workloads["decode_eff"])


def goodput_table(rows, workloads, seed=1234, max_run_seconds=None):
    """Predictions come from the model with this file's U_P / decode_eff, for any ISL."""
    m = model_for(workloads)
    table = []
    grouped = cells(rows, seed, max_run_seconds)
    for (lay, isl), runs in sorted(grouped.items()):
        w = m.workload(isl)
        g, kind = crossing([(r["rate"], r["attainment_pct"]) for r in runs])
        pred = w["predicted_rps"][lay] if w else float("nan")
        fung = w["fungible_rps"] if w else float("nan")
        passing = [r for r in runs if r["attainment_pct"] >= 90]
        top = passing[-1] if passing else None
        table.append(dict(
            layout=lay, isl=isl, osl=S - isl, run_seconds=runs[0]["run_seconds"],
            rho=w["rho"] if w else float("nan"),
            goodput_rps=g, goodput_kind=kind,
            goodput_label=f"{'' if kind == '~' else kind + ' '}{g:.2f}",
            goodput_tok_s=g * S if g is not None else None, predicted_rps=pred,
            fungible_rps=fung, eta=g / fung if g is not None else None,
            measured_over_predicted=g / pred if g is not None else None,
            rates_tested=" ".join(f"{r['rate']:g}" for r in runs),
            attainments=" ".join(f"{r['attainment_pct']:.1f}" for r in runs),
            last_pass_rate=top["rate"] if top else None,
            first_fail_rate=next((r["rate"] for r in runs if r["attainment_pct"] < 90), None),
            **fail_cause(next((r for r in runs if r["attainment_pct"] < 90), None)),
            top_pass_prefill_busy=top["prefill_busy_frac"] if top else None,
            top_pass_decode_batch=top["decode_mean_batch"] if top else None,
            top_pass_decode_busy=top["decode_busy_frac"] if top else None,
            top_pass_stage=top["stage"] if top else None, top_pass_tag=top["tag"] if top else None,
            **{f"top_pass_{m}_{p}": top.get(f"{m}_{p}") if top else None
               for p in mfu_mbu.POOLS for m in ("mfu", "mbu")},
        ))
    best = {}
    for t in table:
        if t["layout"] in SPLITS and t["goodput_rps"] is not None:
            best[t["isl"]] = max(best.get(t["isl"], 0), t["goodput_rps"])
    for t in table:
        t["eta_best"] = t["goodput_rps"] / best[t["isl"]] if best.get(t["isl"]) else None
    return table


def half_width(xs, ys, frac=0.8):
    """(left, right) distance in log10(x) from the peak to where y falls to frac·peak; nan if not reached."""
    lx = [math.log10(x) for x in xs]
    i = max(range(len(ys)), key=lambda k: ys[k])
    lim, sides = ys[i] * frac, []
    for step in (-1, 1):
        k = i
        while 0 <= k + step < len(ys) and ys[k + step] > lim:
            k += step
        j = k + step
        sides.append(abs(lx[k] + (ys[k] - lim) * (lx[j] - lx[k]) / (ys[k] - ys[j]) - lx[i])
                     if 0 <= j < len(ys) else float("nan"))
    return tuple(sides)


def tent(rho, n_p, n_d):
    return min(n_p / rho, n_d) * (1 + rho) / 4


def peaks(table, xkey, ekey):
    out = []
    for lay, (n_p, n_d) in SPLITS.items():
        pts = sorted((t for t in table if t["layout"] == lay and t[ekey] is not None), key=lambda t: t[xkey])
        xs, ys = [t[xkey] for t in pts], [t[ekey] for t in pts]
        i = max(range(len(ys)), key=lambda k: ys[k])
        second = sorted(ys)[-2]
        hl, hr = half_width(xs, ys)
        grid = [10 ** (k / 400) for k in range(-600, 601)]
        tl, tr = half_width(grid, [tent(g, n_p, n_d) for g in grid])
        out.append(dict(layout=lay, rho_star=n_p / n_d, peak_isl=pts[i]["isl"], peak_rho=xs[i],
                        peak_eta=ys[i], runner_up_eta=second,
                        ambiguous=second >= 0.95 * ys[i], log10_peak_offset=math.log10(xs[i] / (n_p / n_d)),
                        hw80_left_log10=hl, hw80_right_log10=hr, tent_hw80_left_log10=tl,
                        tent_hw80_right_log10=tr,
                        x=xkey, eta=ekey))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--tpot-slo-ms", type=float, default=None,
                    help="post-hoc: re-score every run under this TPOT SLO (TTFT unchanged)")
    ap.add_argument("--out-dir", default=None, help="where CSVs and figures go (default: this folder)")
    args = ap.parse_args()
    out = Path(args.out_dir).resolve() if args.out_dir else HERE
    out.mkdir(exist_ok=True)
    rows = load_runs(tpot_slo=None if args.tpot_slo_ms is None else args.tpot_slo_ms / 1e3)
    workloads = json.loads((HERE / "workloads.json").read_text())
    write_csv(out / "serving.csv", rows)
    table = goodput_table(rows, workloads)
    refit_path = HERE / "workloads_refit.json"
    xkey = "rho"
    if refit_path.exists():
        refit = goodput_table(rows, json.loads(refit_path.read_text()))
        for t, r in zip(table, refit):
            assert (t["layout"], t["isl"]) == (r["layout"], r["isl"])
            t.update(rho_refit=r["rho"], predicted_refit_rps=r["predicted_rps"],
                     fungible_refit_rps=r["fungible_rps"], eta_refit=r["eta"],
                     measured_over_predicted_refit=r["measured_over_predicted"])
        xkey = "rho_refit"
    short = {(t["layout"], t["isl"]): t for t in goodput_table(rows, workloads, max_run_seconds=60)}
    for t in table:
        s60 = short.get((t["layout"], t["isl"]))
        t.update(goodput_60s_rps=s60["goodput_rps"] if s60 else None,
                 goodput_60s_kind=s60["goodput_kind"] if s60 else None)
    write_csv(out / "goodput.csv", table)
    pk = peaks(table, xkey, "eta_refit" if xkey == "rho_refit" else "eta")
    if xkey == "rho_refit":
        pk += peaks(table, "rho", "eta")
    write_csv(out / "peaks.csv", pk)
    write_csv(out / "mfu_mbu.csv", mfu_mbu.cell_rows(table, rows))
    for p in pk:
        print(f"peak {p['layout']} [{p['x']}] rho*={p['rho_star']:.2f} peak ISL {p['peak_isl']} rho {p['peak_rho']:.2f}"
              f" eta {p['peak_eta']:.2f} (2nd {p['runner_up_eta']:.2f}{' AMBIG' if p['ambiguous'] else ''})"
              f" HW80 L/R {p['hw80_left_log10']:.2f}/{p['hw80_right_log10']:.2f}"
              f" tent {p['tent_hw80_left_log10']:.2f}/{p['tent_hw80_right_log10']:.2f}")
    for t in table:
        print(f"{t['layout']:5s} ISL {t['isl']:4d} rho {t['rho']:5.2f} goodput {t['goodput_label']:>8s}"
              f" pred {t['predicted_rps']:5.2f} eta {t['eta'] or 0:4.2f}  [{t['rates_tested']}]"
              f" -> [{t['attainments']}]")
    if not args.no_plots:
        import plots
        plots.OUT = out
        plots.TAG = "" if args.tpot_slo_ms is None else f"TPOT SLO {args.tpot_slo_ms:g} ms (re-scored)"
        plots.make_all(rows, table, workloads, xkey)


if __name__ == "__main__":
    main()
