"""Stage driver: calibrate | predict | smoke | core | refine | confirm | coloc | analyze.

    python experiments/04-workload-split-flash2/stage.py core          # detaches, logs raw/core.log
    python experiments/04-workload-split-flash2/stage.py core --fg     # foreground

Each GPU stage writes plans/<stage>_<layout>.json and runs one torchrun launch per
layout. run.py skips result files whose recorded config matches, so reruns resume.
"""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPLITS = ["1p3d", "2p2d", "3p1d"]
PY = os.environ.get("EXP_PY", str(ROOT / ".venv/bin/python"))
TORCHRUN = os.environ.get("EXP_TORCHRUN", str(ROOT / ".venv/bin/torchrun"))
# Transformers 4.51.3 overlay (HANDOFF §2); prepended to PYTHONPATH after ROOT
OVERLAY = os.environ.get("EXP_OVERLAY", "")
MASTER_PORT = os.environ.get("EXP_MASTER_PORT", "29620")
WL = HERE / "workloads.json"
REFIT = HERE / "workloads_refit.json"
DRY = False
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ROOT))  # constants.py etc. when run without PYTHONPATH
from model import BRACKET_TPOT_SLOS_MS, EXTRA_ISLS, EXTRA_PREFILL_LENS  # noqa: E402


def sig2(x):
    return float(f"{x:.2g}")


def env():
    e = dict(os.environ, OMP_NUM_THREADS="1", NCCL_NET="Socket",
             PYTHONPATH=":".join(p for p in (str(ROOT), OVERLAY) if p),
             NCCL_MAX_P2P_NCHANNELS="4", HF_HUB_OFFLINE="1", CUDA_HOME="/usr/local/cuda",
             TORCH_CUDA_ARCH_LIST="8.0",
             PATH=f"{Path(PY).parent}:/usr/local/cuda/bin:{os.environ.get('PATH', '')}")
    return e


def log(msg):
    if DRY:
        print(f"DRY {msg}", flush=True)
        return
    line = f"- {time.strftime('%H:%M', time.gmtime())} {msg}"
    print(line, flush=True)
    with (HERE / "PROGRESS.md").open("a") as f:
        f.write(line + "\n")


def workloads():
    return json.loads(WL.read_text())["workloads"]


def plan_seconds(plan):
    total = 120
    for e in plan["entries"]:
        osl = 2048 - int(Path(e["trace"]).stem.split("_i")[1])
        for r in e["rates"]:
            n = max(plan.get("min_n", 150), math.ceil(r * e.get("run_seconds", plan.get("run_seconds", 60))))
            total += n / r + osl * 0.03 + 30
    return total


def pending(plan):
    """Runs in this plan without a matching finished result, following run.py's ladder-stop rule."""
    sys.path.insert(0, str(HERE))
    from run import find_result
    import slo
    run_seconds, min_n = plan.get("run_seconds", 60), plan.get("min_n", 150)
    todo = []
    for e in plan["entries"]:
        isl = int(Path(e["trace"]).stem.split("_i")[1])
        seed = e.get("seed", plan.get("seed", 1234))
        for rate in sorted(e["rates"]):
            rs = e.get("run_seconds", run_seconds)
            n = max(min_n, math.ceil(rate * rs))
            tag = (f"{plan['layout']}_i{isl}_r{rate:g}" + (f"_s{seed}" if seed != 1234 else "")
                   + plan.get("suffix", ""))
            expect = dict(layout=plan["layout"], isl=isl, osl=2048 - isl, rate=rate, n_planned=n,
                          seed=seed, max_slots=plan.get("max_slots", 64), engine="flash2",
                          run_seconds=rs, prefill_batch=1, chunk_size=0,
                          fail_frac=plan.get("fail_frac", 0.10), **slo.slos(isl))
            _, _, prior = find_result(plan["stage"], tag, expect)
            if prior is None:
                todo.append(tag)
            elif plan.get("ladder_stop", True) and prior["summary"].get(
                    "attainment_ladder_planned_pct", prior["summary"]["attainment_planned_pct"]) < 90:
                break
    return todo


def launch(stage, layout, entries, plan_tag="", **extra):
    """plan_tag names the plan and log files only (run tags still use `suffix`)."""
    plan = dict(layout=layout, stage=stage, entries=entries, **extra)
    path = HERE / "plans" / f"{stage}_{layout}{extra.get('suffix', '')}{plan_tag}.json"
    if not DRY:
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(plan, indent=2) + "\n")
    todo = pending(plan)
    if DRY:
        print(f"DRY {stage}/{layout}: {len(todo)} to run {todo}", flush=True)
        return 0
    if not todo:
        log(f"{stage}/{layout}: all {sum(len(e['rates']) for e in entries)} runs already done, no launch")
        return 0
    budget = 1.5 * plan_seconds(plan) + 300
    log(f"{stage}/{layout} launch: {sum(len(e['rates']) for e in entries)} rates "
        f"({len(todo)}+ not yet done), "
        f"timeout {budget/60:.0f} min")
    cmd = [TORCHRUN, "--nproc_per_node=4", f"--master_port={MASTER_PORT}",
           str(HERE / "run.py"), "--plan", str(path)]
    out = (HERE / "raw" / f"{stage}_{layout}{extra.get('suffix', '')}{plan_tag}.log").open("a")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env(), stdout=out, stderr=subprocess.STDOUT)
    try:
        code = proc.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        proc.kill()
        code = "timeout"
        subprocess.run(["pkill", "-u", str(os.getuid()), "-f", f"{HERE.name}/run.py"])
        time.sleep(10)
    log(f"{stage}/{layout} exit {code}")
    return code


def entries_for(layout, isls=None, factors=None, pred=None):
    out = []
    for w in workloads():
        if isls is not None and w["isl"] not in isls:
            continue
        rates = w["rates"][layout] if factors is None else sorted(
            {sig2(f * w["predicted_rps"][layout]) for f in factors})
        out.append(dict(trace=str(HERE / w["trace"]), rates=rates))
    return out


def refine_plan(layout, factors_below, factors_above):
    sys.path.insert(0, str(HERE))
    import analyze
    table = analyze.goodput_table(analyze.load_runs(), json.loads(WL.read_text()))
    by = {w["isl"]: w for w in workloads()}
    entries = []
    for t in table:
        if t["layout"] != layout or t["goodput_kind"] == "~" or t["isl"] not in by:
            continue
        w = by[t["isl"]]
        factors = factors_below if t["goodput_kind"] == "<" else factors_above
        tested = set(float(x) for x in t["rates_tested"].split())
        rates = sorted({sig2(f * w["predicted_rps"][layout]) for f in factors} - tested)
        if rates:
            entries.append(dict(trace=str(HERE / w["trace"]), rates=rates, run_seconds=t["run_seconds"]))
    return entries


# Rate factors per bracketing round: below the lowest tested rate for "<" cells,
# above the highest for ">=" cells. Round 2 runs only for cells still unbracketed.
BRACKET_ROUNDS = [dict(below=[0.55, 0.8], above=[1.25, 1.5]),
                  dict(below=[0.3, 0.4], above=[1.75, 2.0])]


def bracket_plan(tpot_slo_ms, factors):
    """Per layout: entries with extra rates for cells unbracketed under a post-hoc TPOT SLO."""
    import analyze
    rows = analyze.load_runs(tpot_slo=tpot_slo_ms / 1e3)
    table = analyze.goodput_table(rows, json.loads(REFIT.read_text()))
    plans = {}
    for t in table:
        if t["goodput_kind"] == "~":
            continue
        tested = [float(x) for x in t["rates_tested"].split()]
        if t["goodput_kind"] == "<":
            rates = {sig2(f * min(tested)) for f in factors["below"]}
        else:
            rates = {sig2(f * max(tested)) for f in factors["above"]}
        rates = sorted(rates - set(tested))
        if rates:
            # same run length as the cell's counted runs, so the new runs count too
            plans.setdefault(t["layout"], []).append(
                dict(trace=str(HERE / f"traces/s2048_i{t['isl']}.jsonl"), rates=rates,
                     run_seconds=t["run_seconds"]))
    return plans


# 'long' stage: decode-bound cells whose 60 s runs never reach steady state (results.md, "Correction").
LONG_STAGE = "long"
LONG_RATES = dict(split=[0.8, 0.9, 1.0], coloc=[0.7, 0.8, 0.9])  # x sustainable / x 60 s goodput
# Later rounds, only for cells still unbracketed: x lowest (below) / highest (above) long rate tested.
LONG_ROUNDS = [dict(below=[0.7, 0.8], above=[1.1, 1.2]),
               dict(below=[0.55, 0.6], above=[1.35, 1.5]),
               dict(below=[0.4, 0.45], above=[1.75, 2.0])]
LONG_MAX_S = 300
# Every cell with OSL >= this gets long runs, even if the overload check above doesn't flag it
# (rates 0.8/0.9/1.0 x its 60 s goodput), so the whole decode-heavy side uses one run-length regime.
LONG_MIN_OSL = 450
LONG_RATES_FORCED = [0.8, 0.9, 1.0]
LONG_FORCED_MIN_S = 120  # every cell with OSL >= LONG_MIN_OSL runs at least 2x the original 60 s


def long_cells():
    """Decode-bound cells overstated by 60 s runs, with each cell's run length and starting rates.

    Also every cell with OSL >= LONG_MIN_OSL. Splits: top passing run's decode batch >= 85% of 64 slots and goodput > 1.03 x the full-batch
    sustainable rate nD*64/((OSL-1)*step). Colocated: request lifetime OSL*step > 25% of a 60 s run.
    Batch and step are taken over the second half of the arrival window, where decode is full; an
    average from 10 s on is dominated by the fill-up phase for long outputs and misses cells.
    Cells already recorded in plans/long_cells.json keep their recorded run length and rates, so
    changing the rule adds cells without re-planning (and rerunning) the ones already done.
    Run length: 5 x lifetime, and long enough that the prefill-side backlog (16 KV caches per
    prefill GPU) inflates goodput by <= 10%; rounded up to 30 s, clamped to [60, LONG_MAX_S].
    """
    import analyze
    rows = analyze.load_runs([d.name for d in (HERE / "raw").iterdir()
                              if d.is_dir() and not d.name.startswith(LONG_STAGE)])
    out = []
    # judged on the original <= 60 s runs only, so later long-length runs never change the selection
    for (lay, isl), runs in sorted(analyze.cells(rows, max_run_seconds=60).items()):
        g, kind = analyze.crossing([(r["rate"], r["attainment_pct"]) for r in runs])
        top = [r for r in runs if r["attainment_pct"] >= 90]
        if kind != "~" or not top:
            continue
        top = top[-1]
        osl = 2048 - isl
        step = top["decode_step_late_ms"] / 1e3
        life = osl * step
        forced = osl >= LONG_MIN_OSL
        if lay == "coloc":
            if life <= 0.25 * 60 and not forced:
                continue
            secs, rates = 5 * life, [sig2(f * g) for f in LONG_RATES["coloc"]]
            if life <= 0.25 * 60:
                rates = [sig2(f * g) for f in LONG_RATES_FORCED]
        else:
            n_p, n_d = {"1p3d": (1, 3), "2p2d": (2, 2), "3p1d": (3, 1)}[lay]
            sustain = n_d * 64 / ((osl - 1) * step)
            if top["decode_mean_batch_late"] >= 0.85 * 64 and g > 1.03 * sustain:
                secs = max(5 * life, n_p * 16 / (0.10 * sustain))
                rates = [sig2(f * sustain) for f in LONG_RATES["split"]]
            elif forced:
                secs = max(5 * life, n_p * 16 / (0.10 * g))
                rates = [sig2(f * g) for f in LONG_RATES_FORCED]
            else:
                continue
        floor = LONG_FORCED_MIN_S if forced else 60
        secs = int(min(LONG_MAX_S, max(floor, math.ceil(secs / 30) * 30)))
        out.append(dict(layout=lay, isl=isl, g60=g, run_seconds=secs, rates=sorted(set(rates))))
    path = HERE / "plans" / "long_cells.json"
    recorded = json.loads(path.read_text()) if path.exists() else []
    have = {(c["layout"], c["isl"]) for c in recorded}
    return recorded + [c for c in out if (c["layout"], c["isl"]) not in have]


def long_plan(cells, rnd=0):
    """Per layout: entries for the long stage. Round 0 = starting rates; round k >= 1 = only cells
    still unbracketed in their long runs, at LONG_ROUNDS[k-1] factors."""
    round2 = rnd > 0
    import analyze
    long_rows = analyze.load_runs([d.name for d in (HERE / "raw").iterdir()
                                   if d.is_dir() and d.name.startswith(LONG_STAGE)]) if round2 else []
    grouped = analyze.cells(long_rows) if round2 else {}
    plans = {}
    for c in cells:
        rates = c["rates"]
        if round2:
            runs = grouped.get((c["layout"], c["isl"]), [])
            if not runs:
                continue
            g, kind = analyze.crossing([(r["rate"], r["attainment_pct"]) for r in runs])
            if kind == "~":
                continue
            tested = [r["rate"] for r in runs]
            fac = LONG_ROUNDS[rnd - 1]
            f, base = (fac["below"], min(tested)) if kind == "<" else (fac["above"], max(tested))
            # never beyond 0.4x / 2x the starting rates, so reruns converge even if a cell won't bracket
            lo, hi = 0.4 * min(c["rates"]), 2.0 * max(c["rates"])
            rates = sorted({sig2(x * base) for x in f if lo <= x * base <= hi} - set(tested))
        if rates:
            plans.setdefault(c["layout"], []).append(
                dict(trace=str(HERE / f"traces/s2048_i{c['isl']}.jsonl"), rates=rates,
                     run_seconds=c["run_seconds"]))
    return plans


PARETO_STAGE = "pareto"
PARETO_LAYOUTS = ["1p3d", "2p2d", "3p1d", "coloc"]


def pareto_plan():
    """Runs that make latency_pareto exact: per workload, the common rate is the lowest goodput of
    the 4 configs (longest runs), at the recorded 97.2 ms SLO and at each BRACKET_TPOT_SLOS_MS. Every config whose lowest tested rate is above it
    gets one run there (rounded down to 0.01 rps), at the cell's run length. Recorded in
    plans/pareto_rates.json and reused, so later runs never move the targets."""
    path = HERE / "plans" / "pareto_rates.json"
    if path.exists():
        targets = json.loads(path.read_text())
    else:
        import analyze
        targets, seen = [], set()
        for slo_ms in [None, *BRACKET_TPOT_SLOS_MS]:  # recorded SLO (97.2 ms), then the re-scored ones
            rows = analyze.load_runs(tpot_slo=None if slo_ms is None else slo_ms / 1e3)
            grouped = analyze.cells(rows)
            table = {(t["layout"], t["isl"]): t
                     for t in analyze.goodput_table(rows, json.loads(WL.read_text()))}
            for isl in sorted({k[1] for k in table}):
                lays = [lay for lay in PARETO_LAYOUTS if (lay, isl) in table]
                rate = min(table[(lay, isl)]["goodput_rps"] for lay in lays)
                for lay in lays:
                    runs = grouped[(lay, isl)]
                    run_rate = math.floor(rate * 100) / 100
                    if rate < runs[0]["rate"] * 0.999 and (lay, isl, run_rate) not in seen:
                        seen.add((lay, isl, run_rate))
                        targets.append(dict(layout=lay, isl=isl, tpot_slo_ms=slo_ms or 97.2,
                                            common_rate=rate, rate=run_rate,
                                            run_seconds=runs[0]["run_seconds"]))
        if not DRY:
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(targets, indent=2) + "\n")
    plans = {}
    for t in targets:
        plans.setdefault(t["layout"], []).append(
            dict(trace=str(HERE / f"traces/s2048_i{t['isl']}.jsonl"), rates=[t["rate"]],
                 run_seconds=t["run_seconds"]))
    for lay in plans:  # one entry per (trace, run length) with all its rates
        merged = {}
        for e in plans[lay]:
            merged.setdefault((e["trace"], e["run_seconds"]), set()).update(e["rates"])
        plans[lay] = [dict(trace=tr, rates=sorted(r), run_seconds=rs) for (tr, rs), r in merged.items()]
    return plans


FIXED_STAGE = "fixed_rate"
FIXED_RATE = 5.0          # rps, the same for every workload and config
FIXED_RUN_MIN_FRAC = 0.9  # run a cell if its 97.2 ms goodput >= this x FIXED_RATE (borderline cells measured)


def fixed_rate_plan():
    """One run per (config, workload) at FIXED_RATE, at the cell's run length (its longest runs), unless
    the cell's 97.2 ms goodput is clearly below the rate (< FIXED_RUN_MIN_FRAC x): those are overloaded
    and dropped from the figure without a run. Cells recorded in plans/fixed_rate_cells.json and reused."""
    path = HERE / "plans" / "fixed_rate_cells.json"
    if path.exists():
        cells = json.loads(path.read_text())
    else:
        import analyze
        wl = json.loads(WL.read_text())
        rows = analyze.load_runs()
        g97 = {(t["layout"], t["isl"]): t for t in analyze.goodput_table(rows, wl)}
        g26 = {(t["layout"], t["isl"]): t
               for t in analyze.goodput_table(analyze.load_runs(tpot_slo=0.026), wl)}
        cells = [dict(layout=lay, isl=isl, rate=FIXED_RATE, run_seconds=t["run_seconds"],
                      goodput_97_rps=round(t["goodput_rps"], 3),
                      goodput_26_rps=round(g26[(lay, isl)]["goodput_rps"], 3),
                      run=t["goodput_rps"] >= FIXED_RUN_MIN_FRAC * FIXED_RATE)
                 for (lay, isl), t in sorted(g97.items(), key=lambda kv: (kv[0][1], kv[0][0]))]
        if not DRY:
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(cells, indent=2) + "\n")
    plans = {}
    for c in cells:
        if c["run"]:
            plans.setdefault(c["layout"], []).append(
                dict(trace=str(HERE / f"traces/s2048_i{c['isl']}.jsonl"), rates=[c["rate"]],
                     run_seconds=c["run_seconds"]))
    return cells, plans


# Experiment 4 'repro' stage (HANDOFF §3): ladders around 02's 26 ms crossings, stopped at 26 ms.
REPRO_CELLS = HERE / "plans" / "repro_cells.json"
REPRO_ORDER = ["1p3d", "2p2d", "coloc", "3p1d"]
REPRO_LADDER_TPOT_S = 0.026
REPRO_ROUND2 = dict(below=[0.6, 0.7], above=[1.35, 1.5])  # x g26_gqa


def repro_entries(cells):
    plans = {}
    for c in cells:
        plans.setdefault(c["layout"], []).append(dict(
            trace=str(HERE / f"traces/s2048_i{c['isl']}.jsonl"), rates=sorted(c["rates"]),
            run_seconds=c["run_seconds"]))
    return plans


def repro_round2():
    """Cells unbracketed at 26 ms after round 1, with their extra rates (written to plans/)."""
    import analyze
    rows = analyze.load_runs(["repro"], tpot_slo=REPRO_LADDER_TPOT_S)
    table = {(t["layout"], t["isl"]): t
             for t in analyze.goodput_table(rows, json.loads(REFIT.read_text()))}
    cells = []
    for c in json.loads(REPRO_CELLS.read_text())["cells"]:
        t = table.get((c["layout"], c["isl"]))
        if t is None:
            raise SystemExit(f"repro round 2: no round-1 result for {c['layout']}@{c['isl']}")
        if t["goodput_kind"] == "~":
            continue
        side = "below" if t["goodput_kind"] == "<" else "above"
        tested = {float(x) for x in t["rates_tested"].split()}
        rates = sorted({sig2(f * c["g26_gqa"]) for f in REPRO_ROUND2[side]} - tested)
        cells.append(dict(c, round1_kind=t["goodput_kind"], round1_rates=sorted(tested),
                          round1_attainments26=t["attainments"], side=side, rates=rates))
    return cells


def run_all():
    """Every stage in order. Each one skips results that already match, so a rerun only does new work."""
    refit = ["--workloads", str(REFIT)]
    steps = [["calibrate"], ["predict"], ["smoke"], ["core"], ["calibrate_extra"], ["refit"],
             ["edge"], ["extend"], ["coloc", *refit],
             # one refine step per §7 for unbracketed cells; extension cells get a second step
             ["refine"],  # grid cells, calibration-model factors (refine_plan only sees workloads.json ISLs)
             ["refine", "--name", "refine_edge", "--isls", *map(str, EXTRA_ISLS["edge"]), *refit],
             ["refine", "--name", "refine_extend", "--isls", *map(str, EXTRA_ISLS["extend"]),
              "--layouts", *SPLITS, "coloc", *refit],
             ["refine", "--name", "refine_extend2", "--isls", *map(str, EXTRA_ISLS["extend"]),
              "--layouts", *SPLITS, "coloc", "--below", "0.25", "0.3", "--above", "2.5", "3.0", *refit],
             ["confirm"], ["bracket"], ["long"], ["pareto"], ["analyze"], ["fixed_rate"]]
    for step in steps:
        log(f"all: stage.py {' '.join(step)}")
        subprocess.run([PY, __file__, *step, "--fg", *(["--dry"] if DRY else [])], cwd=ROOT, env=env(),
                       check=True)


def main():
    global WL, DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all", "calibrate", "predict", "smoke", "core", "calibrate_extra",
                                      "refit", "edge", "extend", "refine", "confirm", "coloc",
                                      "bracket", "long", "pareto", "fixed_rate", "analyze", "repro"])
    ap.add_argument("--round", type=int, default=1, choices=[1, 2], help="repro round")
    ap.add_argument("--fg", action="store_true", help="run in the foreground")
    ap.add_argument("--dry", action="store_true",
                    help="print what each stage would run; no GPU work, no files written "
                         "(predict/refit outputs on disk are assumed current)")
    ap.add_argument("--layouts", nargs="+", default=None)
    ap.add_argument("--suffix", default="", help="tag suffix for reruns, e.g. _v2")
    ap.add_argument("--name", default=None, help="stage directory name (default: stage)")
    ap.add_argument("--below", type=float, nargs="+", default=[0.4, 0.55])
    ap.add_argument("--above", type=float, nargs="+", default=[1.5, 1.75, 2.0])
    ap.add_argument("--isls", type=int, nargs="+", help="restrict to these workloads")
    ap.add_argument("--confirm-isls", type=int, nargs="+")
    ap.add_argument("--workloads", default=str(WL), help="workload/prediction file (e.g. workloads_refit.json)")
    args = ap.parse_args()
    WL = Path(args.workloads).resolve()
    DRY = args.dry
    if DRY:
        args.fg = True
    if args.stage in ("all", "smoke", "core", "edge", "extend", "refine", "confirm", "coloc", "calibrate",
                      "calibrate_extra", "bracket", "long", "pareto", "fixed_rate", "repro") and not args.fg:
        logf = HERE / "raw" / f"{args.name or args.stage}{'_round2' if args.round == 2 else ''}{args.suffix}.log"
        logf.parent.mkdir(exist_ok=True)
        cmd = [PY, __file__, *sys.argv[1:], "--fg"]
        subprocess.Popen(cmd, cwd=ROOT, env=env(), stdout=logf.open("a"), stderr=subprocess.STDOUT,
                         start_new_session=True)
        print(f"started {args.stage} in background; log {logf}")
        return
    name = args.name or args.stage
    if args.stage == "all":
        run_all()
    elif args.stage == "calibrate":
        if (HERE / "calibration.json").exists():
            print("calibration.json exists; not re-measuring (delete it to recalibrate)")
            return
        log("calibrate start")
        if DRY:
            return
        subprocess.run([PY, str(HERE / "calibrate.py")], cwd=ROOT, check=True,
                       env=dict(env(), CUDA_VISIBLE_DEVICES="0"))
        log("calibrate end")
    elif args.stage == "calibrate_extra":
        if (HERE / "calibration_extra.json").exists():
            print("calibration_extra.json exists; not re-measuring")
            return
        log(f"calibrate_extra start: prefill at {EXTRA_PREFILL_LENS}")
        if DRY:
            return
        subprocess.run([PY, str(HERE / "calibrate.py"), "--prefill-only", "--out",
                        str(HERE / "calibration_extra.json"), "--prefill-lens",
                        *map(str, EXTRA_PREFILL_LENS)], cwd=ROOT, check=True,
                       env=dict(env(), CUDA_VISIBLE_DEVICES="0"))
        log("calibrate_extra end")
    elif args.stage == "refit":
        if DRY:
            print("DRY refit: skipped (uses the refit outputs already on disk)")
            return
        subprocess.run([PY, str(HERE / "refit.py"), "--write"], cwd=HERE, check=True, env=env())
        WL = REFIT
        subprocess.run([PY, str(HERE / "make_traces.py"), *[str(w["isl"]) for w in workloads()]],
                       cwd=HERE, check=True, env=env())
    elif args.stage in ("edge", "extend"):
        WL = REFIT
        layouts = args.layouts or SPLITS
        log(f"{name} start: ISLs {EXTRA_ISLS[args.stage]} {layouts}")
        for lay in layouts:
            launch(name, lay, entries_for(lay, EXTRA_ISLS[args.stage]), suffix=args.suffix)
        log(f"{name} end")
    elif args.stage == "predict":
        if DRY:
            print("DRY predict: skipped (uses the predict outputs already on disk)")
            return
        subprocess.run([PY, str(HERE / "model.py")], cwd=HERE, check=True, env=env())
        subprocess.run([PY, str(HERE / "make_traces.py"), *[str(w["isl"]) for w in workloads()]],
                       cwd=HERE, check=True, env=env())
    elif args.stage == "smoke":
        w = min(workloads(), key=lambda w: abs(math.log(w["rho"])))
        p = w["predicted_rps"]["2p2d"]
        trace = str(HERE / w["trace"])
        log(f"smoke start: 2p2d ISL {w['isl']} pred {p:.2f} rps")
        launch(name, "2p2d", [dict(trace=trace, rates=[sig2(0.5 * p), sig2(2 * p), sig2(2.5 * p)]),
                              dict(trace=trace, rates=[sig2(0.5 * p)], seed=2345)],
               run_seconds=30, min_n=0, suffix=args.suffix)
        log("smoke end")
    elif args.stage in ("core", "coloc"):
        layouts = args.layouts or (SPLITS if args.stage == "core" else ["coloc"])
        log(f"{name} start: {layouts}")
        for lay in layouts:
            launch(name, lay, entries_for(lay, args.isls), suffix=args.suffix)
        log(f"{name} end")
    elif args.stage == "refine":
        layouts = args.layouts or SPLITS
        log(f"{name} start: {layouts} below×{args.below} above×{args.above}")
        for lay in layouts:
            entries = refine_plan(lay, args.below, args.above)
            if args.isls:
                entries = [e for e in entries if any(e["trace"].endswith(f"_i{i}.jsonl") for i in args.isls)]
            if entries:
                launch(name, lay, entries, suffix=args.suffix)
            else:
                log(f"{name}/{lay}: nothing to refine")
        log(f"{name} end")
    elif args.stage == "confirm":
        sys.path.insert(0, str(HERE))
        import analyze
        # Peak and rates come from the core sweep only, so later stages never change this plan.
        table = [t for t in analyze.goodput_table(
            analyze.load_runs(["core"]), json.loads(WL.read_text()))
            if t["layout"] == "2p2d"]
        if args.confirm_isls:
            isls = args.confirm_isls
        else:
            table.sort(key=lambda t: t["isl"])
            peak = max(range(len(table)), key=lambda i: table[i]["eta"] or 0)
            isls = [t["isl"] for t in table[max(peak - 1, 0):peak + 2]]
        entries = []
        for t in table:
            if t["isl"] not in isls:
                continue
            rates = [r for r in (t["last_pass_rate"], t["first_fail_rate"]) if r is not None]
            for seed in (2345, 3456):
                entries.append(dict(trace=str(HERE / f"traces/s2048_i{t['isl']}.jsonl"),
                                    rates=rates, seed=seed))
        log(f"{name} start: 2p2d ISLs {isls}")
        launch(name, "2p2d", entries, run_seconds=120, ladder_stop=False, suffix=args.suffix)
        log(f"{name} end")
    elif args.stage == "bracket":
        # Rounds are re-planned from the data, so a rerun only adds what is still missing.
        for slo_ms in BRACKET_TPOT_SLOS_MS:
            tag = f"bracket{slo_ms:g}"
            for i, factors in enumerate(BRACKET_ROUNDS, 1):
                plans = bracket_plan(slo_ms, factors)
                log(f"{tag} round {i} (TPOT {slo_ms:g} ms): "
                    + (", ".join(f"{lay} {len(e)} cells" for lay, e in plans.items()) or "all bracketed"))
                for lay, entries in plans.items():
                    launch(tag, lay, entries, suffix=args.suffix)
                if not plans or DRY:
                    break
        if not DRY:
            subprocess.run([PY, str(HERE / "analyze.py"), "--no-plots", "--tpot-slo-ms", str(slo_ms),
                            "--out-dir", str(HERE / "tpot_rescore" / f"tpot{slo_ms:g}")],
                           cwd=HERE, check=True, env=env(), stdout=subprocess.DEVNULL)
    elif args.stage == "long":
        cells = long_cells()
        (HERE / "plans").mkdir(exist_ok=True)
        if not DRY:
            (HERE / "plans" / "long_cells.json").write_text(json.dumps(cells, indent=2) + "\n")
        log(f"long: {len(cells)} cells: " + ", ".join(f"{c['layout']}@{c['isl']}({c['run_seconds']}s)"
                                                       for c in cells))
        for rnd in range(len(LONG_ROUNDS) + 1):
            plans = long_plan(cells, rnd)
            log(f"long round {rnd + 1}: " + (", ".join(f"{lay} {len(e)} cells" for lay, e in plans.items())
                                               or "all bracketed"))
            for lay, entries in plans.items():
                launch(LONG_STAGE, lay, entries, suffix=args.suffix)
            if DRY or (rnd > 0 and not plans):
                break
    elif args.stage == "pareto":
        plans = pareto_plan()
        log(f"pareto: {sum(len(e) for e in plans.values())} runs at common rates: "
            + ", ".join(f"{lay} {len(e)}" for lay, e in plans.items()))
        for lay, entries in plans.items():
            launch(PARETO_STAGE, lay, entries, suffix=args.suffix, ladder_stop=False)
    elif args.stage == "fixed_rate":
        cells, plans = fixed_rate_plan()
        log(f"fixed_rate: {FIXED_RATE:g} rps, {sum(len(e) for e in plans.values())} runs "
            f"({sum(not c['run'] for c in cells)} cells skipped: 97.2 ms goodput < "
            f"{FIXED_RUN_MIN_FRAC * FIXED_RATE:g} rps): " + ", ".join(f"{lay} {len(e)}" for lay, e in plans.items()))
        for lay in ["coloc", *SPLITS]:
            if lay in plans:
                launch(FIXED_STAGE, lay, plans[lay], suffix=args.suffix, ladder_stop=False)
        if not DRY:
            subprocess.run([PY, str(HERE / "fixed_rate.py")], cwd=HERE, check=True, env=env())
    elif args.stage == "repro":
        layouts = args.layouts or REPRO_ORDER
        if args.round == 1:
            plans = repro_entries(json.loads(REPRO_CELLS.read_text())["cells"])
        else:
            cells = repro_round2()
            if not DRY:
                (HERE / "plans" / "repro_round2.json").write_text(json.dumps(dict(
                    factors=REPRO_ROUND2, tpot_slo_s=REPRO_LADDER_TPOT_S, cells=cells), indent=2) + "\n")
            plans = repro_entries([c for c in cells if c["rates"]])
            log(f"repro round 2: {len(cells)} unbracketed cells at 26 ms: " + (", ".join(
                f"{c['layout']}@{c['isl']}({c['round1_kind']} -> {c['rates']})" for c in cells) or "none"))
        if DRY:
            n = sum(len(v) for v in plans.values())
            longer = sum(e["run_seconds"] > 60 for v in plans.values() for e in v)
            print(f"DRY repro round {args.round}: {n} entries, {longer} longer than 60 s")
        log(f"{name} round {args.round} start")
        codes = {}
        for lay in layouts:
            if lay in plans:
                codes[lay] = launch(name, lay, plans[lay], ladder_stop=True,
                                    ladder_tpot_slo_s=REPRO_LADDER_TPOT_S,
                                    suffix=args.suffix, plan_tag="_round2" if args.round == 2 else "")
        log(f"{name} round {args.round} end: exit codes {codes}")
    elif args.stage == "analyze":
        if DRY:
            print("DRY analyze: skipped (uses the analyze outputs already on disk)")
            return
        subprocess.run([PY, str(HERE / "analyze.py")], cwd=HERE, check=True, env=env())


if __name__ == "__main__":
    main()
