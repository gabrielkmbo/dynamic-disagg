"""Stage driver: calibrate | predict | smoke | core | refine | confirm | coloc | analyze.

    python experiments/02-workload-split/stage.py core          # detaches, logs raw/core.log
    python experiments/02-workload-split/stage.py core --fg     # foreground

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
PY = str(ROOT / ".venv/bin/python")
WL = HERE / "workloads.json"
REFIT = HERE / "workloads_refit.json"
DRY = False
sys.path.insert(0, str(HERE))
from model import BRACKET_TPOT_SLOS_MS, EXTRA_ISLS, EXTRA_PREFILL_LENS  # noqa: E402


def sig2(x):
    return float(f"{x:.2g}")


def env():
    e = dict(os.environ, OMP_NUM_THREADS="1", NCCL_NET="Socket", PYTHONPATH=str(ROOT),
             NCCL_MAX_P2P_NCHANNELS="1")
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
            n = max(plan.get("min_n", 150), math.ceil(r * plan.get("run_seconds", 60)))
            total += n / r + osl * 0.03 + 30
    return total


def pending(plan):
    """Runs in this plan without a matching finished result, following run.py's ladder-stop rule."""
    sys.path.insert(0, str(HERE))
    from run import matching
    import slo
    run_seconds, min_n = plan.get("run_seconds", 60), plan.get("min_n", 150)
    todo = []
    for e in plan["entries"]:
        isl = int(Path(e["trace"]).stem.split("_i")[1])
        seed = e.get("seed", plan.get("seed", 1234))
        for rate in sorted(e["rates"]):
            n = max(min_n, math.ceil(rate * run_seconds))
            tag = (f"{plan['layout']}_i{isl}_r{rate:g}" + (f"_s{seed}" if seed != 1234 else "")
                   + plan.get("suffix", ""))
            expect = dict(layout=plan["layout"], isl=isl, osl=2048 - isl, rate=rate, n_planned=n,
                          seed=seed, max_slots=plan.get("max_slots", 64), engine="gqa",
                          run_seconds=run_seconds, prefill_batch=1, chunk_size=0,
                          fail_frac=plan.get("fail_frac", 0.10), **slo.slos(isl))
            prior = matching(HERE / "raw" / plan["stage"] / f"{tag}.jsonl", expect)
            if prior is None:
                todo.append(tag)
            elif plan.get("ladder_stop", True) and prior["summary"]["attainment_planned_pct"] < 90:
                break
    return todo


def launch(stage, layout, entries, **extra):
    plan = dict(layout=layout, stage=stage, entries=entries, **extra)
    path = HERE / "plans" / f"{stage}_{layout}{extra.get('suffix', '')}.json"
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
    cmd = [str(ROOT / ".venv/bin/torchrun"), "--nproc_per_node=4", "--master_port=29620",
           str(HERE / "run.py"), "--plan", str(path)]
    out = (HERE / "raw" / f"{stage}_{layout}{extra.get('suffix', '')}.log").open("a")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env(), stdout=out, stderr=subprocess.STDOUT)
    try:
        code = proc.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        proc.kill()
        code = "timeout"
        subprocess.run(["pkill", "-f", "02-workload-split/run.py"])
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
            entries.append(dict(trace=str(HERE / w["trace"]), rates=rates))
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
            plans.setdefault(t["layout"], []).append(
                dict(trace=str(HERE / f"traces/s2048_i{t['isl']}.jsonl"), rates=rates))
    return plans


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
             ["confirm"], ["bracket"], ["analyze"]]
    for step in steps:
        log(f"all: stage.py {' '.join(step)}")
        subprocess.run([PY, __file__, *step, "--fg", *(["--dry"] if DRY else [])], cwd=ROOT, env=env(),
                       check=True)


def main():
    global WL, DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all", "calibrate", "predict", "smoke", "core", "calibrate_extra",
                                      "refit", "edge", "extend", "refine", "confirm", "coloc",
                                      "bracket", "analyze"])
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
                      "calibrate_extra", "bracket") and not args.fg:
        logf = HERE / "raw" / f"{args.name or args.stage}{args.suffix}.log"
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
    elif args.stage == "analyze":
        if DRY:
            print("DRY analyze: skipped (uses the analyze outputs already on disk)")
            return
        subprocess.run([PY, str(HERE / "analyze.py")], cwd=HERE, check=True, env=env())


if __name__ == "__main__":
    main()
