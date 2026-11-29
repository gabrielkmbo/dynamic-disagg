"""Stage driver for experiment 5: cv | smoke | analyze.

    python experiments/05-burstiness/stage.py cv          # detaches, logs raw/cv.log
    python experiments/05-burstiness/stage.py cv --dry    # list the runs, no GPU
    python experiments/05-burstiness/stage.py smoke       # gate: 2P2D, B, CV 4, first 60 s

One torchrun launch per layout covers all three workloads. run.py skips results whose recorded
config matches, so a rerun resumes. Launch order 1P3D, 2P2D, coloc, 3P1D.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = os.environ.get("EXP_PY", str(ROOT / ".venv/bin/python"))
TORCHRUN = os.environ.get("EXP_TORCHRUN", str(ROOT / ".venv/bin/torchrun"))
OVERLAY = os.environ.get("EXP_OVERLAY", "")  # Transformers 4.51.3 overlay
MASTER_PORT = os.environ.get("EXP_MASTER_PORT", "29620")
ORDER = ["1p3d", "2p2d", "coloc", "3p1d"]
CVS = [0.5, 1, 2, 4, 8]
DRY = False
sys.path[:0] = [str(HERE), str(ROOT)]
from make_traces import WORKLOADS  # noqa: E402


def env():
    return dict(os.environ, OMP_NUM_THREADS="1", NCCL_NET="Socket",
                PYTHONPATH=":".join(p for p in (str(ROOT), OVERLAY) if p),
                NCCL_MAX_P2P_NCHANNELS="4", HF_HUB_OFFLINE="1", CUDA_HOME="/usr/local/cuda",
                TORCH_CUDA_ARCH_LIST="8.0",
                PATH=f"{Path(PY).parent}:/usr/local/cuda/bin:{os.environ.get('PATH', '')}")


def log(msg):
    if DRY:
        print(f"DRY {msg}", flush=True)
        return
    line = f"- {time.strftime('%H:%M', time.gmtime())} {msg}"
    print(line, flush=True)
    with (HERE / "PROGRESS.md").open("a") as f:
        f.write(line + "\n")


def entry(name, cvs=CVS):
    isl, osl, rate, dur = WORKLOADS[name]
    return dict(workload=name, rate=rate, duration_s=dur, cvs=cvs,
                traces={f"{cv:g}": str(HERE / "traces" / f"{name}_cv{cv:g}.jsonl") for cv in cvs})


def plan_seconds(plan):
    total = 180
    for e in plan["entries"]:
        osl = WORKLOADS[e["workload"]][1]
        dur = plan.get("cut_s") or e["duration_s"]
        total += len(e["cvs"]) * (dur + osl * 0.03 + 30)
    return total


def pending(plan):
    """Runs without a matching finished result (an unstable CV 1 result skips the rest of its entry)."""
    from run import entry_traces, find_result, is_unstable, ordered, run_config
    todo = []
    for e in plan["entries"]:
        traces = entry_traces(e, plan.get("cut_s"))
        for cv in ordered(e["cvs"]):
            tag, expect = run_config(plan, e, cv, traces[cv])
            _, _, prior = find_result(plan["stage"], tag, expect)
            if prior is None:
                todo.append(tag)
            elif cv == 1 and plan.get("instability_rule", True) and is_unstable(prior["summary"]["stability"]):
                break
    return todo


def launch(stage, layout, entries, **extra):
    plan = dict(layout=layout, stage=stage, entries=entries, fail_frac=None, **extra)
    name = f"{stage}_{layout}{extra.get('suffix', '')}"
    path = HERE / "plans" / f"{name}.json"
    if not DRY:
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(plan, indent=2) + "\n")
    todo = pending(plan)
    n_all = sum(len(e["cvs"]) for e in entries)
    if DRY:
        print(f"DRY {stage}/{layout}: {len(todo)} of {n_all} to run {todo}", flush=True)
        return 0, len(todo)
    if not todo:
        log(f"{stage}/{layout}: all {n_all} runs already done, no launch")
        return 0, 0
    budget = 1.5 * plan_seconds(plan) + 600
    log(f"{stage}/{layout} launch: {n_all} runs ({len(todo)} not yet done), timeout {budget/60:.0f} min")
    cmd = [TORCHRUN, "--nproc_per_node=4", f"--master_port={MASTER_PORT}", str(HERE / "run.py"), "--plan", str(path)]
    out = (HERE / "raw" / f"{name}.log").open("a")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env(), stdout=out, stderr=subprocess.STDOUT)
    try:
        code = proc.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        proc.kill()
        code = "timeout"
        subprocess.run(["pkill", "-u", str(os.getuid()), "-f", f"{HERE.name}/run.py"])
        time.sleep(10)
    log(f"{stage}/{layout} exit {code}")
    return code, len(todo)


def gpus_busy():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return out


def wait_for_gpus():
    while not DRY and (busy := gpus_busy()):
        log(f"GPUs busy (pids {busy.split()}); waiting 10 min")
        time.sleep(600)


def main():
    global DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cv", "smoke", "analyze"])
    ap.add_argument("--fg", action="store_true", help="run in the foreground")
    ap.add_argument("--dry", action="store_true", help="list what would run; no GPU, no files")
    ap.add_argument("--layouts", nargs="+", default=None)
    args = ap.parse_args()
    DRY = args.dry
    if DRY:
        args.fg = True
    if args.stage in ("cv", "smoke") and not args.fg:
        logf = HERE / "raw" / f"{args.stage}.log"
        logf.parent.mkdir(exist_ok=True)
        subprocess.Popen([PY, __file__, *sys.argv[1:], "--fg"], cwd=ROOT, env=env(), stdout=logf.open("a"),
                         stderr=subprocess.STDOUT, start_new_session=True)
        print(f"started {args.stage} in background; log {logf}")
        return
    if args.stage == "cv":
        layouts = args.layouts or ORDER
        total = 0
        log(f"cv start: {layouts}")
        codes = {}
        for lay in layouts:
            wait_for_gpus()
            codes[lay], n = launch("cv", lay, [entry(w) for w in WORKLOADS])
            total += n
        if DRY:
            print(f"DRY cv: {total} runs listed")
        log(f"cv end: exit codes {codes}")
    elif args.stage == "smoke":
        wait_for_gpus()
        launch("smoke", "2p2d", [entry("B", [4])], cut_s=60, suffix="_smoke", instability_rule=False)
    elif args.stage == "analyze":
        plot = os.environ.get("EXP_PLOT_OVERLAY", "/home/team/jan/overlays/plot")  # matplotlib, analysis only
        subprocess.run([PY, str(HERE / "analyze.py")], cwd=HERE, check=True,
                       env=dict(env(), PYTHONPATH=f"{ROOT}:{plot}"))


if __name__ == "__main__":
    main()
