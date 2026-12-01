"""Stage driver for experiment 5c (5b's method, layout 3P1D): smoke | cv | analyze.

    python experiments/05c-goodput-cv-3p1d/stage.py cv --dry    # list the first rate of each series; no GPU
    python experiments/05c-goodput-cv-3p1d/stage.py smoke       # gate: 3P1D, CV 4, rate 2.6, seed 1234, first 200 requests
    python experiments/05c-goodput-cv-3p1d/stage.py cv          # launch 1 (CV 1 + 4), then CV 2 if under 1.5 h; detaches

Copied from experiments/05b-goodput-cv/stage.py; changed: layout 3P1D, its centers, the launches, the 2.5 h hard stop.

One torchrun launch per (layout, CV group); run.py replays each CV's ladder from the finished runs on disk, so a
relaunch resumes. The first GPU launch stamps raw/first_launch_epoch; no new rate starts 3.5 h after it.
Crashes: a launch that exits non-zero is relaunched once; if the same (rate, seed) crashes again, that rate counts as
failed (entry 'failed') and the ladder moves on.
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
PLOT = os.environ.get("EXP_PLOT_OVERLAY", "/home/team/jan/overlays/plot")
MASTER_PORT = os.environ.get("EXP_MASTER_PORT", "29620")
CENTERS = {("3p1d", 1): 5.8, ("3p1d", 2): 5.8, ("3p1d", 4): 2.6}
LAUNCHES = [("3p1d", [1, 4]), ("3p1d", [2])]
BUDGET_S = 2.5 * 3600        # hard stop: no new rate after 2.5 h of 5c GPU time (from the first GPU launch)
CV2_LIMIT_S = 1.5 * 3600     # the CV 2 launch runs only if 5c is still under 1.5 h
DRY = False
sys.path[:0] = [str(HERE), str(ROOT)]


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


def wait_for_gpus():
    logged = 0
    while not DRY:
        busy = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
        if not busy:
            return
        if time.time() - logged >= 600:
            log(f"GPUs busy (pids {busy.split()}); polling every 30 s")
            logged = time.time()
        time.sleep(float(os.environ.get("EXP_GPU_POLL_S", "30")))


def deadline():
    """3.5 h after the first GPU launch (stamped on first use)."""
    f = HERE / "raw" / "first_launch_epoch"
    if not f.exists():
        if DRY:
            return None
        f.parent.mkdir(exist_ok=True)
        f.write_text(f"{time.time():.0f}\n")
        log(f"first GPU launch: no new rate starts after {time.strftime('%H:%M', time.gmtime(time.time() + BUDGET_S))} UTC")
    return float(f.read_text()) + BUDGET_S


def run_plan(name, plan):
    from run import next_job
    path = HERE / "plans" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    first = {e["cv"]: next_job(plan, e) for e in plan["entries"]}
    if DRY:
        log(f"{name}: " + ", ".join(f"cv {cv:g}: next {j}" for cv, j in first.items()))
        return 0
    crashes = {}
    while True:
        todo = {cv: j for cv, j in ((e["cv"], next_job(plan, e)) for e in plan["entries"]) if j is not None}
        if not todo:
            log(f"{name}: all ladders done")
            return 0
        plan["deadline_epoch"] = deadline()
        if time.time() > plan["deadline_epoch"]:
            log(f"{name}: past the 3.5 h limit; not launching (next {todo})")
            return 0
        path.write_text(json.dumps(plan, indent=2) + "\n")
        wait_for_gpus()
        log(f"{name} launch: next {todo}")
        cmd = [TORCHRUN, "--nproc_per_node=4", f"--master_port={MASTER_PORT}", str(HERE / "run.py"), "--plan", str(path)]
        (HERE / "raw").mkdir(exist_ok=True)
        code = subprocess.run(cmd, cwd=ROOT, env=env(), stdout=(HERE / "raw" / f"{name}.log").open("a"),
                              stderr=subprocess.STDOUT).returncode
        after = {e["cv"]: next_job(plan, e) for e in plan["entries"]}
        log(f"{name} exit {code}")
        if code == 0:
            if any(after.values()) and time.time() < plan["deadline_epoch"]:
                continue
            return 0
        # crash: the job that was running is the first unfinished one
        cv, job = next((cv, j) for cv, j in after.items() if j is not None)
        crashes[(cv, job)] = crashes.get((cv, job), 0) + 1
        if crashes[(cv, job)] >= 2:
            entry = next(e for e in plan["entries"] if e["cv"] == cv)
            entry.setdefault("failed", []).append(job[0])
            log(f"**Decision:** {name} cv {cv:g} r{job[0]:g} s{job[1]} crashed twice: rate counted as failed, ladder continues")
        else:
            log(f"{name}: crash at cv {cv:g} r{job[0]:g} s{job[1]}; retrying once")


def main():
    global DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "cv", "analyze"])
    ap.add_argument("--fg", action="store_true")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    DRY = args.dry
    if args.stage in ("smoke", "cv") and not (args.fg or DRY):
        logf = HERE / "raw" / f"{args.stage}.log"
        logf.parent.mkdir(exist_ok=True)
        subprocess.Popen([PY, __file__, *sys.argv[1:], "--fg"], cwd=ROOT, env=env(), stdout=logf.open("a"),
                         stderr=subprocess.STDOUT, start_new_session=True)
        print(f"started {args.stage} in background; log {logf}")
        return
    if args.stage == "smoke":
        run_plan("smoke_3p1d_cv4", dict(stage="smoke", layout="3p1d", cut=200, seeds=[1234], suffix="_smoke",
                                        entries=[dict(cv=4, rates=[2.6])]))
    elif args.stage == "cv":
        log("cv start: launches " + ", ".join(f"{lay} cv {cvs}" for lay, cvs in LAUNCHES))
        for lay, cvs in LAUNCHES:
            if cvs == [2] and not DRY:
                used = time.time() + BUDGET_S - deadline()
                if used >= CV2_LIMIT_S:
                    log(f"**Decision:** CV 2 launch skipped: 5c GPU time {used / 3600:.2f} h >= 1.5 h (rule)")
                    continue
                log(f"CV 2 launch: 5c GPU time so far {used / 3600:.2f} h < 1.5 h")
            run_plan(f"cv_{lay}_{'-'.join(map(str, cvs))}", dict(
                stage="cv", layout=lay, entries=[dict(cv=cv, center=CENTERS[(lay, cv)]) for cv in cvs]))
        log("cv end")
    elif args.stage == "analyze":
        subprocess.run([PY, str(HERE / "analyze.py")], cwd=HERE, check=True,
                       env=dict(env(), PYTHONPATH=f"{ROOT}:{PLOT}"))


if __name__ == "__main__":
    main()
