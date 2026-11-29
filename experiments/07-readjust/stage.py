"""Stage driver for experiment 7: calib | smoke | seg1 | seg2 | analyze.

    python experiments/07-readjust/stage.py calib     # gate: prefill p50 at 64/128/256/512 on one GPU
    python experiments/07-readjust/stage.py smoke     # gate: 2P2D, first 3 min of segment 2
    python experiments/07-readjust/stage.py seg2      # detaches; logs raw/seg2.log (seg1 is dropped)
    python experiments/07-readjust/stage.py seg2 --dry

One torchrun launch per (segment, layout). The predicted best fixed layout (segments.json) runs first and is the
thinning check (gate 4): it must reach 80-95% scored attainment. If it misses, the stage stops and logs it, so p can
be re-set once with the model (prepare.py) before the rest of the segment runs.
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
PLOT = os.environ.get("EXP_PLOT_OVERLAY", "/home/team/jan/overlays/plot")  # matplotlib/pandas, analysis only
MASTER_PORT = os.environ.get("EXP_MASTER_PORT", "29620")
LAYOUTS = ["1p3d", "2p2d", "3p1d", "coloc"]
GATE4 = (80.0, 95.0)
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


def segment(k):
    return json.loads((HERE / "segments.json").read_text())["segments"][k - 1]


def result(stage, plan):
    from run import find_result, plan_trace, run_config
    tag, expect = run_config(plan, plan_trace(plan))
    return find_result(stage, tag, expect)


def wait_for_gpus():
    while not DRY:
        busy = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
        if not busy:
            return
        # Poll interval: EXP_GPU_POLL_S (user, 2026-11-29: 30 s to catch the gaps between another team's jobs);
        # the log line stays at most once per 10 min.
        poll = float(os.environ.get("EXP_GPU_POLL_S", "600"))
        if time.time() - getattr(wait_for_gpus, "logged", 0) >= 600:
            log(f"GPUs busy (pids {busy.split()}); polling every {poll:g} s")
            wait_for_gpus.logged = time.time()
        time.sleep(poll)


def launch(stage, layout, k, trace, **extra):
    plan = dict(layout=layout, stage=stage, segment=k, trace=str(trace), **extra)
    name = f"{stage}_{layout}{extra.get('suffix', '')}"
    path = HERE / "plans" / f"{name}.json"
    tag, _, prior = result(stage, plan)
    if DRY:
        print(f"DRY {stage}/{layout}: {tag} {'done' if prior else 'to run'}", flush=True)
        return prior
    if prior is not None:
        log(f"{stage}/{layout}: {tag} already done, no launch")
        return prior
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + "\n")
    wait_for_gpus()
    secs = max(r["arrival_s"] for r in map(json.loads, open(trace))) if extra.get("cut_s") is None else extra["cut_s"]
    budget = 1.5 * secs + 1200
    log(f"{stage}/{layout} launch: {tag}, timeout {budget/60:.0f} min")
    cmd = [TORCHRUN, "--nproc_per_node=4", f"--master_port={MASTER_PORT}", str(HERE / "run.py"), "--plan", str(path)]
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env(), stdout=(HERE / "raw" / f"{name}.log").open("a"),
                            stderr=subprocess.STDOUT)
    try:
        code = proc.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        proc.kill()
        code = "timeout"
        subprocess.run(["pkill", "-u", str(os.getuid()), "-f", f"{HERE.name}/run.py"])
        time.sleep(10)
    log(f"{stage}/{layout} exit {code}")
    return result(stage, plan)[2]


def run_segment(k, layouts):
    seg = segment(k)
    if seg.get("dropped"):
        raise SystemExit(f"seg{k} is dropped: {seg['dropped']}")
    trace = HERE / "traces" / f"seg{k}.jsonl"
    first = seg["best_fixed"]
    order = [first] + [lay for lay in LAYOUTS if lay != first]
    order = [lay for lay in order if lay in layouts]
    log(f"seg{k} start ({seg['kind']}, {seg['start_utc']}, p={seg['p']:.3f}): order {order}")
    for i, lay in enumerate(order):
        prior = launch(f"seg{k}", lay, k, trace, p=seg["p"])
        if lay == first and prior is not None:
            att = prior["summary"]["attainment_scored_pct"]
            ok = GATE4[0] <= att <= GATE4[1]
            log(f"seg{k} gate 4 (thinning check): {lay} scored attainment {att:.1f}% "
                + ("in 80-95%: continue" if ok else "**outside 80-95%: stopping; re-set p once and rerun**"))
            if not ok and not DRY:
                return
    log(f"seg{k} end")


def main():
    global DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["calib", "smoke", "seg1", "seg2", "analyze"])
    ap.add_argument("--fg", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--layouts", nargs="+", default=LAYOUTS)
    args = ap.parse_args()
    DRY = args.dry
    if DRY:
        args.fg = True
    if args.stage in ("calib", "smoke", "seg1", "seg2") and not args.fg:
        logf = HERE / "raw" / f"{args.stage}.log"
        logf.parent.mkdir(exist_ok=True)
        subprocess.Popen([PY, __file__, *sys.argv[1:], "--fg"], cwd=ROOT, env=env(), stdout=logf.open("a"),
                         stderr=subprocess.STDOUT, start_new_session=True)
        print(f"started {args.stage} in background; log {logf}")
        return
    if args.stage == "calib":
        out = HERE / "calibration_short.json"
        if out.exists():
            print(f"{out.name} exists; not re-measuring")
            return
        wait_for_gpus()
        log("calib start: prefill p50 at 64/128/256/512 tokens, 1 GPU (experiments/04's calibrate.py, read-only)")
        if not DRY:
            subprocess.run([PY, str(ROOT / "experiments/04-workload-split-flash2/calibrate.py"), "--prefill-only",
                            "--prefill-lens", "64", "128", "256", "512", "--out", str(out)], cwd=ROOT, check=True,
                           env=dict(env(), CUDA_VISIBLE_DEVICES="0"))
        log("calib end")
    elif args.stage == "smoke":
        launch("smoke", "2p2d", 2, HERE / "traces" / "seg2.jsonl", cut_s=180, suffix="_smoke")
    elif args.stage in ("seg1", "seg2"):
        run_segment(int(args.stage[-1]), args.layouts)
    elif args.stage == "analyze":
        subprocess.run([PY, str(HERE / "analyze.py")], cwd=HERE, check=True,
                       env=dict(env(), PYTHONPATH=f"{ROOT}:{PLOT}"))


if __name__ == "__main__":
    main()
