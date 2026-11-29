"""Stage driver for experiment 6: predict | round1 | round2 | analyze.

    python experiments/06-multiturn/stage.py round1 --dry   # write plans/predicted.json and the round 1 plans
    python experiments/06-multiturn/stage.py round1         # detaches, logs raw/round1.log
    python experiments/06-multiturn/stage.py round2         # two more rates for each series not yet bracketed

11 series (colocated R and local cache, run as BF; 1P3D, 2P2D, 3P1D x R, BF, PK), one torchrun launch per
series. run.py skips results whose recorded config matches, so a rerun resumes.

The round 1 ladder is {0.6, 0.8, 1.0, 1.2, 1.4} x the predicted goodput, from experiment 4's calibration
and model.py: prefill time at each policy's prefill lengths and the decode step at a full 64-row batch.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP4 = ROOT / "experiments" / "04-workload-split-flash2"
PY = os.environ.get("EXP_PY", str(ROOT / ".venv/bin/python"))
TORCHRUN = os.environ.get("EXP_TORCHRUN", str(ROOT / ".venv/bin/torchrun"))
OVERLAY = os.environ.get("EXP_OVERLAY", "")  # Transformers 4.51.3 overlay
MASTER_PORT = os.environ.get("MT_MASTER_PORT", "29720")
CONTROL_PORT = os.environ.get("MT_CONTROL_PORT", "29710")
SERIES = [("coloc", "R"), ("coloc", "BF")] + [(lay, p) for lay in ("1p3d", "2p2d", "3p1d") for p in ("R", "BF", "PK")]
SPLITS = {"1p3d": (1, 3), "2p2d": (2, 2), "3p1d": (3, 1)}
LADDER = [0.6, 0.8, 1.0, 1.2, 1.4]
DRY = False
sys.path[:0] = [str(HERE), str(ROOT)]
import conversations as cv  # noqa: E402


def env():
    return dict(os.environ, OMP_NUM_THREADS="1", NCCL_NET="Socket", MT_MASTER_PORT=MASTER_PORT,
                MT_CONTROL_PORT=CONTROL_PORT, PYTHONPATH=":".join(p for p in (str(ROOT), OVERLAY) if p),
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


def sig2(x):
    return float(f"{x:.2g}")


def exp4_model():
    spec = importlib.util.spec_from_file_location("exp4_model", EXP4 / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Model(mod.load_calibration(EXP4 / "calibration.json", EXP4 / "calibration_extra.json"))


def predict():
    """Predicted goodput (conversations/s) per series, written to plans/predicted.json.

    Per conversation, P work is the sum over turns of T_p at the tokens prefilled (exp. 4's u_p 0.85; lengths
    below the calibrated range use its shortest point, since prefill is flat there), and D work is
    191 steps x step(64, context mid-turn) / 64 per turn. Colocated: 4 / (P + D). Disaggregated:
    min(n_P / P, n_D / D). Transfers and delta-prefill attention over the cache are not modelled."""
    m = exp4_model()
    shortest = int(min(m.pl))
    p_work = {p: sum(m.t_p(max(cv.prefill_len(p, t), shortest)) for t in range(cv.TURNS)) for p in cv.POLICIES}
    d_work = sum((cv.OUT - 1) * m.step(m.batch, cv.prompt_len(t) + cv.OUT / 2) / m.batch for t in range(cv.TURNS))
    out = {}
    for lay, p in SERIES:
        if lay == "coloc":
            rate = 4 / (p_work[p] + d_work)
        else:
            n_p, n_d = SPLITS[lay]
            rate = min(n_p / p_work[p], n_d / d_work)
        out[f"{lay}_{p}"] = dict(layout=lay, policy=p, predicted_rps=rate, p_work_s=p_work[p], d_work_s=d_work,
                                 rates=[sig2(f * rate) for f in LADDER])
    path = HERE / "plans" / "predicted.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(dict(ladder=LADDER, u_p=m.u_p, batch=m.batch, series=out), indent=2) + "\n")
    for k, v in out.items():
        print(f"{k:9s} predicted {v['predicted_rps']:.3f} conv/s  P {v['p_work_s']*1e3:6.1f} ms  "
              f"D {v['d_work_s']*1e3:6.1f} ms  rates {v['rates']}")
    return out


def pending(plan):
    """Rates in this plan without a matching finished result, following run.py's ladder stop."""
    from run import find_result, run_config
    todo = []
    for rate in sorted(plan["rates"]):
        tag, expect = run_config(plan, rate, dict(engine="flash2"))
        _, _, prior = find_result(HERE / "raw", plan["stage"], tag, expect)
        if prior is None:
            todo.append(tag)
        elif plan.get("ladder_stop", True) and prior["summary"]["attainment_pct"] < 90:
            break
    return todo


def launch(stage, layout, policy, rates, **extra):
    """Write plans/<stage>_<layout>_<policy>.json and run it in one torchrun launch (unless --dry)."""
    plan = dict(stage=stage, layout=layout, policy=policy, rates=rates, **extra)
    path = HERE / "plans" / f"{stage}_{layout}_{policy}{extra.get('suffix', '')}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + "\n")
    todo = pending(plan)
    if DRY or not todo:
        log(f"{stage}/{layout}/{policy}: {len(todo)} of {len(rates)} to run {todo}" + ("" if DRY else ", no launch"))
        return 0
    wait_for_gpus()
    per_run = plan.get("duration_s", 240) + 90
    budget = 1.5 * len(todo) * per_run + 600
    log(f"{stage}/{layout}/{policy} launch: {todo}, timeout {budget / 60:.0f} min")
    cmd = [TORCHRUN, "--nproc_per_node=4", f"--master_port={MASTER_PORT}", str(HERE / "run.py"), "--plan", str(path)]
    (HERE / "raw").mkdir(exist_ok=True)
    out = (HERE / "raw" / f"{path.stem}.log").open("a")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env(), stdout=out, stderr=subprocess.STDOUT)
    try:
        code = proc.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        proc.kill()   # our own torchrun, and below its workers
        code = "timeout"
        subprocess.run(["pkill", "-u", str(os.getuid()), "-f", f"{HERE.name}/run.py"])
        time.sleep(10)
    log(f"{stage}/{layout}/{policy} exit {code}")
    return code


def wait_for_gpus():
    while True:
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


def results(layout, policy):
    """{rate: attainment} over round 1 and 2 results of one series."""
    out = {}
    for stage in ("round1", "round2"):
        for path in (HERE / "raw" / stage).glob(f"{layout}_{policy}_r*.jsonl"):
            h = json.loads(path.open().readline())
            if h.get("summary", {}).get("done"):
                out[h["config"]["rate"]] = h["summary"]["attainment_pct"]
    return out


def round2_rates(done):
    """Two more rates for a series that has no passing or no failing rate yet; [] if bracketed."""
    passing = [r for r, a in done.items() if a >= 90]
    failing = [r for r, a in done.items() if a < 90]
    if passing and failing:
        return []
    if passing:
        return [sig2(max(done) * f) for f in (1.2, 1.4)]
    return [sig2(min(done) * f) for f in (0.8, 0.6)]


def main():
    global DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["predict", "round1", "round2", "analyze"])
    ap.add_argument("--fg", action="store_true", help="run in the foreground")
    ap.add_argument("--dry", action="store_true", help="write plans and list what would run; no GPU")
    args = ap.parse_args()
    DRY = args.dry
    if args.stage in ("round1", "round2") and not (args.fg or DRY):
        logf = HERE / "raw" / f"{args.stage}.log"
        logf.parent.mkdir(exist_ok=True)
        subprocess.Popen([PY, __file__, *sys.argv[1:], "--fg"], cwd=ROOT, env=env(), stdout=logf.open("a"),
                         stderr=subprocess.STDOUT, start_new_session=True)
        print(f"started {args.stage} in background; log {logf}")
        return
    if args.stage == "predict":
        predict()
    elif args.stage == "round1":
        pred = predict()
        log("round1 start")
        for lay, p in SERIES:
            launch("round1", lay, p, pred[f"{lay}_{p}"]["rates"])
    elif args.stage == "round2":
        for lay, p in SERIES:
            done = results(lay, p)
            extra = round2_rates(done) if done else []
            if extra:
                launch("round2", lay, p, extra, ladder_stop=False)
            else:
                log(f"round2/{lay}/{p}: {'bracketed' if done else 'no round 1 results'}, nothing to add")
    elif args.stage == "analyze":
        subprocess.run([PY, str(HERE / "analyze.py")], cwd=HERE, check=True, env=env())


if __name__ == "__main__":
    main()
