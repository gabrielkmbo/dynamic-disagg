"""Stage driver for experiment 6b: predict | smoke | run | orig | analyze.

    python experiments/06b-multiturn-shapes/stage.py predict               # plans/predicted.json (ladder centers)
    python experiments/06b-multiturn-shapes/stage.py run --dry             # list the 33 series and where each stands
    python experiments/06b-multiturn-shapes/stage.py smoke                 # gate: 1P3D BF and PK per shape, 60 s
    python experiments/06b-multiturn-shapes/stage.py run --shapes mtA      # detaches, logs raw/run.log
    python experiments/06b-multiturn-shapes/stage.py orig                  # optional: bisect experiment 6's brackets

One torchrun launch per (shape, layout, policy) runs the whole ladder (ladder.py). run.py skips results whose
recorded config matches, so a relaunch resumes where the ladder stopped.

Ladder center per series = experiment 6's throughput model at this shape x that series' measured/predicted ratio
in experiment 6 (workload-experiments.md, "Experiment 6b", Changes).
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
EXP6 = ROOT / "experiments" / "06-multiturn"
PY = os.environ.get("EXP_PY", str(ROOT / ".venv/bin/python"))
TORCHRUN = os.environ.get("EXP_TORCHRUN", str(ROOT / ".venv/bin/torchrun"))
OVERLAY = os.environ.get("EXP_OVERLAY", "")  # Transformers 4.51.3 overlay
PLOT = os.environ.get("EXP_PLOT_OVERLAY", "/home/team/jan/overlays/plot")
MASTER_PORT = os.environ.get("MT_MASTER_PORT", "29720")
CONTROL_PORT = os.environ.get("MT_CONTROL_PORT", "29710")
SERIES = [("coloc", "R"), ("coloc", "BF")] + [(lay, p) for lay in ("1p3d", "2p2d", "3p1d") for p in ("R", "BF", "PK")]
SPLITS = {"1p3d": (1, 3), "2p2d": (2, 2), "3p1d": (3, 1)}
SHAPES = ["mtA", "mtB", "mtC"]
# Experiment 6's measured / predicted goodput per series (coloc BF = local cache).
RATIO = {"coloc_R": 0.61, "coloc_BF": 0.60, "1p3d_R": 0.59, "1p3d_BF": 0.59, "1p3d_PK": 0.81,
         "2p2d_R": 0.79, "2p2d_BF": 0.79, "2p2d_PK": 0.79, "3p1d_R": 0.81, "3p1d_BF": 0.81, "3p1d_PK": 0.81}
# Experiment 4's single-turn goodput at TPOT 26 ms (tpot26/goodput.csv), req/s, at each shape's ISL.
EXP4_GOODPUT = {"mtA": dict(isl=576, coloc=6.64, **{"1p3d": 5.59, "2p2d": 3.84, "3p1d": 1.74}),
                "mtB": dict(isl=1728, coloc=9.50, **{"1p3d": 5.91, "2p2d": 12.23, "3p1d": 5.76}),
                "mtC": dict(isl=1984, coloc=10.68, **{"1p3d": 5.12, "2p2d": 12.11, "3p1d": 18.32})}
SMOKE_S = 60
DRY = False
sys.path[:0] = [str(HERE), str(ROOT)]
import conversations as cv  # noqa: E402
import ladder  # noqa: E402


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


def predict(shape):
    """Experiment 6's throughput model at this shape: per conversation, P work is the sum over turns of T_p at the
    tokens prefilled (exp. 4's u_p; lengths below the calibrated range use its shortest point, since prefill is flat
    there), and D work is (OUT - 1) steps x step(64, context mid-turn) / 64 per turn. Colocated: 4 / (P + D);
    disaggregated: min(n_P / P, n_D / D). The ladder center is this rate times the series' experiment 6 ratio."""
    cv.set_shape(shape)
    m = exp4_model()
    shortest = int(min(m.pl))
    p_work = {p: sum(m.t_p(max(cv.prefill_len(p, t), shortest)) for t in range(cv.TURNS)) for p in cv.POLICIES}
    d_work = sum((cv.OUT - 1) * m.step(m.batch, cv.prompt_len(t) + cv.OUT / 2) / m.batch for t in range(cv.TURNS))
    out = {}
    for lay, p in SERIES:
        n_p, n_d = SPLITS.get(lay, (4, 4))
        model = 4 / (p_work[p] + d_work) if lay == "coloc" else min(n_p / p_work[p], n_d / d_work)
        key = f"{lay}_{p}"
        out[key] = dict(layout=lay, policy=p, model_rps=model, ratio=RATIO[key], center=model * RATIO[key],
                        p_work_s=p_work[p], d_work_s=d_work, exp4_goodput_rps=EXP4_GOODPUT.get(shape, {}).get(lay))
    return out


def write_predicted():
    pred = {s: predict(s) for s in [*SHAPES, "orig"]}
    path = HERE / "plans" / "predicted.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(dict(ratio=RATIO, exp4_goodput=EXP4_GOODPUT, ladder=dict(
        up_max=ladder.UP_MAX, down_min=ladder.DOWN_MIN, step=ladder.STEP, bisections=ladder.BISECTIONS),
        shapes=pred), indent=2) + "\n")
    for s, series in pred.items():
        print(s, "  ".join(f"{k} {v['center']:.2f}" for k, v in series.items()))
    return pred


def exp6_bracket(layout, policy):
    """Experiment 6's round 1 results for one series (read-only): {rate: attainment}, last pass, first fail."""
    att = {}
    for path in (EXP6 / "raw" / "round1").glob(f"{layout}_{policy}_r*.jsonl"):
        h = json.loads(path.open().readline())
        if h.get("summary", {}).get("done"):
            att[h["config"]["rate"]] = h["summary"]["attainment_pct"]
    P = max((r for r, a in att.items() if a >= 90), default=None)
    F = min((r for r, a in att.items() if a < 90 and (P is None or r > P)), default=None)
    return att, P, F


def status(plan):
    """(next rate, finished runs, P, F) from the results on disk, the way run.py's ladder will see them."""
    from run import find_result, next_rate, run_config
    cv.set_shape(plan["shape"])
    att = {float(r): a for r, a in plan.get("known", {}).items()}
    while True:
        rate = next_rate(plan, att)
        if rate is None:
            break
        tag, expect = run_config(plan, rate, dict(engine="flash2"))
        _, _, prior = find_result(HERE / "raw", plan["stage"], tag, expect)
        if prior is None:
            break
        att[rate] = prior["summary"]["attainment_pct"]
    done = len(att) - len(plan.get("known", {}))
    P = F = None
    if "center" in plan:
        _, P, F = ladder.walk(plan["center"], att, plan.get("given"), plan.get("bisections", ladder.BISECTIONS))
    return rate, done, P, F


def launch(stage, shape, layout, policy, **extra):
    """Write plans/<stage>_<shape>_<layout>_<policy>.json and run its ladder in one torchrun launch (unless --dry)."""
    plan = dict(stage=stage, shape=shape, layout=layout, policy=policy, **extra)
    name = f"{stage}_{shape}_{layout}_{policy}{extra.get('suffix', '')}"
    path = HERE / "plans" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + "\n")
    rate, done, P, F = status(plan)
    where = f"{done} runs done, pass {P} fail {F}"
    if DRY or rate is None:
        log(f"{name}: center {plan.get('center', 0):.3g}, {where}, next {rate}" + ("" if DRY else ", no launch"))
        return 0
    wait_for_gpus()
    runs = len(plan.get("rates", [])) or 8   # a ladder needs at most about 6 rungs + 2 bisections
    budget = 1.5 * runs * (plan.get("duration_s", 240) + 90) + 600
    log(f"{name} launch: center {plan.get('center', 0):.3g}, {where}, next r{rate:g}, timeout {budget / 60:.0f} min")
    cmd = [TORCHRUN, "--nproc_per_node=4", f"--master_port={MASTER_PORT}", str(HERE / "run.py"), "--plan", str(path)]
    (HERE / "raw").mkdir(exist_ok=True)
    out = (HERE / "raw" / f"{name}.log").open("a")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env(), stdout=out, stderr=subprocess.STDOUT)
    try:
        code = proc.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        proc.kill()   # our own torchrun, and below its workers
        code = "timeout"
        subprocess.run(["pkill", "-u", str(os.getuid()), "-f", f"{HERE.name}/run.py"])
        time.sleep(10)
    rate, done, P, F = status(plan)
    log(f"{name} exit {code}: {done} runs, pass {P} fail {F}" + (f", next r{rate:g} not run" if rate else ""))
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


def main():
    global DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["predict", "smoke", "run", "orig", "analyze"])
    ap.add_argument("--shapes", nargs="+", default=SHAPES, choices=[*SHAPES, "orig"])
    ap.add_argument("--fg", action="store_true", help="run in the foreground")
    ap.add_argument("--bisections", type=int, default=ladder.BISECTIONS,
                    help="0: bracket only (coarse pass); 2: also bisect (resumes from the coarse results)")
    ap.add_argument("--dry", action="store_true", help="write plans and list what would run; no GPU")
    args = ap.parse_args()
    DRY = args.dry
    if args.stage in ("smoke", "run", "orig") and not (args.fg or DRY):
        logf = HERE / "raw" / f"{args.stage}.log"
        logf.parent.mkdir(exist_ok=True)
        subprocess.Popen([PY, __file__, *sys.argv[1:], "--fg"], cwd=ROOT, env=env(), stdout=logf.open("a"),
                         stderr=subprocess.STDOUT, start_new_session=True)
        print(f"started {args.stage} in background; log {logf}")
        return
    if args.stage == "predict":
        write_predicted()
    elif args.stage == "smoke":
        pred = write_predicted()
        for shape in SHAPES:
            for p in ("BF", "PK"):
                rate = ladder.sig2(min(1.0, 0.3 * pred[shape][f"1p3d_{p}"]["center"]))
                launch("smoke", shape, "1p3d", p, rates=[rate], duration_s=SMOKE_S, fail_frac=None)
    elif args.stage == "run":
        pred = write_predicted()
        log(f"run start: shapes {args.shapes}, bisections {args.bisections}")
        for shape in args.shapes:
            for lay, p in SERIES:
                launch("ladder", shape, lay, p, center=pred[shape][f"{lay}_{p}"]["center"], bisections=args.bisections)
            log(f"run: shape {shape} done")
    elif args.stage == "orig":
        pred = write_predicted()
        log("orig start: bisection from experiment 6's round 1 brackets")
        for lay, p in SERIES:
            att, P, F = exp6_bracket(lay, p)
            if P is None or F is None:
                log(f"orig/{lay}/{p}: experiment 6 bracket incomplete (pass {P}, fail {F}); skipped")
                continue
            launch("ladder", "orig", lay, p, center=pred["orig"][f"{lay}_{p}"]["center"], given=[P, F],
                   known={str(P): att[P], str(F): att[F]})
    elif args.stage == "analyze":
        subprocess.run([PY, str(HERE / "analyze.py")], cwd=HERE, check=True,
                       env=dict(env(), PYTHONPATH=f"{ROOT}:{PLOT}"))


if __name__ == "__main__":
    main()
