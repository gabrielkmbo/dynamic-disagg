"""Stage 2, drafter side: Gabe's loaded four-A100 job with the drafter behind an emulated link.

His pinned runner runs unchanged. Before it starts, every call the decode lane makes to
the drafter is wrapped to sleep one round trip, inside the timed stage. Greedy runs once
per workload as the control. Needs all four A100s; refuses to start if any is in use.
Reads Gabe's engine tree, library and checkpoints; writes only under --out. See CARD.md.

    python experiments/08-link-map/drafter_gpu.py --out ~/andrew/link-map-gpu [--dry-run]
    python experiments/08-link-map/drafter_gpu.py --score ~/andrew/link-map-gpu
"""

import argparse
import json
import os
import runpy
import statistics
import subprocess
import sys
import time
from pathlib import Path

BASE = Path("/home/team2/gabe/physical-serving-runs/paper-followup")
ENGINE = BASE / "engine-tree"
ENTRY = BASE / "a100-jan-k5-r3"
PILOT = BASE / "jobs/a100-kplus1-lt-pilot-r3"
PYTHON = "/home/team2/kvplace/.venv/bin/python"
TARGET = ("/home/team2/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/"
          "b968826d9c46dd6066d109eabc6255188de91218")
DRAFT = "/home/team2/gabe/spec-disaggregation/checkpoints/Qwen3-0.6B"
ENGINE_COMMIT = "3b3839736cffe5d1b66b671868df75d85cfd9649"
# Round trips in ms: none, one on each side of the predicted break-even, and the points
# where Andrew's rule and the budget disagree (A at 25, C at 10). CARD.md, stage 2.
POINTS = {"C": [0, 4, 10, 15], "B": [0, 12, 20, 33.2], "A": [0, 25, 33.2, 60]}
DRAFTER_CALLS = ("start", "propose", "forecast", "resolve", "evict")


def behind_link(worker, round_trip_s):
    """Make every call to `worker` take one round trip longer. Warm-up (rid -1) is exempt."""
    for op in DRAFTER_CALLS:
        def delayed(rid, *args, _call=getattr(worker, op)):
            result = _call(rid, *args)
            if rid >= 0:
                time.sleep(round_trip_s)
            return result
        setattr(worker, op, delayed)


def entrypoint():
    """What Gabe's `loaded_lt.py --entrypoint` does, plus the link in front of the drafter."""
    import physical_serving
    round_trip_s = float(os.environ.get("LINK_MAP_ROUND_TRIP_MS", "0")) / 1e3
    previous = physical_serving.LocalRoles.__init__

    def init(fabric, args, cap):
        previous(fabric, args, cap)
        if round_trip_s:
            behind_link(fabric.d, round_trip_s)
        fabric.run_metadata.update(link_map_round_trip_ms=round_trip_s * 1e3)

    physical_serving.LocalRoles.__init__ = init
    if os.environ["CS349E_VERIFY_POLICY"] == "selected":
        import torch
        import grouped_verify_gpu
        from cublaslt_verify import capture_lt

        def capture(target, choices, depth):
            with torch.cuda.device(target.device):
                capture_lt(target, choices, depth)

        grouped_verify_gpu.capture = capture
    # "gpu-mixed" puts the drafter on the TPU VM for real (experiment 11); no delay is injected then.
    sys.argv[1] = os.environ.get("LINK_MAP_ENTRY", "gpu-local")
    runpy.run_path(str(ENTRY / "loaded_entry.py"), run_name="__main__")


def environment(out):
    source = Path(json.loads((PILOT / "eligible.json").read_text())["path"])
    previous = BASE.parent / "mixed-20261126/aux/04g-gpu-rows"
    paths = [ENTRY, PILOT, BASE / "jobs/a100-kplus1-profile-and-gate-r3", previous, ENGINE,
             ENGINE / "experiments/05-spec-disaggregation", "/home/team2/gabe/gpu-runtime"]
    return dict(
        os.environ, PYTHONPATH=":".join(map(str, paths)), CUDA_HOME="/usr/local/cuda",
        CUDA_VISIBLE_DEVICES="0,1,2,3", TRITON_CACHE_DIR=str(out / "triton-cache"),
        PATH=f"{Path(PYTHON).parent}:/usr/local/cuda/bin:{os.environ['PATH']}",
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
        CS349E_VERIFY_MAP=str(source / "policy.json"), CS349E_LT_LIBRARY=str(source / "libcs349e_lt.so"))


def busy_gpus():
    listing = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout.split()
    return [f"{pid} ({subprocess.run(['ps', '-o', 'user=', '-p', pid], capture_output=True, text=True).stdout.strip()})"
            for pid in listing]


def run(out, workloads, dry_run, points=POINTS, modes=("sd",)):
    """Greedy once per workload, then every mode at every round trip, modes side by side."""
    head = subprocess.run(["git", "-C", str(ENGINE), "rev-parse", "HEAD"], capture_output=True, text=True)
    assert head.stdout.strip() == ENGINE_COMMIT, "Gabe's engine tree is not at the pinned commit"
    busy = busy_gpus()
    if busy and not dry_run:
        sys.exit("GPUs are in use, not starting: " + ", ".join(busy))
    env = environment(out)
    for work in workloads:
        dest = out / work
        arms = [("greedy", "sequential", "ar", 0.0)] + [
            (f"{'drafting' if mode == 'sd' else mode}-rt{rt:g}", "selected", mode, rt)
            for rt in points[work] for mode in modes]
        for name, policy, mode, round_trip in arms:
            cmd = [PYTHON, "-u", str(Path(__file__).resolve()), "--entrypoint", "--hardware", "a100",
                   "--target", TARGET, "--draft", DRAFT, "--slots", "GGGG", "--layouts", "direct",
                   "--workloads", work, "--depth", "5", "--requests", "10", "--profile-rounds",
                   "--references", str(ENGINE / "experiments/05-spec-disaggregation/exact-native.jsonl.gz"),
                   "--modes", mode, "--out", str(dest / f"{name}-raw.jsonl")]
            if mode != "ar":
                cmd += ["--placement-ar", str(dest / "greedy-raw.jsonl")]
            if dry_run:
                print(f"{work} {name}: round trip {round_trip:g} ms\n   " + " ".join(cmd))
                continue
            dest.mkdir(parents=True, exist_ok=True)
            with (dest / f"{name}.log").open("x") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, env=dict(
                    env, CS349E_VERIFY_POLICY=policy, LINK_MAP_ROUND_TRIP_MS=str(round_trip),
                    CS349E_DISPATCH_COUNTS=str(dest / f"{name}-dispatch.json")))
            print(f"{work} {name} done", flush=True)
            others = busy_gpus()                 # our arm has exited; anything here is someone else's
            if others:
                (dest / f"{name}.shared-gpu").write_text("\n".join(others) + "\n")
                sys.exit(f"another process was on the GPUs after {work} {name}, stopping: " + ", ".join(others))
    if dry_run:
        print("GPUs in use now:", ", ".join(busy) or "none")


def score(out):
    """Measured decode time per token at each point, beside the stage 1 prediction."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from drafter import load, parts, replay, summary
    from sim.link import Link

    def measured(path):
        rows = sorted(map(json.loads, path.read_text().splitlines()), key=lambda r: r["rid"])
        assert len(rows) == 10 and all(r["matches_reference"] for r in rows), path
        return parts(rows)

    for work in sorted(p.name for p in out.iterdir() if (p / "greedy-raw.jsonl").exists()):
        greedy = statistics.median(p["decode"] / p["tokens"] for p in measured(out / work / "greedy-raw.jsonl"))
        basis = parts(load(work, "selected", "sd"))
        print(f"{work}: greedy {greedy:.2f} ms per token")
        for rt in POINTS[work]:
            path = out / work / f"drafting-rt{rt:g}-raw.jsonl"
            if not path.exists():
                continue
            got = statistics.median(p["decode"] / p["tokens"] for p in measured(path))
            predicted = summary(basis, replay(basis, Link(10, rt / 2e3)))["ms_per_token"]
            print(f"   round trip {rt:5.1f} ms: measured {got:6.2f}, predicted {predicted:6.2f} ms per token "
                  f"({100 * (got / predicted - 1):+.1f}%); drafting {'wins' if got < greedy else 'loses'}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--entrypoint"]:
        entrypoint()
    else:
        ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
        ap.add_argument("--out", type=Path, help="directory for this run's outputs, outside the repository")
        ap.add_argument("--workloads", nargs="+", default=["C", "B", "A"], choices=list(POINTS),
                        help="shortest first, so finished workloads survive an interruption")
        ap.add_argument("--dry-run", action="store_true", help="print the commands and the GPU state")
        ap.add_argument("--score", type=Path, help="compare a finished run with the predictions")
        args = ap.parse_args()
        if args.score:
            score(args.score)
        elif args.out:
            run(args.out.expanduser().resolve(), args.workloads, args.dry_run)
        else:
            ap.error("give --out or --score")
