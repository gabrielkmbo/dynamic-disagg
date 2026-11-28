"""Experiment 11: Jan's workloads with the drafter on a v6e across the real SSH link and the fast verifier.

Gabe's `loaded_entry.py gpu-mixed` runs from experiment 08's entry, which installs the
cuBLASLt verifier; his `mixed_serving.py` is started on the TPU VM through `peer.sh`.
Nothing in his directories is edited or written; outputs go under --out. Refuses to
start while either host is in use. See CARD.md.

    python experiments/11-v6e-drafter/run_gpu.py --out ~/andrew/link-map-gpu/v6e-drafter [--dry-run]
    python experiments/11-v6e-drafter/run_gpu.py --score ~/andrew/link-map-gpu/v6e-drafter
"""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "08-link-map"))
import drafter_gpu as base  # noqa: E402

TPU = "team2@10.91.0.2"
SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=30",
       "-o", "ServerAliveCountMax=4", "-i", "/home/team2/andrew/pd_link_key", TPU]
PEER = "/home/team2/andrew/link-map-peer.sh"                   # peer.sh, copied to the TPU VM
PREDICTED = {"A": 12.2, "B": 15.8, "C": 24.5}                  # ms per token, CARD.md
COLOCATED = {"A": 5.02, "B": 6.90, "C": 10.31}


def remote(command):
    return subprocess.run(SSH + [command], capture_output=True, text=True, check=True).stdout.strip()


def tpu_busy():
    return remote("ps -eo user:20,args | grep -E '[j]ax|[s]im.tpu|[m]ixed_serving|[n]ative_tpu|[p]hysical_' || true")


def run(out, workloads, dry_run):
    busy, others = base.busy_gpus(), tpu_busy()
    if (busy or others) and not dry_run:
        sys.exit("a host is in use, not starting: " + ", ".join(busy) + (" | TPU VM: " + others if others else ""))
    if not dry_run:
        subprocess.run(["scp", "-q", "-i", "/home/team2/andrew/pd_link_key", str(HERE / "peer.sh"), f"{TPU}:{PEER}"],
                       check=True)
        # Seed our JAX cache from Gabe's, read only, so the v6e does not compile inside a timed stage.
        remote("test -d ~/andrew/cache/gabe-jax || cp -r /home/team2/gabe/.jax-cache ~/andrew/cache/gabe-jax")
    env = dict(base.environment(out), LINK_MAP_ENTRY="gpu-mixed", LINK_MAP_ROUND_TRIP_MS="0")
    references = str(base.ENGINE / "experiments/05-spec-disaggregation/exact-native.jsonl.gz")
    for work in workloads:
        dest = out / work
        for name, policy, mode in (("greedy", "sequential", "ar"), ("drafting", "selected", "sd")):
            trace = ["--slots", "GGTG", "--layout", "direct", "--workloads", work, "--depth", "5", "--requests", "10",
                     "--profile-rounds", "--references", references, "--modes", mode]
            cmd = [base.PYTHON, "-u", str(Path(base.__file__).resolve()), "--entrypoint", "--hardware", "a100",
                   "--target", base.TARGET, "--draft", base.DRAFT, "--out", str(dest / f"{name}-raw.jsonl"), *trace]
            if mode != "ar":
                cmd += ["--placement-ar", str(dest / "greedy-raw.jsonl")]
            cmd += ["--peer", *SSH, "bash", PEER, *trace]
            if dry_run:
                print(f"{work} {name}:\n   " + " ".join(cmd))
                continue
            dest.mkdir(parents=True, exist_ok=True)
            with (dest / f"{name}.log").open("x") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, env=dict(
                    env, CS349E_VERIFY_POLICY=policy, CS349E_DISPATCH_COUNTS=str(dest / f"{name}-dispatch.json")))
            print(f"{work} {name} done", flush=True)
            if base.busy_gpus():
                sys.exit(f"another process was on the GPUs after {work} {name}, stopping")
    if dry_run:
        print("GPUs in use now:", ", ".join(busy) or "none", "| TPU VM:", others or "free")


def score(outs):
    """One row per workload and pass; several passes show how much identical runs differ."""
    rows = []
    for number, out in enumerate(outs, 1):
        rows += score_pass(out.expanduser(), number)
    with open(HERE / "results/measured.csv", "w", newline="") as f:
        table = csv.DictWriter(f, list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def score_pass(out, number):
    rows = []
    for work in "ABC":
        if not (out / work / "drafting-raw.jsonl").exists():
            continue
        per_token = {}
        for name in ("greedy", "drafting"):
            run_rows = sorted(map(json.loads, (out / work / f"{name}-raw.jsonl").read_text().splitlines()),
                              key=lambda r: r["rid"])
            assert len(run_rows) == 10 and all(r["slots"] == "GGTG" for r in run_rows)
            per_token[name] = statistics.median((r["last_ms"] - r["decode_start_ms"]) / (r["osl"] - 1) for r in run_rows)
            matches = sum(bool(r.get("matches_placement_ar", r.get("matches_reference"))) for r in run_rows)
            rounds = sum(-(-r["proposed"] // 5) for r in run_rows) if name == "drafting" else 0
        rows.append(dict(run_pass=number, workload=work, greedy_ms_per_token=f"{per_token['greedy']:.3f}",
                         drafting_ms_per_token=f"{per_token['drafting']:.3f}", predicted_ms_per_token=PREDICTED[work],
                         colocated_ms_per_token=COLOCATED[work], drafting_outputs_matching_greedy=matches, rounds=rounds))
        print(f"pass {number} {work}: drafting {per_token['drafting']:.2f} ms per token (predicted {PREDICTED[work]}, "
              f"{100 * (per_token['drafting'] / PREDICTED[work] - 1):+.1f}%), greedy {per_token['greedy']:.2f}, "
              f"colocated drafting {COLOCATED[work]}; drafting {'beats' if per_token['drafting'] < per_token['greedy'] else 'loses to'} "
              f"greedy; outputs matching greedy {matches}/10; rounds {rounds}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, help="directory for this run's outputs, outside the repository")
    ap.add_argument("--workloads", nargs="+", default=["C", "B", "A"], choices=list("ABC"))
    ap.add_argument("--dry-run", action="store_true", help="print the commands and both hosts' state")
    ap.add_argument("--score", type=Path, nargs="+", help="compare finished runs (one directory per pass) with the predictions")
    args = ap.parse_args()
    if args.score:
        score(args.score)
    elif args.out:
        run(args.out.expanduser().resolve(), args.workloads, args.dry_run)
    else:
        ap.error("give --out or --score")
