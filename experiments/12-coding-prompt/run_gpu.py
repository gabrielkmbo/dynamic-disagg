"""Experiment 12: Gabe's real coding prompt with the drafter behind an emulated link.

His `paper_serving.py` runs unchanged with the cuBLASLt verifier installed as his
`march-cublaslt-k5-GGGG` job installs it; the drafter's calls sleep one round trip, as in
experiment 08. Greedy runs once as the control. Needs all four A100s; refuses to start
while any is in use. Writes only under --out. See CARD.md.

    python experiments/12-coding-prompt/run_gpu.py --out ~/andrew/link-map-gpu/coding [--dry-run]
    python experiments/12-coding-prompt/run_gpu.py --score ~/andrew/link-map-gpu/coding
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from types import MethodType

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "08-link-map"))
import drafter_gpu as base  # noqa: E402

ROUND_TRIPS_MS = [0, 15, 25, 33.2, 45]
PREDICTED = {0: 7.30, 15: 11.0, 25: 13.2, 33.2: 14.9, 45: 17.4}       # ms per token, CARD.md
GABE = {"greedy_s": 14.89, "colocated_s": 7.47, "v6e_across_link_s": 18.23}
REPEATS = 3


def entrypoint():
    """What Gabe's paper_lt.py does for GGGG, plus the link in front of the drafter."""
    round_trip_s = float(os.environ["LINK_MAP_ROUND_TRIP_MS"]) / 1e3
    policy = json.loads(Path(os.environ["CS349E_VERIFY_MAP"]).read_text())
    import constants
    import paper_serving
    engine = base.ENGINE / "experiments/05-spec-disaggregation"
    root = paper_serving.reference(engine / "paper-controls.zip", "coding", "a100")
    constants.MAX_SEQ_LEN = max(constants.MAX_SEQ_LEN, len(root["prompt_ids"]) + len(root["token_ids"]))
    import torch
    from block_gpu import ParallelVerifier
    from cublaslt_verify import capture_lt

    def install(worker, hardware, _, depth):
        assert hardware == "a100" and depth == 5
        with torch.cuda.device(worker.runner.device):
            capture_lt(worker.runner, policy, depth)
        worker.runner.verify = MethodType(ParallelVerifier.verify, worker.runner)

    previous = paper_serving.LocalPaperFabric.__init__

    def init(fabric, node):
        previous(fabric, node)
        if round_trip_s:
            base.behind_link(fabric.roles[2], round_trip_s)      # role 2 is the drafter
        fabric.run_metadata.update(link_map_round_trip_ms=round_trip_s * 1e3)

    paper_serving.install_block = install
    paper_serving.LocalPaperFabric.__init__ = init
    sys.argv = ["paper_serving.py", "--hardware", "a100", "--slots", "GGGG", "--layout", "direct",
                "--shape", "coding", "--target", base.TARGET, "--draft", base.DRAFT,
                "--out", os.environ["LINK_MAP_OUT"], "--modes", os.environ["LINK_MAP_MODE"], "--depths", "5",
                "--verifier", "grouped", "--arrivals", *["0"] * REPEATS]
    paper_serving.main()


def run(out, dry_run):
    busy = base.busy_gpus()
    if busy and not dry_run:
        sys.exit("GPUs are in use, not starting: " + ", ".join(busy))
    env = dict(base.environment(out), CS349E_VERIFY_POLICY="selected")
    arms = [("greedy", "ar", 0.0)] + [(f"drafting-rt{rt:g}", "sd", rt) for rt in ROUND_TRIPS_MS]
    for name, mode, round_trip in arms:
        cmd = [base.PYTHON, "-u", str(Path(__file__).resolve()), "--entrypoint"]
        if dry_run:
            print(f"{name}: mode {mode}, round trip {round_trip:g} ms\n   " + " ".join(cmd))
            continue
        out.mkdir(parents=True, exist_ok=True)
        with (out / f"{name}.log").open("x") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, env=dict(
                env, LINK_MAP_ROUND_TRIP_MS=str(round_trip), LINK_MAP_MODE=mode,
                LINK_MAP_OUT=str(out / f"{name}-raw.jsonl")))
        print(f"{name} done", flush=True)
        others = base.busy_gpus()
        if others:
            sys.exit(f"another process was on the GPUs after {name}, stopping: " + ", ".join(others))
    if dry_run:
        print("GPUs in use now:", ", ".join(busy) or "none")


def score(out):
    def arm(name):
        rows = [json.loads(line) for line in (out / f"{name}-raw.jsonl").read_text().splitlines()]
        assert len(rows) == REPEATS and all(r["matches_reference"] for r in rows), name
        per_token = [(r["last_ms"] - r["decode_start_ms"]) / (r["osl"] - 1) for r in rows]
        total = [(r["last_ms"] - r["decode_start_ms"]) / 1e3 for r in rows]
        return rows, per_token, total

    rows, greedy, total = arm("greedy")
    g = statistics.median(greedy)
    print(f"greedy: {g:.2f} ms per token [{min(greedy):.2f}, {max(greedy):.2f}], decode {statistics.median(total):.2f} s "
          f"(Gabe's whole request: {GABE['greedy_s']} s)")
    table = [dict(arm="greedy", round_trip_ms="", ms_per_token=f"{g:.3f}", lowest=f"{min(greedy):.3f}",
                  highest=f"{max(greedy):.3f}", predicted="14.55", rounds="")]
    values = {}
    for rt in ROUND_TRIPS_MS:
        rows, per_token, total = arm(f"drafting-rt{rt:g}")
        assert all(r["link_map_round_trip_ms"] == rt for r in rows)
        values[rt] = statistics.median(per_token)
        rounds = sorted({sum(e["op"] == "verify" for e in r["stage_events"]) for r in rows})
        table.append(dict(arm="drafting", round_trip_ms=rt, ms_per_token=f"{values[rt]:.3f}", lowest=f"{min(per_token):.3f}",
                          highest=f"{max(per_token):.3f}", predicted=PREDICTED[rt], rounds=rounds[0]))
        print(f"drafting at {rt:5.1f} ms: {values[rt]:6.2f} ms per token [{min(per_token):.2f}, {max(per_token):.2f}], "
              f"predicted {PREDICTED[rt]} ({100 * (values[rt] / PREDICTED[rt] - 1):+.1f}%), "
              f"{'beats' if values[rt] < g else 'loses to'} greedy by {100 * abs(values[rt] / g - 1):.1f}%; "
              f"decode {statistics.median(total):.2f} s; rounds {rounds}")
    below = max((rt for rt in values if values[rt] < g), default=None)
    above = min((rt for rt in values if values[rt] >= g), default=None)
    if below is not None and above is not None and below < above:
        even = below + (g - values[below]) * (above - below) / (values[above] - values[below])
        print(f"break-even with greedy at about {even:.1f} ms round trip (between the points at {below:g} and {above:g})")
    # Tokens emitted per round, early and late in the answer, from the colocated arm.
    rows, _, _ = arm("drafting-rt0")
    emitted = [len(e["emitted"]) for e in sorted(rows[0]["stage_events"], key=lambda e: e["submitted_ms"])
               if e["op"] == "verify"]
    done, early, late = 0, [], []
    for n in emitted:
        (early if done < 63 else late).append(n)
        done += n
    print(f"tokens per round: first 63 output tokens {sum(early) / len(early):.2f} ({len(early)} rounds), "
          f"the rest {sum(late) / len(late):.2f} ({len(late)} rounds), overall {sum(emitted) / len(emitted):.2f}")
    with open(HERE / "results/measured.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--entrypoint"]:
        entrypoint()
    else:
        ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
        ap.add_argument("--out", type=Path, help="directory for this run's outputs, outside the repository")
        ap.add_argument("--dry-run", action="store_true", help="print the arms and the GPU state")
        ap.add_argument("--score", type=Path, help="compare a finished run with the predictions")
        args = ap.parse_args()
        if args.score:
            score(args.score.expanduser())
        elif args.out:
            run(args.out.expanduser().resolve(), args.dry_run)
        else:
            ap.error("give --out or --score")
