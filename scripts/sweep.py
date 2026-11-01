"""Run resumable four-GPU serving sweeps, keeping model startup outside runs."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

LAYOUTS = {
    "coloc": ["--colocated", "0,1,2,3"],
    "1p3d": ["--prefill", "0", "--decode", "1,2,3"],
    "2p2d": ["--prefill", "0,1", "--decode", "2,3"],
    "3p1d": ["--prefill", "0,1,2", "--decode", "3"],
}
RATES = {
    "chat": [8, 16, 24, 32, 40],
    "summarize": [6, 10, 14, 18, 22],
    "extract": [4, 6, 8, 10, 12],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--engine", default="graph", choices=["hf", "static", "fused", "graph", "gqa"]
    )
    ap.add_argument("--traces", nargs="+", default=list(RATES), choices=list(RATES))
    ap.add_argument(
        "--layouts", nargs="+", default=list(LAYOUTS), choices=list(LAYOUTS)
    )
    ap.add_argument("--rates", nargs="+", type=float)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--requests", type=int, default=300)
    ap.add_argument("--label", default=None)
    ap.add_argument("--chunk-size", type=int, default=0)
    ap.add_argument("--prefill-batch", type=int, default=1)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    logs = root / "results/logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", NCCL_NET="Socket")
    for trace in args.traces:
        for layout in args.layouts:
            tag = f"{args.label or args.engine}_{trace}_{layout}"
            if args.seed != 1234:
                tag += f"_s{args.seed}"
            pending = []
            for rate in args.rates or RATES[trace]:
                path = root / f"results/{tag}_r{rate:g}.jsonl"
                if path.exists():
                    with path.open() as source:
                        header = json.loads(source.readline())
                    config = header["config"]
                    expected = {
                        "seed": args.seed,
                        "engine": args.engine,
                        "chunk_size": args.chunk_size,
                        "prefill_batch": args.prefill_batch,
                    }
                    matches = all(
                        config.get(key, 1 if key == "prefill_batch" else None) == value
                        for key, value in expected.items()
                    )
                    if (
                        header["summary"].get("n_completed") == args.requests
                        and matches
                    ):
                        continue
                pending.append(str(rate))
            if not pending:
                continue
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nproc_per_node=4",
                "-m",
                "scripts.run_experiment",
                *LAYOUTS[layout],
                "--trace",
                trace,
                "--rates",
                *pending,
                "--engine",
                args.engine,
                "--n-requests",
                str(args.requests),
                "--seed",
                str(args.seed),
                "--name",
                tag,
                "--chunk-size",
                str(args.chunk_size),
                "--prefill-batch",
                str(args.prefill_batch),
            ]
            print("START", tag, pending, flush=True)
            with (logs / f"{tag}.log").open("a") as log:
                subprocess.run(
                    command,
                    cwd=root,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=3600,
                )
            print("DONE", tag, flush=True)


if __name__ == "__main__":
    main()
