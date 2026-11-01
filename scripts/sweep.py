"""Run resumable four-GPU serving sweeps, keeping model startup outside runs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from constants import TRACES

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
        "--engine", default="gqa", choices=["hf", "static", "fused", "graph", "gqa"]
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
    ap.add_argument("--max-slots", type=int)
    ap.add_argument(
        "--p2p-channels",
        type=int,
        default=int(os.environ.get("NCCL_MAX_P2P_NCHANNELS", "1")),
    )
    args = ap.parse_args()
    if args.p2p_channels < 1:
        ap.error("p2p channels must be positive")
    root = Path(__file__).resolve().parents[1]
    sources = sorted(
        [
            *root.glob("system/*.py"),
            root / "transfer.py",
            root / "constants.py",
            root / "scripts/run_experiment.py",
        ]
    )
    source_hash = hashlib.sha256(
        b"".join(
            str(p.relative_to(root)).encode() + b"\0" + p.read_bytes() for p in sources
        )
    ).hexdigest()
    logs = root / "results/logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", NCCL_NET="Socket")
    env["NCCL_MAX_P2P_NCHANNELS"] = str(args.p2p_channels)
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
                        "max_slots": args.max_slots
                        or TRACES[trace]["max_decode_slots"],
                        "source_sha256": source_hash,
                        "n_requests": args.requests,
                        "nccl_max_p2p_nchannels": str(args.p2p_channels),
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
                    if header["summary"].get("n_completed") == config["n_requests"]:
                        raise SystemExit(
                            f"{path.name} contains a different completed experiment; choose a new --label"
                        )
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
            if args.max_slots is not None:
                command += ["--max-slots", str(args.max_slots)]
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
