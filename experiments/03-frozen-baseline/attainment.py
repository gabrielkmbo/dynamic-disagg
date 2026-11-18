"""Score request-level joint SLO attainment and the exact empirical TTFT/TPOT frontier.

Read the preserved Exp. 1 requests/serving CSV pair or a driver's raw JSONL.
TTFT is measured from arrival to token 1. TPOT averages all subsequent gaps.
"""

import argparse
import csv
import gzip
import heapq
import io
import itertools
import json
import math
import subprocess
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

# Keep layout as the only changing metadata field in a historical comparison.
MATCH_FIELDS = (
    "trace",
    "seed",
    "rate",
    "n",
    "engine",
    "prefill_batch",
    "chunk_size",
    "max_slots",
    "max_p2p_channels",
    "model_revision",
    "source_sha256",
)


def frontier(points, needed):
    """For each observed TTFT, keep the kth-smallest eligible TPOT, including ties."""
    lowest, result = [], []
    previous = math.inf
    for ttft, group in itertools.groupby(sorted(points), key=lambda point: point[0]):
        for _, tpot in group:
            if len(lowest) < needed:
                heapq.heappush(lowest, -tpot)
            elif tpot < -lowest[0]:
                heapq.heapreplace(lowest, -tpot)
        if len(lowest) == needed and -lowest[0] < previous:
            previous = -lowest[0]
            result.append([ttft, previous])
    return result


def score(rows, offered, target, ttft_ms, tpot_ms):
    ids = set()
    samples = []
    one_token = 0
    for rid, complete, ttft, tpot, generated, expected in rows:
        if rid in ids:
            raise ValueError(f"duplicate request ID {rid}")
        ids.add(rid)
        if expected < 1 or generated < 0:
            raise ValueError(f"invalid token counts for {rid}")
        if complete and generated == expected:
            # An intended one-token request has no post-first-token constraint.
            a = float(ttft) * 1000
            b = 0.0 if expected == 1 else float(tpot) * 1000
            if not all(math.isfinite(x) and x >= 0 for x in (a, b)):
                raise ValueError(f"invalid completed timing for {rid}")
            samples.append((a, b))
            one_token += expected == 1
    if offered < len(ids) or offered <= 0:
        raise ValueError(
            "offered count must be positive and cover all observed requests"
        )
    passes = sum(a <= ttft_ms and b <= tpot_ms for a, b in samples)
    needed = int((target * offered).to_integral_value(rounding=ROUND_CEILING))
    return dict(
        offered=offered,
        rows=len(ids),
        completed=len(samples),
        missing=offered - len(ids),
        completed_single_token=one_token,
        joint_passes=passes,
        attainment=passes / offered,
        required_passes=needed,
        meets_empirical_target=passes >= needed,
        frontier_ms=frontier(samples, needed),
    )


def archive_csv(path, name):
    """Open a user-supplied CSV or the measured copy from the Experiment 01 commit."""
    if path is not None:
        return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()
    source = f"4ba87999ce0adfd809f37c233e3059bc59fbbd75:experiments/01-decode/{name}"
    result = subprocess.run(["git", "show", source], cwd=Path(__file__).resolve().parent,
                            capture_output=True)
    if result.returncode:
        raise ValueError(f"{name} is unavailable in Git history; supply --serving and --requests")
    data = io.BytesIO(result.stdout)
    return io.TextIOWrapper(gzip.GzipFile(fileobj=data) if name.endswith(".gz") else data)


def read_archive(args):
    with archive_csv(args.serving, "serving.csv") as stream:
        metadata = {
            row["tag"]: row for row in csv.DictReader(stream) if row["tag"] in args.tags
        }
    if set(metadata) != set(args.tags):
        raise ValueError("unknown tag in serving.csv")
    for key in MATCH_FIELDS:
        values = {r[key] for r in metadata.values()}
        if len(values) != 1 or not next(iter(values)):
            raise ValueError(f"unmatched or missing {key}: {values}")
    records = {tag: [] for tag in args.tags}
    with archive_csv(args.requests, "requests.csv.gz") as stream:
        for r in csv.DictReader(stream):
            if r["tag"] in records:
                if r["completed"] not in ("True", "False"):
                    raise ValueError("invalid completion flag")
                records[r["tag"]].append(
                    (
                        int(r["rid"]),
                        r["completed"] == "True",
                        r["ttft"],
                        r["tpot"],
                        int(r["output_tokens"]),
                        int(r["expected_tokens"]),
                    )
                )
    return {
        tag: (
            records[tag],
            int(metadata[tag]["n"]),
            {k: metadata[tag][k] for k in (*MATCH_FIELDS, "topology")},
        )
        for tag in args.tags
    }


def read_jsonl(path, offered):
    records = []
    metadata = {}
    with path.open() as stream:
        for line in stream:
            r = json.loads(line)
            if r.get("_type") == "header":
                metadata = r.get("config", {})
                if "n_requests" in metadata and metadata["n_requests"] != offered:
                    raise ValueError("offered count differs from the run's input count")
            if r.get("_type") != "record":
                continue
            times = r["token_times"]
            n = int(r["output_len"])
            completed = r["done_t"] > 0 and len(times) == n and len(r["tokens"]) == n
            if completed and (
                any(not math.isfinite(t) for t in times)
                or any(a > b for a, b in zip(times, times[1:]))
            ):
                raise ValueError(f"invalid token timestamps for {r['rid']}")
            records.append(
                (
                    r["rid"],
                    completed,
                    times[0] - r["arrival_t"] if times else None,
                    (times[-1] - times[0]) / (len(times) - 1)
                    if len(times) > 1
                    else None,
                    len(times),
                    n,
                )
            )
    return {path.name: (records, offered, metadata)}


def read_tpu(path, offered):
    """TPU cohorts finish together. Trace mode emits one request per cohort."""
    runs = {}
    with path.open() as stream:
        for line in stream:
            arm = json.loads(line)
            name, batch = arm["arm"], arm["batch"]
            if name in runs or batch < 1 or arm["cohorts"] * batch != offered:
                raise ValueError("duplicate arm or mismatched TPU offered count")
            records = []
            for index, row in enumerate(arm["rows"]):
                length = row.get("output_len") or arm["osl"]
                complete = bool(row["token_digest"])
                for slot in range(batch):
                    rid = row.get("rid", index) * batch + slot
                    records.append((rid, complete, row["ttft_s"], row["tpot_s"],
                                    length if complete else 0, length))
            runs[name] = records, offered, {k: v for k, v in arm.items() if k != "rows"}
    if not runs:
        raise ValueError("no TPU replay arms found")
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ttft-ms", type=float, required=True)
    parser.add_argument("--tpot-ms", type=float, required=True)
    parser.add_argument("--target", type=Decimal, default=Decimal(".90"))
    sources = parser.add_subparsers(dest="source", required=True)
    archive = sources.add_parser(
        "archive", help="score matched tags from the Experiment 01 CSV archive"
    )
    archive.add_argument("--requests", type=Path, help="override the archived request CSV or CSV.gz")
    archive.add_argument("--serving", type=Path, help="override the archived serving CSV")
    archive.add_argument("tags", nargs="+")
    for name, help_text in [("jsonl", "GPU request log"), ("tpu", "TPU replay arms")]:
        raw = sources.add_parser(name, help=f"score {help_text}")
        raw.add_argument("path", type=Path)
        raw.add_argument("--offered", type=int, required=True,
                         help="input request count, including timeouts and drops")
    args = parser.parse_args()
    if (
        not args.target.is_finite()
        or not 0 < args.target <= 1
        or not all(math.isfinite(x) and x >= 0 for x in (args.ttft_ms, args.tpot_ms))
    ):
        parser.error(
            "target must be in (0,1] and latency thresholds must be finite and nonnegative"
        )
    if args.source == "archive":
        runs = read_archive(args)
    else:
        reader = read_tpu if args.source == "tpu" else read_jsonl
        runs = reader(args.path, args.offered)
    output = {
        tag: dict(
            metadata=meta, **score(rows, n, args.target, args.ttft_ms, args.tpot_ms)
        )
        for tag, (rows, n, meta) in runs.items()
    }
    print(
        json.dumps(
            dict(
                target=float(args.target),
                ttft_ms=args.ttft_ms,
                tpot_ms=args.tpot_ms,
                runs=output,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
