"""Pack native request/stage evidence and score isolated request latency and token parity.

    python native_results.py --pack /path/to/collected/jsonl
    python native_results.py

Round trip the original per-run JSON objects with --unpack DEST. Identical prompts
are stored once. Source names distinguish the paired controls from the measured layouts.
"""

import argparse
from collections import defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from experiment_paths import RESULTS, RUNS
import score

ARCHIVE = RUNS / "verification/native.jsonl.gz"
# Frozen-stage continuous-batching measurements and modeled results are scored separately.
SOURCES = (
    "stage-*.jsonl",
    "draft-gpu-block.jsonl",
    "ngram-*.jsonl",
    "profile-*.jsonl",
    "request-chip*.jsonl",
    "held-BC.jsonl",
    "oracle*.jsonl",
    "padded-*.jsonl",
    "serial-*.jsonl",
    "cross-*.jsonl",
    "coding.jsonl",
    "local-C.jsonl",
    "split-C.jsonl",
    "split-kv-C.jsonl",
    "ssd-*-C.jsonl",
    "cpu-draft*.jsonl",
    "paper-*.jsonl",
    "jan-local.jsonl",
)


def compact(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def pack(folder, path):
    seen = set()
    sources = sorted({p for pattern in SOURCES for p in folder.glob(pattern)})
    if not sources:
        raise ValueError(f"No native measurements in {folder}")
    with TemporaryDirectory(dir=path.parent) as temp:
        temp_path = Path(temp) / path.name
        with (
            temp_path.open("wb") as file,
            gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as compressed,
        ):
            with io.TextIOWrapper(compressed, encoding="utf8", newline="\n") as out:
                for p in sources:
                    with p.open() as source:
                        for line in source:
                            r = json.loads(line)
                            prompt = r.pop("prompt_ids", None)
                            if prompt is not None:
                                key = hashlib.sha256(compact(prompt).encode()).hexdigest()
                                if key not in seen:
                                    out.write(
                                        compact(dict(kind="prompt", sha256=key, token_ids=prompt)) + "\n"
                                    )
                                    seen.add(key)
                                r["prompt_sha256"] = key
                            out.write(compact(dict(source=p.name, **r)) + "\n")
        temp_path.replace(path)


def unpack(path, folder):
    from contextlib import ExitStack

    prompts, files = {}, {}
    folder.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack, gzip.open(path, "rt") as lines:
        for line in lines:
            r = json.loads(line)
            if r["kind"] == "prompt":
                prompts[r["sha256"]] = r["token_ids"]
                continue
            name = r.pop("source")
            if Path(name).name != name:
                raise ValueError(f"Invalid source filename {name}")
            if name not in files:
                files[name] = stack.enter_context((folder / name).open("x"))
            if "prompt_sha256" in r:
                r["prompt_ids"] = prompts[r.pop("prompt_sha256")]
            files[name].write(compact(r) + "\n")


def layout(r):
    if r.get("verify_layout") == "padded" or r["source"].startswith("padded-"):
        return "padded verifier control"
    if not r["draft_width"]:
        return "autoregressive"
    if r.get("serial_verify") or r["source"].startswith("serial-"):
        return "serial verifier control"
    if r.get("mini_width"):
        return "n-gram/neural cascade"
    if r.get("draft_prefill_device") != r.get("draft_device"):
        return "split draft prefill/decode"
    if r.get("target_device") != r.get("draft_device"):
        return "separate draft and target"
    return "colocated draft and target"


def family(r):
    # Preserve independent numerical backends used for experiment-specific controls.
    dev = r["target_device"]
    if dev.startswith("cuda:"):
        return "A100-HF"
    return dev


def table(path):
    with gzip.open(path, "rt") as f:
        requests = [r for line in f if (r := json.loads(line)).get("kind") == "request"]
    for r in requests:
        rounds = r["rounds"]
        if len(r["token_ids"]) != r["osl"] or sum(t["emitted"] for t in rounds) + 1 != r["osl"]:
            raise ValueError(f"Inconsistent committed token count in {r['source']} rid {r['rid']}")
        if any(t["accepted"] > t["proposed"] or not 0 < t["emitted"] <= t["accepted"] + 1 for t in rounds):
            raise ValueError(f"Invalid speculative round in {r['source']} rid {r['rid']}")
        final_release = r["ttft_ms"] + (r["osl"] - 1) * r["tpot_ms"]
        if abs(rounds[-1]["release_ms"] - final_release) > 0.02:
            raise ValueError(f"Inconsistent release time in {r['source']} rid {r['rid']}")
    references = {
        (family(r), r["workload"], r["rid"], r["isl"], r["osl"]): r
        for r in requests
        if r["draft_width"] == 0
        and layout(r) == "autoregressive"
        and r.get("verify_layout", "natural") == "natural"
    }
    by_run = defaultdict(list)
    for r in requests:
        # TPU runs split seeds/workloads across chip0/1. They used one protocol.
        source = (
            "TPU natural seeds"
            if r["source"] in {"request-chip0.jsonl", "request-chip1.jsonl", "held-BC.jsonl"}
            else r["source"]
        )
        by_run[source, r["workload"], r["draft_width"]].append(r)
    limits = score.presets()
    rows, frontiers = [], []
    for (source, workload, width), group in sorted(by_run.items()):
        first = group[0]
        matches, exact_rows, correct_within, times = [], [], 0, []
        for r in group:
            ref = references.get((family(r), workload, r["rid"], r["isl"], r["osl"]))
            exact = r["token_ids"] == ref["token_ids"] if ref is not None else None
            if exact is not None:
                matches.append(bool(exact))
            exact_rows.append(r if exact else dict(rid=r["rid"], ttft_ms=None, tpot_ms=None))
            if ref is not None:
                times.append(ref)
            if workload in limits and exact:
                correct_within += (
                    r["ttft_ms"] <= limits[workload]["ttft"] and r["tpot_ms"] <= limits[workload]["tpot"]
                )
        if workload in limits:
            tt, tp = limits[workload]["ttft"], limits[workload]["tpot"]
            basis = "Jan fixed SLO"
        else:
            # No published SLO for paper-shaped prompts. The AR median is solely
            # a scale for selecting a balanced point from the joint empirical frontier.
            baseline = by_run.get((source, workload, 0)) or times or group
            tt = median(r["ttft_ms"] for r in baseline)
            tp = median(r["tpot_ms"] for r in baseline)
            basis = "AR median scaling" if baseline is not group or width == 0 else "run median scaling"
        stats, timing_frontier = score.summarize(group, tt, tp)
        correct_stats, exact_frontier = score.summarize(exact_rows, tt, tp)
        for scope, points in (("timing", timing_frontier), ("exact-output", exact_frontier)):
            frontiers.extend(
                dict(source=source, workload=workload, draft_width=width, scope=scope, ttft_ms=a, tpot_ms=b)
                for a, b in points
            )
        if workload not in limits:
            stats.update(ttft_limit_ms="", tpot_limit_ms="", slo_passes="", slo_pct="")
        rounds = [t for r in group for t in r["rounds"]]
        proposed = sum(t["proposed"] for t in rounds)
        accepted = sum(t["accepted"] for t in rounds)
        tested = sum(min(t["proposed"], t["accepted"] + 1) for t in rounds)
        rows.append(
            dict(
                source=source,
                workload=workload,
                isl=first["isl"],
                osl=first["osl"],
                mode=layout(first),
                batch=1,
                target=first["target_device"],
                draft_model=first.get("draft_revision") or first.get("draft_model", "") if width else "",
                draft=first["draft_device"] if width else "",
                draft_prefill=first.get("draft_prefill_device") if width else "",
                miniature=first.get("mini_device") if first.get("mini_width") else "",
                draft_width=width,
                mini_width=first.get("mini_width", 0),
                **stats,
                pair_selection=basis,
                parity_reference="natural width-one AR on target backend",
                within_layout_exact=sum(bool(r["matches_reference"]) for r in group)
                if "matches_reference" in first
                else "",
                parity_checked=len(matches),
                parity_exact=sum(matches),
                exact_joint90_ttft_ms=correct_stats["joint90_ttft_ms"],
                exact_joint90_tpot_ms=correct_stats["joint90_tpot_ms"],
                fixed_pass_with_exact=correct_within
                if workload in limits and len(matches) == len(group)
                else "",
                rounds=len(rounds),
                proposed=proposed,
                accepted=accepted,
                examined=tested,
                kv_bytes_median=median(r["kv_bytes"] for r in group),
                kv_ms_median=median(r["kv_ms"] for r in group),
            )
        )
    if rows:
        score.write_table(RESULTS / "verification/native-scores.csv", rows)
        score.write_table(RESULTS / "verification/native-frontiers.csv.gz", frontiers)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, metavar="SOURCE_DIR")
    parser.add_argument("--unpack", type=Path, metavar="DEST_DIR")
    args = parser.parse_args()
    if args.pack:
        pack(args.pack, ARCHIVE)
    if args.unpack:
        unpack(ARCHIVE, args.unpack)
    table(ARCHIVE)
