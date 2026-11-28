"""Score matching request IDs at a joint 90% target against Jan's published limits."""

import csv
import gzip
import io
import math
import sys
from collections import defaultdict

from experiment_paths import HERE, RESULTS, RUNS, input_path

sys.path.insert(0, str(HERE.parent / "03-frozen-baseline"))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from attainment import frontier  # noqa: E402
from jan_workload import EXPERIMENT, WORKLOADS  # noqa: E402


def presets():
    with (EXPERIMENT / "tpot26/serving.csv").open() as f:
        rows = {r["tag"]: r for r in csv.DictReader(f)}
    result = {}
    for name, (tag, rate) in WORKLOADS.items():
        r = rows[tag]
        result[name] = dict(
            isl=int(r["isl"]),
            osl=int(r["osl"]),
            rate=rate,
            n=math.ceil(rate * int(r["run_seconds"])),
            seed=int(r["seed"]),
            ttft=float(r["ttft_slo_ms"]),
            tpot=float(r["tpot_slo_ms"]),
        )
    return result


def write_table(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("wb") as file:
        binary = (
            gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0)
            if path.suffix == ".gz"
            else file
        )
        with io.TextIOWrapper(binary, encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(first), lineterminator="\n")
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)


def observed_rates(rows, output_len):
    """Count full request completions and emitted output tokens during the observed drain."""
    if not rows:
        return dict(makespan_s="", completed_rps="", output_tokens_per_s="")
    span = (max(r["last_ms"] for r in rows) - min(r["due_ms"] for r in rows)) / 1000
    if not math.isfinite(span) or span <= 0:
        raise ValueError("invalid physical trace duration")
    rate = len(rows) / span
    return dict(makespan_s=span, completed_rps=rate, output_tokens_per_s=rate * output_len)


def compare_homogeneous(rows, parity_field, variants=()):
    """Match workload, layout, mode and variant on the verifier's homogeneous hardware."""
    group_fields = ("workload", "architecture", "mode", *variants)
    references = {}
    for r in rows:
        if r["makespan_s"] and len(set(r["slots"])) == 1:
            key = tuple(r[k] for k in group_fields) + (r["slots"],)
            # Several repetitions with this signature make a single reference ambiguous.
            references[key] = None if key in references else r
    for r in rows:
        hw = r["slots"][-1] * len(r["slots"])
        ref = references.get(tuple(r[k] for k in group_fields) + (hw,))
        ratio = ""
        # Paired layouts put target replicas on the two outer slots.
        one_verifier_type = r["architecture"] != "paired" or r["slots"][0] == r["slots"][-1]
        if r["makespan_s"] and ref and one_verifier_type:
            ratio = r["completed_rps"] / ref["completed_rps"]
        r["homogeneous_ref_slots"] = hw if ratio != "" else ""
        r["rps_vs_homogeneous"] = ratio
        r["exact_rps_vs_homogeneous"] = (
            ratio if ratio != "" and r[parity_field] == ref[parity_field] == r["offered"] else ""
        )


def summarize(rows, ttft_limit, tpot_limit):
    """One row per offered request, including empty timings on unfinished requests."""
    ids = {r["rid"] for r in rows}
    if not rows or len(ids) != len(rows):
        raise ValueError("empty run or duplicate request ID")
    points = [
        (float(r["ttft_ms"]), float(r["tpot_ms"]))
        for r in rows
        if r["ttft_ms"] not in ("", None) and r["tpot_ms"] not in ("", None)
    ]
    if any(not math.isfinite(x) or x < 0 for pair in points for x in pair):
        raise ValueError("invalid latency")
    needed = (9 * len(rows) + 9) // 10
    curve = frontier(points, needed)
    pair = (
        min(curve, key=lambda p: (max(p[0] / ttft_limit, p[1] / tpot_limit), p))
        if curve
        else ("", "")
    )
    passes = sum(a <= ttft_limit and b <= tpot_limit for a, b in points)
    joint = sum(a <= pair[0] and b <= pair[1] for a, b in points) if curve else 0
    result = dict(
        offered=len(rows),
        completed=len(points),
        ttft_limit_ms=ttft_limit,
        tpot_limit_ms=tpot_limit,
        slo_passes=passes,
        slo_pct=100 * passes / len(rows),
        joint90_ttft_ms=pair[0],
        joint90_tpot_ms=pair[1],
        pair_passes=joint,
    )
    return result, curve


def score_file(path, prefix):
    with gzip.open(path, "rt") as f:
        groups = defaultdict(list)
        for row in csv.DictReader(f):
            groups[(row["run"], row["workload"])].append(row)
    prior = presets()
    summary, curves = [], []
    for (name, w), rows in groups.items():
        metric, curve = summarize(rows, prior[w]["ttft"], prior[w]["tpot"])
        summary.append(dict(run=name, workload=w, **metric))
        curves.extend(
            dict(run=name, workload=w, ttft_ms=a, tpot_ms=b) for a, b in curve
        )
    write_table(prefix.with_name(prefix.name + "-scores.csv"), summary)
    if curves:
        write_table(prefix.with_name(prefix.name + "-frontiers.csv.gz"), curves)
    return summary


if __name__ == "__main__":
    path = input_path(sys.argv[1])
    prefix = path.with_name(path.name.split(".")[0])
    if path.resolve() == RUNS / "serving/landings.csv.gz":
        prefix = RESULTS / "serving/landings"
    score_file(path, prefix)
