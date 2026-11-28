"""Pair loaded speculative trials with both the native verifier and the placed greedy control."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

from experiment_paths import RESULTS, RUNS
from physical_serving import placement_check
from score import compare_homogeneous, observed_rates, presets, summarize, write_table
from spec_replay import DRAFT_KV, TARGET_KV, arrival_trace
from ssd import records


def pack(paths, dest):
    """Keep the raw provenance of each repetition when combining VM archives."""
    with (
        dest.open("wb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as gz,
    ):
        for path in sorted(paths):
            for r in records([path]):
                if "source_file" in r:
                    raise ValueError(f"unexpected nested source in {path}")
                gz.write(
                    (
                        json.dumps(
                            dict(source_file=path.name, **r), separators=(",", ":")
                        )
                        + "\n"
                    ).encode()
                )


def load_native(path):
    refs = {}
    for r in records([path]):
        if r.get("mode") != "ar":
            continue
        if r.get("target_device") == "a100" and r.get("draft_impl") == "flash2":
            hw = "G"
        elif r.get("target_device") == "v6e" and r.get("argmax") == "device":
            hw = "T"
        else:
            continue
        key = hw, r["workload"], r["rid"]
        if refs.setdefault(key, (r["token_ids"], r["target_revision"])) != (
            r["token_ids"],
            r["target_revision"],
        ):
            raise ValueError(f"conflicting native controls at {key}")
    return refs


def score_runs(aux, matrix, reference):
    native = load_native(reference)
    params = presets()
    placed, resident = {}, {}
    runs = defaultdict(list)
    for origin, path in (("ablation", aux), ("matrix", matrix)):
        for r in records([path]):
            if r["run_kind"] != "physical-serving":
                raise ValueError(path)
            w, mode, slots, rid = r["workload"], r["mode"], r["slots"], r["rid"]
            p = params[w]
            ids, revision = native[slots[-1], w, rid]
            if (
                r["seed"] != p["seed"] + rid
                or r["target_revision"] != revision
                or r["isl"] != p["isl"]
                or r["osl"] != p["osl"]
                or len(r["token_ids"]) != p["osl"]
                or r["trace_n"] != 10
                or r["batch_size"] != 1
                or abs(r["due_ms"] - arrival_trace(dict(p, n=10))[rid]) > 1e-4
                or r["target_kv_bytes"]
                != (0 if r["architecture"] == "paired" else p["isl"] * TARGET_KV)
                or r["draft_kv_bytes"]
                != (
                    p["isl"] * DRAFT_KV
                    if r["architecture"] == "split-draft" and mode != "ar"
                    else 0
                )
                or abs(r["ttft_ms"] - (r["first_ms"] - r["due_ms"])) > 1e-4
                or abs(r["tpot_ms"] - (r["last_ms"] - r["first_ms"]) / (p["osl"] - 1))
                > 1e-4
            ):
                raise ValueError(
                    f"shape, time, payload or revision changed in {path}/{w}/{rid}"
                )
            r["native"] = ids == r["token_ids"]
            if r["matches_reference"] != r["native"]:
                raise ValueError(f"incorrect native parity flag in {path}/{w}/{rid}")
            if mode == "ar":
                placement_check(resident if r["architecture"] == "paired" else placed, r)
            source = (
                r.get("source_file", path.name)
                if origin == "ablation"
                else "physical matrix"
            )
            key = (
                w,
                r["architecture"],
                slots,
                mode,
                r.get("draft_depth", 4),
                r.get("light_device", "legacy-cpu" if mode == "ssd" else "off"),
                r.get("predictor_shares_slot"),
                origin,
                source,
            )
            runs[key].append(r)
    summaries = []
    for key, rs in sorted(runs.items(), key=lambda item: str(item[0])):
        w, layout, slots, mode, depth, device, chip, origin, source = key
        if sorted(r["rid"] for r in rs) != list(range(10)):
            raise ValueError(f"incomplete or repeated {key}")
        p = params[w]
        for r in rs:
            matched = placement_check(resident if layout == "paired" else placed, r)
            r["placed"] = matched.get("matches_placement_ar")
        row = dict(
            workload=w,
            architecture=layout,
            slots=slots,
            mode=mode,
            depth=depth,
            predictor=device,
            shared_slot=chip,
            origin=origin,
            source=source,
            offered=10,
            **observed_rates(rs, p["osl"]),
            ttft_limit_ms=p["ttft"],
            tpot_limit_ms=p["tpot"],
            verification_rounds=sum(r["osl"] - 1 - r["accepted"] for r in rs),
            proposed=sum(r["proposed"] for r in rs),
            accepted=sum(r["accepted"] for r in rs),
            forecasts=sum(r["forecasts"] for r in rs),
            hits=sum(r["hits"] for r in rs),
        )
        timing_passes = sum(r["ttft_ms"] <= p["ttft"] and r["tpot_ms"] <= p["tpot"] for r in rs)
        row["timing_slo_passes"] = timing_passes
        row["timing_slo_goodput_rps"] = timing_passes / row["makespan_s"]
        for name in ("ready", "late", "busy"):
            row["lookups_" + name] = (
                sum(r["light_lookup_status"][name] for r in rs)
                if "light_lookup_status" in rs[0]
                else ""
            )
        for name in ("native", "placed"):
            known = sum(r[name] is not None for r in rs)
            matches = sum(r[name] is True for r in rs)
            scored = [
                r if r[name] is True else dict(rid=r["rid"], ttft_ms=None, tpot_ms=None)
                for r in rs
            ]
            m, _ = summarize(scored, p["ttft"], p["tpot"])
            row[name + "_controls"] = known
            row[name + "_matches"] = matches if known else ""
            row[name + "_mismatching_rids"] = ",".join(
                str(r["rid"])
                for r in sorted(rs, key=lambda r: r["rid"])
                if r[name] is False
            )
            row[name + "_fixed_slo_passes"] = m["slo_passes"] if known == 10 else ""
            row[name + "_slo_goodput_rps"] = m["slo_passes"] / row["makespan_s"] if known == len(rs) else ""
            for k in ("joint90_ttft_ms", "joint90_tpot_ms"):
                row[name + "_" + k] = round(m[k], 4) if matches == 10 else ""
        summaries.append(row)
    compare_homogeneous(summaries, "native_matches", ("depth", "predictor", "shared_slot", "origin"))
    yield from summaries


def select_parents(matrix, reference, workload):
    """Select endpoints of the native-exact SD frontier and a mixed four-chip comparison."""
    groups = defaultdict(list)
    native = load_native(reference)
    p = presets()[workload]
    for r in records([matrix]):
        if r["workload"] == workload and r["mode"] == "sd":
            groups[r["architecture"], r["slots"]].append(r)
    if len(groups) != 24:
        raise ValueError(f"{workload} has {len(groups)}/24 measured SD parents")
    points = []
    for (layout, slots), rows in groups.items():
        if sorted(r["rid"] for r in rows) != list(range(10)):
            raise ValueError(f"incomplete or duplicated {workload}/{layout}/{slots}")
        if any(
            (r["token_ids"], r["target_revision"])
            != native[slots[3], workload, r["rid"]]
            for r in rows
        ):
            continue
        _, frontier = summarize(rows, p["ttft"], p["tpot"])
        points.extend((a, b, layout, slots) for a, b in frontier)
    if not points:
        raise ValueError(f"no exact SD parents for {workload}")
    parents = [
        ("minimum TTFT", min(points)),
        ("minimum TPOT", min(points, key=lambda q: (q[1], q[0], q[2:]))),
    ]
    mixed = [q for q in points if len(set(q[3])) == 2]
    if mixed:
        parents.append(
            (
                "mixed balanced",
                min(mixed, key=lambda q: (max(q[0] / p["ttft"], q[1] / p["tpot"]), q)),
            )
        )
    return [
        dict(
            selection=reason,
            joint90_ttft_ms=a,
            joint90_tpot_ms=b,
            architecture=layout,
            slots=slots,
        )
        for reason, (a, b, layout, slots) in parents
    ]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", type=Path, nargs="+")
    ap.add_argument("--aux", type=Path, default=RUNS / "verification/ablations.jsonl.gz")
    ap.add_argument("--matrix", type=Path, default=RUNS / "token-audits/measured-requests.jsonl.gz")
    ap.add_argument("--reference", type=Path, default=RUNS / "token-audits/exact-native.jsonl.gz")
    ap.add_argument("--out", type=Path, default=RESULTS / "serving/matched-baselines.csv")
    ap.add_argument(
        "--parents",
        choices=tuple("ABC"),
        help="show follow-up parents after all 24 ordinary SD placements finish",
    )
    args = ap.parse_args()
    if args.parents:
        print(
            json.dumps(
                select_parents(args.matrix, args.reference, args.parents), indent=2
            )
        )
        raise SystemExit
    if args.pack:
        pack(args.pack, args.aux)
    write_table(args.out, score_runs(args.aux, args.matrix, args.reference))
