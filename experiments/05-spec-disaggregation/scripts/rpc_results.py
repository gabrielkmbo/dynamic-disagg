"""Re-score the paired remote SSD drafter on Jan's ten-request native SD parents."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

from experiment_paths import RESULTS, RUNS
from ablation_results import load_native
from score import presets, summarize, write_table
from spec_replay import arrival_trace

FIELDS = (
    "workload layout slots policy status native_matches paired_matches offers role_rpcs "
    "standalone_resolves combined_resolves forecasts hits ttft_limit_ms tpot_limit_ms "
    "slo_passes joint90_ttft_ms joint90_tpot_ms pair_passes parent_sd_sha256 source_sha256"
).split()


def score(archive, reference):
    params, native = presets(), load_native(reference)
    selections, receipts, traces = {}, {}, defaultdict(dict)
    pending = set()
    digests = defaultdict(hashlib.sha256)
    with gzip.open(archive, "rb") as stream:
        for line in stream:
            r = json.loads(line)
            w = r["workload"]
            if r.get("record") == "sd-parent":
                if w in selections:
                    raise ValueError(f"duplicate selection for {w}")
                selections[w] = r["parent"]
                if r.get("pending"):
                    if r["parent"] is not None:
                        raise ValueError(
                            f"pending selection already has a parent for {w}"
                        )
                    pending.add(w)
            elif r.get("record") == "source":
                key = w, r["policy"]
                if key in receipts or not r["allocation"]["eligible"]:
                    raise ValueError(f"invalid receipt {key}")
                receipts[key] = r["source_sha256"]
            else:
                key, rid = (w, r["drafter_rpc_policy"]), r["rid"]
                if rid in traces[key]:
                    raise ValueError(f"duplicate request {key}/{rid}")
                traces[key][rid] = r
                digests[key].update(line)
    if set(selections) != set(params):
        raise ValueError("missing A/B/C selection receipts")
    expected = {
        (w, arm)
        for w, parent in selections.items()
        if parent
        for arm in ("separate", "coalesced")
    }
    if (
        set(receipts) != expected
        or {k: d.hexdigest() for k, d in digests.items()} != receipts
    ):
        raise ValueError("source digests differ from the original measured traces")
    for w, parent in sorted(selections.items()):
        if parent is None:
            yield dict.fromkeys(FIELDS, "") | dict(
                workload=w,
                status=(
                    "pending" if w in pending else "no exact remote-drafter SD parent"
                ),
                offers=0,
            )
            continue
        slots, layout = parent["slots"], parent["layout"]
        due = arrival_trace(dict(params[w], n=10))
        separate, coalesced = (traces[w, arm] for arm in ("separate", "coalesced"))
        if set(separate) != set(coalesced) or set(separate) != set(range(10)):
            raise ValueError(f"incomplete paired trace for {w}")
        paired = {
            i for i in separate if separate[i]["token_ids"] == coalesced[i]["token_ids"]
        }
        correct = {
            i for i in paired if separate[i]["token_ids"] == native[slots[-1], w, i][0]
        }
        for arm in ("separate", "coalesced"):
            rows = list(traces[w, arm].values())
            counts = Counter()
            for r in rows:
                rid = r["rid"]
                ref, revision = native[slots[-1], w, rid]
                metrics = r["drafter_rpc_by_method"]
                folds = sum(
                    n for method, n in metrics.items() if method.startswith("resolve+")
                )
                expected = (
                    (r["forecasts"], 0) if arm == "separate" else (0, r["forecasts"])
                )
                if (
                    (r["architecture"], r["slots"], r["mode"], r["trace_n"])
                    != (layout, slots, "ssd", 10)
                    or slots[2] == slots[3]
                    or r["batch_size"] != 1
                    or r["target_revision"] != revision
                    or r["seed"] != params[w]["seed"] + rid
                    or abs(due[rid] - r["due_ms"]) > 1e-4
                    or (r["isl"], r["osl"], len(r["token_ids"]))
                    != (params[w]["isl"], params[w]["osl"], len(ref))
                    or abs(r["first_ms"] - due[rid] - r["ttft_ms"]) > 1e-4
                    or abs(
                        (r["last_ms"] - r["first_ms"]) / (r["osl"] - 1) - r["tpot_ms"]
                    )
                    > 1e-4
                    or r["matches_reference"] != (r["token_ids"] == ref)
                    or r["drafter_rpc_count"] != sum(metrics.values())
                    or (metrics.get("resolve", 0), folds) != expected
                ):
                    raise ValueError(f"inconsistent {w}/{arm}/{rid}")
                counts.update(metrics)
            p = params[w]
            comparable = len(correct) == len(rows)
            m = summarize(rows, p["ttft"], p["tpot"])[0] if comparable else {}
            yield dict(
                workload=w,
                layout=layout,
                slots=slots,
                policy=arm,
                status="measured exact" if comparable else "token mismatch",
                native_matches=sum(r["matches_reference"] for r in rows),
                paired_matches=len(paired),
                offers=len(rows),
                role_rpcs=sum(counts.values()),
                standalone_resolves=counts["resolve"],
                combined_resolves=sum(
                    n for op, n in counts.items() if op.startswith("resolve+")
                ),
                forecasts=sum(r["forecasts"] for r in rows),
                hits=sum(r["hits"] for r in rows),
                ttft_limit_ms=p["ttft"],
                tpot_limit_ms=p["tpot"],
                slo_passes=sum(
                    r["rid"] in correct
                    and r["ttft_ms"] <= p["ttft"]
                    and r["tpot_ms"] <= p["tpot"]
                    for r in rows
                ),
                joint90_ttft_ms=round(m["joint90_ttft_ms"], 3) if comparable else "",
                joint90_tpot_ms=round(m["joint90_tpot_ms"], 3) if comparable else "",
                pair_passes=m.get("pair_passes", ""),
                parent_sd_sha256=parent["source_sha256"],
                source_sha256=receipts[w, arm],
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--archive", type=Path, default=RUNS / "communication/coalesced-requests.jsonl.gz"
    )
    ap.add_argument("--reference", type=Path, default=RUNS / "token-audits/exact-native.jsonl.gz")
    ap.add_argument("--out", type=Path, default=RESULTS / "communication/coalesced-results.csv")
    args = ap.parse_args()
    write_table(args.out, list(score(args.archive, args.reference)))
