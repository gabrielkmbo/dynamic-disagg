"""Re-score the counterbalanced CPU predictor and opposite KV frame trials on Jan C."""

from collections import Counter
import hashlib
import json
from statistics import median
from zipfile import ZipFile

from experiment_paths import RESULTS, RUNS
from ablation_results import load_native
from score import presets, summarize, write_table
from spec_replay import arrival_trace


# Each string gives the actual policy order within one four-chip placement.
ORDERS = {
    ("frame", "GTGT"): ("export", "import", "import", "export"),
    ("frame", "TGTG"): ("import", "export", "export", "import"),
    ("predictor", "GTGT"): ("cpu", "peer-cpu", "peer-cpu", "cpu"),
    ("predictor", "TGTG"): ("peer-cpu", "cpu", "cpu", "peer-cpu"),
}


def read_rows(archive, name):
    return [json.loads(line) for line in archive.read(name).splitlines()]


def frame_latency(row, policy, payloads):
    evidence = row["kv_order_evidence"]
    other = "import" if policy == "export" else "export"
    first, second = evidence[policy], evidence[other]
    if evidence["first_frame"] != policy or first["frame_ms"] > second["frame_ms"]:
        raise ValueError("physical frame order differs from the trial policy")
    for op, column in [("export", "target_kv_bytes"), ("import", "draft_kv_bytes")]:
        edge = evidence[op]
        times = [edge[k] for k in ("ready_ms", "gate_exit_ms", "frame_ms", "reply_ms")]
        key = row["slots"], row["rid"], op
        if (
            times != sorted(times)
            or edge["bytes"] != row[column]
            or len(edge["sha256"]) != 64
            or payloads.setdefault(key, edge["sha256"]) != edge["sha256"]
        ):
            raise ValueError(f"inconsistent frame clock, size, or payload for {key}")
    ready = max(first["ready_ms"], second["ready_ms"])
    if first["frame_ms"] < ready:
        raise ValueError("first frame emitted before both payloads reached the gate")
    return max(first["reply_ms"], second["reply_ms"]) - ready


def scores(path, reference):
    params = presets()["C"]
    native = load_native(reference)
    due = arrival_trace(dict(params, n=10))
    payloads, seen = {}, Counter()
    previous_end = {}
    with ZipFile(path) as archive:
        ref_sha = json.loads(archive.read("reference-sha256.json"))
        if (
            hashlib.sha256(reference.read_bytes()).hexdigest()
            != ref_sha["verifier_native"]
        ):
            raise ValueError("wrong frozen verifier reference")
        for slots in ("GTGT", "TGTG"):
            if (
                hashlib.sha256(archive.read(f"ar/{slots}.jsonl")).hexdigest()
                != ref_sha[slots]
            ):
                raise ValueError(f"wrong placement-greedy reference for {slots}")
        for src in json.loads(archive.read("manifest.json")):
            experiment, slots = src["experiment"], src["placement"]
            key = experiment, slots
            job = "receipts/" + src["allocation"]
            verdict = json.loads(archive.read(job + "/finished.json"))
            raw = archive.read(src["source"] + "/raw.jsonl")
            sha = hashlib.sha256(raw).hexdigest()
            if (
                not verdict["eligible"]
                or verdict["contended_pids"]
                or verdict["timed_out"]
                or verdict["returncode"]
                or sha != src["sha256"]
                or sha.encode() not in archive.read(job + "/aux.log")
            ):
                raise ValueError(
                    f'invalid allocation or source digest for {src["source"]}'
                )
            rows = list(map(json.loads, raw.splitlines()))
            clocks = read_rows(archive, src["source"] + "/clock.jsonl")
            controls = {
                r["rid"]: r for r in read_rows(archive, "ar/" + slots + ".jsonl")
            }
            if len(controls) != 10 or len(rows) != 10 * len(clocks):
                raise ValueError("incomplete trace or missing clock")
            for idx, clock in enumerate(clocks):
                group = rows[idx * 10 : (idx + 1) * 10]
                rep = seen[key]
                policy = ORDERS[key][rep]
                seen[key] += 1
                bulk, lookup, native_matches = [], Counter(), 0
                mode = "sd" if experiment == "frame" else "ssd"
                elapsed = (clock["end_mono_ns"] - clock["begin_mono_ns"]) / 1e6
                if clock["begin_utc_ns"] < previous_end.get(key, 0):
                    raise ValueError(f"overlapping or reordered trials for {key}")
                previous_end[key] = clock["end_utc_ns"]
                if (
                    clock["slots"],
                    clock["mode"],
                    clock["workload"],
                    clock["requested"],
                ) != (slots, mode, "C", 10) or elapsed < max(
                    r["last_ms"] for r in group
                ):
                    raise ValueError(f"invalid clock for {key}/{rep}")
                for rid, row in enumerate(group):
                    original, revision = native[slots[-1], "C", rid]
                    control = controls[rid]
                    output = row["token_ids"]
                    if (
                        (
                            row["rid"],
                            row["mode"],
                            row["slots"],
                            row["architecture"],
                            row["workload"],
                            row["trace_n"],
                        )
                        != (rid, mode, slots, "split-draft", "C", 10)
                        or row["scheduler"] != "fcfs-pinned-batch1-one-prefill-buffer"
                        or row["cross_host_transport"] != "ssh-stdio-sha256"
                        or row["role_chip_ids"] != [0, 1, 2, 3]
                        or row["coordinator_hardware"] != slots[-1]
                        or row["seed"] != 1234 + rid
                        or (row["target_kv_bytes"], row["draft_kv_bytes"])
                        != (292552704, 227540992)
                        or (row["isl"], row["osl"], len(output)) != (1984, 64, 64)
                        or control["slots"] != slots
                        or control["mode"] != "ar"
                        or control["seed"] != row["seed"]
                        or output != control["token_ids"]
                        or row["target_revision"] != revision
                        or row["matches_reference"] != (output == original)
                        or abs(row["due_ms"] - due[rid]) > 1e-4
                        or abs(row["first_ms"] - due[rid] - row["ttft_ms"]) > 1e-4
                        or abs((row["last_ms"] - row["first_ms"]) / 63 - row["tpot_ms"])
                        > 1e-4
                    ):
                        raise ValueError(
                            f"placement, clock, or token mismatch at {key}/{rep}/{rid}"
                        )
                    native_matches += output == original
                    if experiment == "frame":
                        if (row["kv_repeat"], row["kv_frame_order"]) != (rep, policy):
                            raise ValueError("incorrect frame-order repetition")
                        bulk.append(frame_latency(row, policy, payloads))
                    else:
                        transport = "local" if policy == "cpu" else "existing-role-pipe"
                        if (
                            row["light_device"] != policy
                            or row["light_worker"]["hardware"] != "cpu"
                            or row["light_transport"] != transport
                        ):
                            raise ValueError("wrong predictor device or transport")
                        lookup.update(row["light_lookup_status"])
                s = summarize(group, params["ttft"], params["tpot"])[0]
                yield dict(
                    experiment=experiment,
                    slots=slots,
                    ordinal=rep + 1,
                    policy=policy,
                    offered=10,
                    placement_matches=10,
                    verifier_native_matches=native_matches,
                    placement_joint90_ttft_ms=round(s["joint90_ttft_ms"], 3),
                    placement_joint90_tpot_ms=round(s["joint90_tpot_ms"], 3),
                    jan_slo_passes=s["slo_passes"],
                    drain_s=round(max(r["last_ms"] for r in group) / 1000, 3),
                    median_both_ready_to_last_reply_ms=(
                        round(median(bulk), 3) if bulk else ""
                    ),
                    lookups_ready=lookup["ready"] if lookup else "",
                    lookups_late=lookup["late"] if lookup else "",
                    lookups_busy=lookup["busy"] if lookup else "",
                    forecasts=sum(r["forecasts"] for r in group),
                    source_sha256=sha,
                )
    if seen != Counter({key: 4 for key in ORDERS}):
        raise ValueError("incomplete crossover")


if __name__ == "__main__":
    write_table(
        RESULTS / "communication/link-crossover.csv",
        list(scores(RUNS / "communication/link-crossover.zip", RUNS / "token-audits/exact-native.jsonl.gz")),
    )
