"""Compare measured first-ten production P/D and pinned AR/SD/SSD joint thresholds."""

import argparse
import csv
import hashlib
import json
import struct
from collections import Counter, defaultdict
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullLocator

from experiment_paths import RESULTS, RUNS, input_path
from ablation_results import load_native
from score import HERE, observed_rates, presets, summarize, write_table
from spec_replay import arrival_trace
from ssd import records

MODES = ("Native P/D", "One-slot P/D", "Pinned AR", "SD", "SSD")
VLLM = "vLLM"
VLLM_SINGLE = "vLLM one slot"
HARDWARE = ("a100", "v6e")
COLORS = {"a100": "#235776", "v6e": "#9b4e35"}


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def i32_digest(ids):
    """Native TPU replay hashes a time-major array of little-endian int32 token IDs."""
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def score_native(archive, oracle, export_traces=None):
    refs = load_native(oracle)
    params = presets()
    prompt_digests = {
        (r["workload"], r["rid"]): i32_digest(r["prompt_ids"])
        for r in records([oracle])
        if r.get("mode") == "ar" and r.get("argmax") == "device" and r.get("target_device") == "v6e"
    }
    arrivals = {w: arrival_trace(dict(p, n=10)) for w, p in params.items()}
    groups = defaultdict(list)
    for r in records([archive]):
        hw, w, arm, rid = r["hardware"], r["workload"], r["placement"], r["rid"]
        ids, revision = refs["G" if hw == "a100" else "T", w, rid]
        p = params[w]
        if (
            hw not in HARDWARE
            or arm not in ("4-colocated", "1P3D", "2P2D", "3P1D")
            or rid not in range(10)
            or (r["isl"], r["osl"], r["seed"], r["revision"])
            != (p["isl"], p["osl"], 1234 + rid, revision)
            or (hw == "a100" and r["decode_slots_per_gpu"] not in (1, 64))
            or (hw == "v6e" and r["native_cohort_size"] != 1)
            or r["rate"] != p["rate"]
            or r["prompt_i32_sha256"] != prompt_digests[w, rid]
            or r["frozen_i32_sha256"] != i32_digest(ids)
            or abs(r["due_ms"] - arrivals[w][rid]) > 0.001
            or abs(r["ttft_ms"] - (r["first_ms"] - r["due_ms"])) > 0.001
            or abs(r["tpot_ms"] - (r["last_ms"] - r["first_ms"]) / (r["osl"] - 1)) > 0.001
        ):
            raise ValueError(
                f"Native input, revision, clock or control changed: {hw}/{w}/{arm}/{rid}"
            )
        exact = r["output_i32_sha256"] == r["frozen_i32_sha256"]
        if r["exact"] != exact or (
            hw == "a100"
            and (
                len(r["token_ids"]) != r["osl"]
                or i32_digest(r["token_ids"]) != r["output_i32_sha256"]
            )
        ):
            raise ValueError(f"Native parity flag or token digest changed: {hw}/{w}/{arm}/{rid}")
        engine = r.get("engine", "native")
        if engine not in ("native", "vllm") or (
            engine == "vllm" and (hw, arm) != ("a100", "4-colocated")
        ):
            raise ValueError(f"Unexpected production engine or placement: {engine}/{hw}/{arm}")
        groups[hw, w, arm, r["decode_slots_per_gpu"], engine].append(r)
    exported = set()
    wide = {(w, r["rid"]): r for (hw, w, arm, cap, engine), rs in groups.items()
            if engine == "vllm" and cap == 64 for r in rs}
    for (hw, w, arm, cap, engine), rs in sorted(groups.items()):
        if (
            sorted(r["rid"] for r in rs) != list(range(10))
            or len({r["source_sha256"] for r in rs}) != 1
        ):
            raise ValueError(f"Incomplete or duplicated native run: {hw}/{w}/{arm}")
        trace = [
            dict(
                rid=r["rid"], prompt_len=r["isl"], output_len=r["osl"], arrival_s=r["jan_arrival_s"]
            )
            for r in sorted(rs, key=lambda r: r["rid"])
        ]
        trace_sha256 = hashlib.sha256(
            json.dumps(trace, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if any(r["trace_sha256"] != trace_sha256 for r in rs):
            raise ValueError(f"Native Jan trace digest changed: {hw}/{w}/{arm}")
        if engine == "vllm":
            manifest = next(r for r in rs if r["rid"] == 0)
            cfg = manifest["vllm_config"]
            opts = cfg["engine_options"]
            receipt = manifest["allocation_receipt"]
            if (
                (cfg["engine"], cfg["world_size"], cfg["max_slots"], cfg["seed"], cfg["arrivals"])
                != ("vllm", 4, cap, 1234, "recorded")
                or cfg["trace_sha256"] != trace_sha256
                or cfg["vllm_version"] != manifest["runtime_packages"]["vllm"]
                or opts["revision"] != manifest["revision"]
                or opts["max_num_seqs"] != cap
                or opts["kv_cache_memory_bytes"] != 64 * 2048 * 4 * 36 * 8 * 128
                or opts["max_model_len"] != 2048
                or opts["tensor_parallel_size"] != 1
                or any(r["engine_sha256"] != cfg["runner_sha256"] for r in rs)
                or not receipt["eligible"] or receipt["contended_pids"]
            ):
                raise ValueError(f"vLLM schedule, configuration or allocation changed for {w}")
        if export_traces and w not in exported:
            export_traces.mkdir(parents=True, exist_ok=True)
            (export_traces / f"{w}.jsonl").write_text(
                "".join(json.dumps(t, separators=(",", ":")) + "\n" for t in trace)
            )
            exported.add(w)
        if hw == "a100":
            widths = Counter((r["decode_rank"], t) for r in rs for t in r["token_times_us"][1:])
            for r in rs:
                ref, _ = refs["G", w, r["rid"]]
                offset = next(
                    (i for i, (a, b) in enumerate(zip(r["token_ids"], ref)) if a != b), None
                )
                times = r["token_times_us"]
                # vLLM delivers token chunks. Members of a chunk share the host timestamp.
                if len(times) != r["osl"] or any(
                    b < a or (b == a and engine != "vllm") for a, b in zip(times, times[1:])
                ):
                    raise ValueError(f"Invalid GPU token timestamps in {hw}/{w}/{arm}")
                if engine == "vllm":
                    if (
                        offset != r["first_mismatch"]
                        or r["decode_rank"] != r["rid"] % 4
                        or r["scheduled_utc_ns"] > r["submitted_utc_ns"]
                        or r["submitted_utc_ns"] > r["first_token_utc_ns"]
                        or abs(times[0] / 1000 - r["first_ms"]) > 0.001
                        or abs(times[-1] / 1000 - r["last_ms"]) > 0.001
                    ):
                        raise ValueError(f"vLLM replica, host clock or output mismatch index changed for {w}")
                    if cap == 1:
                        parent = wide[w, r["rid"]]
                        index = next((i for i, (x, y) in enumerate(zip(r["token_ids"], parent["token_ids"]))
                                      if x != y), None)
                        if (
                            r["vllm64_i32_sha256"] != parent["output_i32_sha256"]
                            or r["vllm64_source_sha256"] != parent["source_sha256"]
                            or r["matches_64slot_vllm"] != (index is None)
                            or r["first_vllm64_mismatch"] != index
                        ):
                            raise ValueError(f"vLLM one-sequence comparison changed for {w}/{r['rid']}")
                    continue
                batch = [widths[r["decode_rank"], t] for t in times[1:]]
                if (
                    offset,
                    batch[offset - 1] if offset else None,
                    max(batch[:offset], default=None) if offset is not None else None,
                ) != (
                    r["first_mismatch"],
                    r["decode_batch_at_mismatch"],
                    r["max_decode_batch_through_mismatch"],
                ):
                    raise ValueError(
                        f"GPU decode cohort disagrees with saved timestamps in {hw}/{w}/{arm}"
                    )
        p = params[w]
        row = dict(
            hardware=hw,
            engine=engine,
            matches_vllm64=sum(r["matches_64slot_vllm"] for r in rs)
            if engine == "vllm" and cap == 1 else None,
            workload=w,
            placement=arm,
            decode_slots_per_gpu=cap,
            offered=10,
            completed=10,
            exact=sum(r["exact"] for r in rs),
            fixed_ttft_ms=p["ttft"],
            fixed_tpot_ms=p["tpot"],
            native_source_sha256=rs[0]["source_sha256"],
            **observed_rates(rs, p["osl"]),
        )
        for label, observations in (
            ("all", rs),
            (
                "exact",
                [r if r["exact"] else dict(rid=r["rid"], ttft_ms=None, tpot_ms=None) for r in rs],
            ),
        ):
            point, _ = summarize(observations, p["ttft"], p["tpot"])
            for field in (
                "slo_passes",
                "joint90_ttft_ms",
                "joint90_tpot_ms",
                "pair_passes",
            ):
                row[label + "_" + field] = point[field]
        yield row


def candidates(native, matched):
    rows = []
    for r in native:
        exact = bool(r["exact_joint90_ttft_ms"])
        metric = "exact" if exact else "all"
        mode = MODES[1] if r["decode_slots_per_gpu"] == 1 else MODES[0]
        if r["engine"] == "vllm":
            mode = VLLM_SINGLE if r["decode_slots_per_gpu"] == 1 else VLLM
        rows.append(
            dict(
                workload=r["workload"],
                hardware=r["hardware"],
                mode=mode,
                placement=r["placement"],
                parity_qualified=exact,
                matches=int(r["exact"]),
                matches_64slot_vllm=r["matches_vllm64"],
                fixed_passes=int(r["exact_slo_passes"]),
                timing_slo_passes=int(r["all_slo_passes"]),
                ttft_ms=float(r[metric + "_joint90_ttft_ms"]),
                tpot_ms=float(r[metric + "_joint90_tpot_ms"]),
                timing_ttft_ms=float(r["all_joint90_ttft_ms"]),
                timing_tpot_ms=float(r["all_joint90_tpot_ms"]),
                exact_ttft_ms=r["exact_joint90_ttft_ms"],
                exact_tpot_ms=r["exact_joint90_tpot_ms"],
                decode_slots_per_gpu=r["decode_slots_per_gpu"],
                makespan_s=r["makespan_s"],
                completed_rps=r["completed_rps"],
                output_tokens_per_s=r["output_tokens_per_s"],
                timing_slo_goodput_rps=r["all_slo_passes"] / r["makespan_s"],
                exact_slo_goodput_rps=r["exact_slo_passes"] / r["makespan_s"],
                origin="native-pd-requests.jsonl.gz",
                source_sha256=r["native_source_sha256"],
            )
        )
    for r in matched:
        if r["slots"] not in ("GGGG", "TTTT") or r["architecture"] not in (
            "direct",
            "split-draft",
        ):
            continue
        if r["origin"] != ("ablation" if r["mode"] == "ar" else "matrix"):
            continue
        if int(r["offered"]) != 10 or not r["native_joint90_ttft_ms"]:
            continue
        # All homogeneous pinned outputs in this experiment match the native oracle;
        # their token-qualified and timing-only scores therefore coincide.
        if int(r["native_matches"]) != 10:
            raise ValueError("A homogeneous pinned run needs a separate timing-only score.")
        rows.append(
            dict(
                workload=r["workload"],
                hardware="a100" if r["slots"][0] == "G" else "v6e",
                mode=MODES[2] if r["mode"] == "ar" else r["mode"].upper(),
                placement=r["architecture"],
                parity_qualified=True,
                matches=int(r["native_matches"]),
                matches_64slot_vllm=None,
                fixed_passes=int(r["native_fixed_slo_passes"]),
                timing_slo_passes=int(r["native_fixed_slo_passes"]),
                ttft_ms=float(r["native_joint90_ttft_ms"]),
                tpot_ms=float(r["native_joint90_tpot_ms"]),
                timing_ttft_ms=float(r["native_joint90_ttft_ms"]),
                timing_tpot_ms=float(r["native_joint90_tpot_ms"]),
                exact_ttft_ms=float(r["native_joint90_ttft_ms"]),
                exact_tpot_ms=float(r["native_joint90_tpot_ms"]),
                decode_slots_per_gpu=None,
                makespan_s=float(r["makespan_s"]),
                completed_rps=float(r["completed_rps"]),
                output_tokens_per_s=float(r["output_tokens_per_s"]),
                timing_slo_goodput_rps=float(r["timing_slo_goodput_rps"]),
                exact_slo_goodput_rps=float(r["native_slo_goodput_rps"]),
                origin="matched-baselines.csv",
                source_sha256="",
            )
        )
    native_gpu = {
        (r["workload"], r["placement"]): r
        for r in rows if r["hardware"] == "a100" and r["mode"] == MODES[0]
    }
    vllm_gpu = {r["workload"]: r for r in rows if r["mode"] == VLLM}
    for row in rows:
        row["rps_vs_same_64slot_placement"] = ""
        row["rps_vs_64slot_vllm"] = ""
        if row["mode"] in (MODES[1], VLLM, VLLM_SINGLE):
            base = native_gpu[row["workload"], row["placement"]]
            row["rps_vs_same_64slot_placement"] = row["completed_rps"] / base["completed_rps"]
        if row["mode"] == VLLM_SINGLE:
            row["rps_vs_64slot_vllm"] = row["completed_rps"] / vllm_gpu[row["workload"]]["completed_rps"]
    return rows


def select(rows):
    selected = []
    for w, p in presets().items():
        for hw in HARDWARE:
            for mode in (*MODES, VLLM, VLLM_SINGLE):
                group = [
                    r for r in rows if (r["workload"], r["hardware"], r["mode"]) == (w, hw, mode)
                ]
                if not group:
                    continue
                if len({r["placement"] for r in group}) != len(group):
                    raise ValueError(f"Multiple repetitions for {w}/{hw}/{mode}")
                winner = min(
                    group,
                    key=lambda r: (
                        not r["parity_qualified"],
                        max(r["ttft_ms"] / p["ttft"], r["tpot_ms"] / p["tpot"]),
                        r["ttft_ms"],
                        r["tpot_ms"],
                        r["placement"],
                    ),
                )
                selected.append(
                    dict(
                        **winner,
                        offered=10,
                        jan_ttft_ms=p["ttft"],
                        jan_tpot_ms=p["tpot"],
                    )
                )
    return selected


def figure(rows, out, native_colocated=()):
    lookup = {(r["workload"], r["hardware"], r["mode"]): r for r in rows}
    order = [(hw, mode) for mode in MODES for hw in HARDWARE if mode != MODES[1] or hw == "a100"]
    ys = [9, 8.2, 7.2, 5.8, 5, 3.6, 2.8, 1.4, 0.6]
    industry = any(r["mode"] == VLLM for r in rows)
    single = any(r["mode"] == VLLM_SINGLE for r in rows)
    if industry:
        for r in native_colocated:
            lookup[r["workload"], "a100", "Frozen 4-coloc"] = r
        order = [("a100", VLLM), ("a100", "Frozen 4-coloc"), *order]
        ys = [11.2, 10.4, *ys]
        if single:
            order.insert(2, ("a100", VLLM_SINGLE))
            ys = [12, *ys]
    fig = plt.figure(figsize=(17.6, 8.0 if industry else 7.1), facecolor="white")
    panels = fig.add_gridspec(1, 3, left=0.114, right=0.986, bottom=0.265, top=0.755, wspace=0.14)
    fig.text(
        0.026,
        0.95,
        "Serving latency at 90% joint attainment",
        color="#162f3d",
        weight="bold",
        size=22,
    )
    fig.text(
        0.026,
        0.898,
        "First ten Jan arrivals  ·  four chips per run  ·  each TTFT and TPOT pair comes from one measured placement",
        color="#45616a",
        size=12,
    )
    for panel, (w, p) in enumerate(presets().items()):
        sub = panels[panel].subgridspec(1, 3, width_ratios=[1.15, 1, 0.54], wspace=0.15)
        x0 = panels[panel].get_position(fig).x0
        fig.text(
            x0,
            0.819,
            f"{w}   {p['isl']:,} in / {p['osl']:,} out  ·  {p['rate']:g}/s",
            weight="bold",
            size=12,
            color="#162f3d",
        )
        for col, (field, label) in enumerate(
            (
                ("ttft_ms", "TTFT (s, log)"),
                ("tpot_ms", "TPOT (ms)"),
                ("fixed_passes", "SLO / both / exact"),
            )
        ):
            ax = fig.add_subplot(sub[col])
            ax.set_ylim(0, max(ys) + 0.7)
            ax.set_yticks([])
            ax.set_title(label, fontsize=9.8, color="#45616a", pad=8)
            for side in ("left", "top", "right", "bottom"):
                ax.spines[side].set_visible(False)
            domain = [
                lookup[(w, hw, m)][field] / (1000 if col == 0 else 1)
                for hw, m in order
                if (w, hw, m) in lookup
            ]
            if col == 2:
                ax.set_xlim(0, 1)
                ax.set_xticks([])
            elif col == 0:
                ax.set_xscale("log")
                ax.xaxis.set_minor_locator(NullLocator())
                if domain:
                    low = math.floor(math.log10(min(domain)))
                    high = math.ceil(math.log10(max(domain)))
                    ticks = [10**i for i in range(low, high + 1)]
                    spread = max(1.0, math.log10(max(domain)) - math.log10(min(domain)))
                    ax.set_xlim(
                        min(domain) / 10 ** (0.1 * spread),
                        max(domain) * 10 ** (0.30 * spread),
                    )
                    ax.set_xticks([t for t in ticks if ax.get_xlim()[0] < t < ax.get_xlim()[1]])
                    ax.set_xticklabels(
                        [f"{t:g}" for t in ticks if ax.get_xlim()[0] < t < ax.get_xlim()[1]]
                    )
            else:
                ax.set_xlim(0, (max(domain) if domain else 1) * 1.32)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
            if col < 2:
                ax.tick_params(axis="x", labelsize=8.5, length=0, pad=5, colors="#536c72")
                ax.grid(axis="x", color="#dce5e3", lw=0.7, zorder=0)
            for separator in ((9.7, 6.5, 4.3, 2.1) if industry else (6.5, 4.3, 2.1)):
                ax.axhline(separator, color="#e2e8e7", lw=0.7, zorder=0)
            for y, (hw, mode) in zip(ys, order):
                row = lookup.get((w, hw, mode))
                if col == 0 and panel == 0:
                    ax.text(
                        -0.09,
                        y,
                        f"{mode}  ·  {'A100' if hw == 'a100' else 'v6e'}",
                        transform=ax.get_yaxis_transform(),
                        ha="right",
                        va="center",
                        color=COLORS[hw],
                        size=9.5,
                    )
                if not row:
                    if col == 2:
                        ax.text(0.5, y, "—", ha="center", va="center", color="#789299")
                    continue
                if col == 2:
                    ax.text(
                        0.5,
                        y,
                        f"{row['timing_slo_passes']} / {row['fixed_passes']} / {row['matches']}",
                        ha="center",
                        va="center",
                        size=9.5,
                        color=COLORS[hw],
                    )
                    continue
                val = row[field] / (1000 if col == 0 else 1)
                color = COLORS[hw]
                ax.plot(
                    val,
                    y,
                    marker="o",
                    mec=color,
                    mfc=color if row["parity_qualified"] else "white",
                    ms=5.3,
                    mew=1.1,
                    zorder=3,
                )
                text = f"{val:.2f}" if col == 0 and val < 10 else f"{val:.1f}"
                ax.annotate(
                    text,
                    (val, y),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    color=color,
                    size=8.4,
                    zorder=4,
                )
    notes = (
        "Of ten requests, SLO meets both Jan timing limits, both also matches frozen greedy, and exact matches greedy at any latency.",
        "Filled dots cover nine frozen-matching outputs. Open dots show timing only for a configuration with fewer than nine matches.",
        "Native P/D uses up to 64 A100 decode slots or batch-one queues on v6e. One-slot P/D repeats the selected A100 placement with one slot per decoder.",
        "The first two rows compare four colocated 64-slot A100 replicas. vLLM one slot holds the same KV memory while admitting one sequence per replica." if single else
        "The first two rows compare four colocated 64-slot A100 replicas. Other modes select the best joint threshold relative to Jan’s limits." if industry else
        "Each mode selects the placement minimizing the worse of TTFT / Jan’s TTFT limit and TPOT / 26 ms. The CSV gives placement IDs and exact bounds.",
    )
    for y, note in zip((0.173, 0.124, 0.075, 0.026), notes):
        fig.text(0.026, y, note, size=10, color="#37515a")
    fig.savefig(out / "measured-baselines.png", dpi=170, facecolor="white")
    plt.close(fig)


def plot_depths(rows, output):
    """Hold the whole-drafter A100 placement fixed while changing proposal depth."""
    trials = defaultdict(dict)
    for row in rows:
        if (row["slots"], row["architecture"]) != ("GGGG", "direct"):
            continue
        depth, mode, origin = int(row["depth"]), row["mode"], row["origin"]
        if (origin == "matrix") != (depth == 4) or (mode == "ssd" and depth != 4):
            continue
        if int(row["native_matches"]) != 10 or int(row["offered"]) != 10:
            raise ValueError(f"Depth comparison requires ten frozen matches: {row['source']}")
        group = trials[row["workload"], mode]
        if depth in group:
            raise ValueError(f"Duplicate depth {depth} for {row['workload']} {mode}")
        group[depth] = row

    params = presets()
    fig, panels = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    fig.subplots_adjust(left=.075, right=.975, bottom=.18, top=.74, wspace=.27, hspace=.20)
    fig.text(.075, .94, "How draft depth changes latency on four A100s",
             fontsize=20, weight="bold", color="#193544")
    fig.text(.075, .885, "Measured on the same whole-drafter placement and the first ten arrivals of each Jan workload.",
             fontsize=10.5, color="#4b616c")
    for col, (w, cfg) in enumerate(params.items()):
        sd = trials[w, "sd"]
        greedy, ssd = trials[w, "ar"][0], trials[w, "ssd"][4]
        depths = sorted(sd)
        if depths != [1, 2, 4, 5, 8, 10, 15, 20, 40]:
            raise ValueError(f"Incomplete nine-depth sweep for {w}: {depths}")
        panels[0, col].set_title(f"{w}    {cfg['isl']:,} in / {cfg['osl']:,} out",
                                 loc="left", fontsize=11, weight="bold", pad=9)
        for axis, key, divisor in zip(panels[:, col],
                                      ("native_joint90_ttft_ms", "native_joint90_tpot_ms"),
                                      (1000, 1), strict=True):
            axis.plot(depths, [float(sd[k][key]) / divisor for k in depths],
                      "o-", color="#147873", lw=2.2, ms=4.7, label="Ordinary SD")
            axis.axhline(float(greedy[key]) / divisor, color="#475864", lw=1.5,
                         ls="--", label="Frozen greedy")
            axis.plot(4, float(ssd[key]) / divisor, marker="D", ms=7,
                      ls="none", markerfacecolor="none", markeredgewidth=1.8, color="#a14b24", label="Next-round SSD at K=4")
            axis.set_xscale("log", base=2)
            axis.set_xlim(.84, 48)
            axis.set_ylim(bottom=0)
            axis.grid(axis="y", color="#d9e2e4", lw=.7)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(length=3, colors="#39505c", labelsize=9)
        panels[1, col].set_xticks(depths, [str(k) for k in depths])
    panels[0, 0].set_ylabel("TTFT (seconds)")
    panels[1, 0].set_ylabel("TPOT (ms/token)")
    fig.legend(*panels[0, 0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(.066, .862), frameon=False, ncol=3)
    fig.text(.52, .09, "Draft depth K (tokens)", ha="center", fontsize=10)
    fig.text(.075, .03, "Each point matched all ten frozen outputs. Each TTFT/TPOT pair covers the same nine or more requests within its run. Vertical scales vary by panel.",
             fontsize=9, color="#4b616c")
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--requests", type=input_path, default=RUNS / "serving/native-pd-requests.jsonl.gz")
    p.add_argument("--oracle", type=input_path, default=RUNS / "token-audits/exact-native.jsonl.gz")
    p.add_argument("--matched", type=input_path, default=RESULTS / "serving/matched-baselines.csv")
    p.add_argument("--out", type=Path, help="Write both scores and figures to this directory.")
    p.add_argument("--depth-plot", type=Path,
                   help="Plot the measured A/B/C draft-depth sweep from the matched table.")
    p.add_argument(
        "--export-traces",
        type=Path,
        help="Also write the three ten-request JSONL inputs for native replay.",
    )
    a = p.parse_args()
    if a.depth_plot:
        plot_depths(read(a.matched), a.depth_plot)
        return
    native = list(score_native(a.requests, a.oracle, a.export_traces))
    if sum(r["engine"] == "native" for r in native) != 27:
        raise ValueError("Expected 27 frozen native P/D configurations")
    industry = [r for r in native if r["engine"] == "vllm"]
    for cap in {r["decode_slots_per_gpu"] for r in industry}:
        if {r["workload"] for r in industry if r["decode_slots_per_gpu"] == cap} != set(presets()):
            raise ValueError(f"Incomplete {cap}-slot vLLM comparison across Jan workloads")
    all_rows = candidates(native, read(a.matched))
    rows = select(all_rows)
    if len(rows) != 27 + len(industry):
        raise ValueError("Missing workload/hardware/mode comparison")
    data_dir = a.out or RESULTS / "serving"
    data_dir.mkdir(parents=True, exist_ok=True)

    def key(r):
        return tuple(r[f] for f in ("workload", "hardware", "mode", "placement"))

    selected = {key(r) for r in rows}
    params = presets()
    for r in all_rows:
        w = params[r["workload"]]
        r.update(
            selected=key(r) in selected, offered=10, jan_ttft_ms=w["ttft"], jan_tpot_ms=w["tpot"]
        )
    fields = (
        "workload",
        "hardware",
        "mode",
        "placement",
        "selected",
        "offered",
        "matches",
        "timing_slo_passes",
        "fixed_passes",
        "parity_qualified",
        "ttft_ms",
        "tpot_ms",
        "jan_ttft_ms",
        "jan_tpot_ms",
        "timing_ttft_ms",
        "timing_tpot_ms",
        "exact_ttft_ms",
        "exact_tpot_ms",
        "decode_slots_per_gpu",
        "origin",
        "source_sha256",
        "makespan_s",
        "completed_rps",
        "output_tokens_per_s",
        "timing_slo_goodput_rps",
        "exact_slo_goodput_rps",
        "rps_vs_same_64slot_placement",
        "matches_64slot_vllm",
        "rps_vs_64slot_vllm",
    )
    write_table(
        data_dir / "measured-baselines.csv",
        ({k: r[k] for k in fields} for r in sorted(all_rows, key=key)),
    )
    native_colocated = [
        r for r in all_rows if (r["hardware"], r["mode"], r["placement"])
        == ("a100", MODES[0], "4-colocated")
    ]
    figure(rows, a.out or HERE / "figures" / "serving", native_colocated)


if __name__ == "__main__":
    main()
