"""Score four-chip physical serving on the first ten arrivals of each Jan trace.

Only complete runs matching all ten frozen outputs enter the heatmaps. Missing
and incorrect outputs stay in the joint denominator. Each latency minimum keeps
its companion bound in the table, so two different frontier points stay distinct.
"""

import argparse
from collections import defaultdict
import gzip
import itertools
import json
import math
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from experiment_paths import RESULTS, RUNS, input_path
from physical_serving import placement_check
from plot_joint import CASES, COLS, HERE, INK, MUTED, ROLES
from score import compare_homogeneous, observed_rates, summarize, write_table
from spec_replay import DRAFT_KV, TARGET_KV, arrival_trace, linear_flops_per_token

N = 10
SCHEDULER = "fcfs-pinned-batch1-one-prefill-buffer"
MODES = ("sd", "ssd")
PALETTE = LinearSegmentedColormap.from_list(
    "latency", ["#76a29c", "#adc8bf", "#e4eee7"]
)


def records(files):
    for path in files:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as src:
            for line in src:
                if line.strip():
                    yield path.name, json.loads(line)


def references(path):
    result = {}
    for _, r in records([path]):
        if r.get("kind") != "request" or r.get("mode") != "ar":
            continue
        if r.get("argmax") == "device" and r["target_device"] == "v6e":
            hw = "T"
        elif r.get("draft_impl") == "flash2" and r["target_device"].lower() == "a100":
            hw = "G"
        else:
            continue
        key = hw, r["workload"], r["rid"]
        if (
            r["seed"] != 1234 + r["rid"]
            or len(r["token_ids"]) != CASES[r["workload"]]["osl"]
        ):
            raise ValueError(f"Invalid frozen control {key}")
        if key in result and result[key] != r["token_ids"]:
            raise ValueError(f"Conflicting frozen controls for {key}")
        result[key] = r["token_ids"]
    return result


def placement(roles, col):
    p, d, v = roles
    if col == COLS[0]:
        return "direct", p + p + d + v
    return "split-draft", p + ("G" if col == COLS[1] else "T") + d + v


def placed_controls(path):
    by_chip = defaultdict(dict)
    arrivals = {w: arrival_trace(p)[:N] for w, p in CASES.items()}
    for _, r in records([path]):
        if (
            r.get("run_kind") == "physical-serving"
            and r.get("mode") == "ar"
            and r.get("architecture") in ("direct", "split-draft")
        ):
            p, _, _, v = r["role_chip_ids"]
            w, rid = r["workload"], r["rid"]
            if not (
                rid in range(N)
                and r["trace_n"] == N
                and r["batch_size"] == 1
                and r["scheduler"] == SCHEDULER
                and v == 3
                and p == (rid % 2 if r["architecture"] == "direct" else 0)
                and math.isclose(r["due_ms"], arrivals[w][rid], abs_tol=0.01)
            ):
                raise ValueError(f"Unexpected placement AR control {w}/{rid}")
            placement_check(by_chip[p, v], r)
    return by_chip


def audit(rows, refs, placed=None):
    groups = defaultdict(dict)
    arrivals = {w: arrival_trace(p)[:N] for w, p in CASES.items()}
    sources = defaultdict(set)
    for path, r in rows:
        if r.get("run_kind") != "physical-serving":
            raise ValueError(f"Expected a physical-serving record in {path}")
        w, arch, slots, mode = key = (
            r["workload"],
            r["architecture"],
            r["slots"],
            r["mode"].lower(),
        )
        rid = r["rid"]
        if not (
            rid in range(N)
            and w in CASES
            and mode in MODES
            and arch in ("direct", "split-draft")
            and len(slots) == 4
            and set(slots) <= {"G", "T"}
        ):
            raise ValueError(f"Unexpected run or request {key}/{rid}")
        if rid in groups[key]:
            raise ValueError(
                f"Duplicated measurement {key}/{rid}; score each repetition separately"
            )
        if (
            r["isl"] != CASES[w]["isl"]
            or r["osl"] != CASES[w]["osl"]
            or r["seed"] != 1234 + rid
        ):
            raise ValueError(f"Jan shape or prompt seed differs {key}/{rid}")
        due, first, last = (float(r[k]) for k in ("due_ms", "first_ms", "last_ms"))
        if r["scheduler"] != SCHEDULER or r["trace_n"] != N or r["batch_size"] != 1:
            raise ValueError(f"Trace length or scheduler differs {key}/{rid}")
        expected_ids = [rid % 2, 2, 2, 3] if arch == "direct" else [0, 1, 2, 3]
        if r["role_chip_ids"] != expected_ids:
            raise ValueError(f"Physical role allocation differs {key}/{rid}")
        if not (
            0 <= r["accepted"] <= r["proposed"] and 0 <= r["hits"] <= r["forecasts"]
        ):
            raise ValueError(f"Inconsistent draft counts {key}/{rid}")
        if mode == "sd" and r["forecasts"]:
            raise ValueError(f"Ordinary SD ran a forecast {key}/{rid}")
        decode = float(r["decode_start_ms"])
        if not due <= first <= decode <= last:
            raise ValueError(f"Decode clock ordering failed {key}/{rid}")
        ttft, tpot = first - due, (last - first) / (r["osl"] - 1)
        raw = (r["ttft_ms"], r["tpot_ms"], due)
        expected = (ttft, tpot, arrivals[w][rid])
        if (
            not all(
                math.isclose(a, b, rel_tol=1e-8, abs_tol=0.01)
                for a, b in zip(raw, expected)
            )
            or min(ttft, tpot) < 0
        ):
            raise ValueError(
                f"Arrival or latency disagrees with wall timestamps {key}/{rid}"
            )
        if r["target_kv_bytes"] != TARGET_KV * r["isl"] or r["draft_kv_bytes"] != (
            DRAFT_KV * r["isl"] if arch == "split-draft" else 0
        ):
            raise ValueError(f"Incorrect physical KV payload size {key}/{rid}")
        vref = refs.get((slots[-1], w, rid))
        pref = refs.get((slots[expected_ids[0]], w, rid))
        ids = r["token_ids"]
        exact = ids == vref if vref is not None else None
        # Keep independently scored verifier parity even when a runner used a
        # different reference for hybrid KV. Both matches appear in the table.
        difference = None
        if exact is False:
            difference = next(
                (i for i, (a, b) in enumerate(zip(ids, vref)) if a != b),
                min(len(ids), len(vref)),
            )
        flag = r.get("matches_reference")
        disagreement = flag is not None and exact is not None and flag != exact
        native_exact = exact
        if placed is not None:
            p, _, _, v = r["role_chip_ids"]
            control = placement_check(placed.get((p, v), {}), r)
            exact = control.get("matches_placement_ar")
            difference = control.get("placement_ar_first_difference")
        groups[key][rid] = dict(
            rid=rid,
            ttft_ms=ttft,
            tpot_ms=tpot,
            exact=exact,
            native_exact=native_exact,
            prefill_exact=ids == pref if pref is not None else None,
            disagreement=disagreement,
            first_difference=difference,
            due_ms=due,
            decode=decode,
            last_ms=last,
            first_to_decode_ms=decode - first,
            active_decode_ms_per_token=(last - decode) / (r["osl"] - 1),
            proposed=r["proposed"],
            accepted=r["accepted"],
            forecasts=r["forecasts"],
            hits=r["hits"],
            target_prefill_ms=r["target_prefill_ms"],
            draft_prefill_ms=r["draft_prefill_ms"],
            target_kv_ms=r["target_kv_ms"],
            draft_kv_ms=r["draft_kv_ms"],
        )
        sources[key].add(r.get("source_file", path))
    for key, group in groups.items():
        previous_last = 0.0
        for rid, r in sorted(group.items()):
            if r["decode"] < previous_last:
                raise ValueError(f"Pinned decode lane overlaps {key}/{rid}")
            previous_last = r["last_ms"]
    return groups, sources


def resource_cost(rs, workload, makespan_s):
    """Useful dense work per measured second. The decode lane includes stalls and RPC."""
    fields = (
        "reserved_chip_s",
        "decode_lane_busy_pct",
        "target_prefill_linear_tflops",
        "draft_prefill_linear_tflops",
        "target_decode_linear_tflops",
        "draft_decode_linear_tflops",
    )
    if len(rs) != N:
        return dict.fromkeys(fields, "")
    wall = makespan_s * 1000
    decode = sum(r["last_ms"] - r["decode"] for r in rs)
    if not 0 < decode <= wall:
        raise ValueError("Pinned decode lane exceeds the measured serving interval")
    p = CASES[workload]
    cost = dict(
        reserved_chip_s=4 * wall / 1000, decode_lane_busy_pct=100 * decode / wall
    )
    for model in ("target", "draft"):
        flops = linear_flops_per_token(model)
        prefill = sum(r[model + "_prefill_ms"] for r in rs)
        tokens = (
            N * (p["osl"] - 1) if model == "target" else sum(r["proposed"] for r in rs)
        )
        cost[model + "_prefill_linear_tflops"] = flops * N * p["isl"] / (prefill * 1e9)
        cost[model + "_decode_linear_tflops"] = flops * tokens / (decode * 1e9)
    return cost


def scores(groups, sources):
    # Retain unmeasured configurations in the coverage table.
    expected = {
        (*placement(row, col), m)
        for row, col, m in itertools.product(ROLES, COLS, MODES)
    }
    summary, frontiers = [], []
    for w in CASES:
        for arch, slots, mode in sorted(expected | {key[1:] for key in groups}):
            key = w, arch, slots, mode
            results = groups.get(key, {})
            rs = list(results.values())
            wrong = sum(r["exact"] is False for r in rs)
            unknown = sum(r["exact"] is None for r in rs)
            conflicts = sum(r["disagreement"] for r in rs)
            if not rs:
                status = "unmeasured"
            elif wrong:
                status = "token mismatch"
            elif unknown or conflicts:
                status = "unverified"
            elif len(rs) < N:
                status = "incomplete"
            else:
                status = "measured"
            # Every missing or incorrect request stays in the denominator. The
            # public heatmap requires full greedy equivalence on all ten.
            samples = [
                results[i]
                if i in results and results[i]["exact"] is True
                else dict(rid=i, ttft_ms=None, tpot_ms=None)
                for i in range(N)
            ]
            metrics, curve = summarize(samples, CASES[w]["ttft"], CASES[w]["tpot"])
            label = dict(
                workload=w,
                architecture=arch,
                slots=slots,
                mode=mode.upper(),
                status=status,
            )
            raw_pass = sum(
                r["ttft_ms"] <= CASES[w]["ttft"] and r["tpot_ms"] <= CASES[w]["tpot"]
                for r in rs
            )
            bounds = {
                k: ""
                for k in ("min_ttft_ms", "at_tpot_ms", "min_tpot_ms", "at_ttft_ms")
            }
            for a, b in curve:
                passed = sum(
                    r["exact"] is True and r["ttft_ms"] <= a and r["tpot_ms"] <= b
                    for r in rs
                )
                if passed < 9:
                    raise ValueError(f"Incorrect joint bound for {key}")
                frontiers.append(
                    dict(**label, ttft_ms=a, tpot_ms=b, joint_passes=passed, offered=N)
                )
            if curve:
                lo_a, at_b = min(curve)
                lo_b, at_a = min((b, a) for a, b in curve)
                bounds = dict(
                    min_ttft_ms=lo_a, at_tpot_ms=at_b, min_tpot_ms=lo_b, at_ttft_ms=at_a
                )
            rates = observed_rates(rs if len(rs) == N else [], CASES[w]["osl"])
            span = rates["makespan_s"]
            summary.append(
                dict(
                    **label,
                    recorded=len(rs),
                    scheduler=SCHEDULER if rs else "",
                    planned_n=N,
                    offered=N if rs else 0,
                    token_matches=len(rs) - wrong - unknown,
                    token_mismatches=wrong,
                    unverified=unknown,
                    mismatch_rid_token_index=";".join(
                        f"{r['rid']}:{r['first_difference']}"
                        for r in sorted(rs, key=lambda x: x["rid"])
                        if r["exact"] is False
                    ),
                    reported_parity_conflicts=conflicts,
                    target_prefill_ref_matches=sum(
                        r["prefill_exact"] is True for r in rs
                    ),
                    source_files=";".join(sorted(sources.get(key, set()))),
                    raw_slo_passes=raw_pass if rs else "",
                    **rates,
                    timing_slo_goodput_rps=raw_pass / span if span else "",
                    exact_slo_goodput_rps=metrics["slo_passes"] / span if span and not unknown else "",
                    **resource_cost(rs, w, span),
                    **{
                        "median_" + field: median(r[field] for r in rs) if rs else ""
                        for field in (
                            "first_to_decode_ms",
                            "active_decode_ms_per_token",
                        )
                    },
                    **{
                        field: sum(r[field] for r in rs) if rs else ""
                        for field in ("proposed", "accepted", "forecasts", "hits")
                    },
                    **{
                        "mean_" + field: sum(r[field] for r in rs) / len(rs)
                        if rs
                        else ""
                        for field in ("target_kv_ms", "draft_kv_ms")
                    },
                    **{
                        k: v if rs or k.endswith("_limit_ms") else ""
                        for k, v in metrics.items()
                        if k not in ("offered", "completed")
                    },
                    **bounds,
                )
            )
    compare_homogeneous(summary, "token_matches")
    return summary, frontiers


def figures(rows, out, full, placed=False):
    ix = {(r["workload"], r["architecture"], r["slots"], r["mode"]): r for r in rows}
    homogeneous = [
        h
        for h in ("G", "T")
        if any(r["slots"] == h * 4 and r["recorded"] for r in rows)
    ]
    compact = bool(homogeneous) and not full
    if compact:
        # Each row has a single hardware and mode. Both columns use that hardware.
        roles = [(h * 3, (m,)) for h in homogeneous for m in ("SD", "SSD")]
        cols = ["Together", "Split drafter"]
        yticks = [f"{'A100' if r[0] == 'G' else 'v6e'}  {m[0]}" for r, m in roles]
    else:
        roles = [(r, ("SD", "SSD")) for r in ROLES]
        cols = COLS
        yticks = [" / ".join(r) for r in ROLES]
    for metric, title, unit, divisor in (
        ("ttft", "time to first token", "s", 1000),
        ("tpot", "time per output token", "ms/token", 1),
    ):
        fig, axs = plt.subplots(1, 3, figsize=(13.5, 5.7 if compact else 8))
        fig.subplots_adjust(
            left=0.125,
            right=0.98,
            top=0.75 if compact else 0.77,
            bottom=0.26 if compact else 0.19,
            wspace=0.15,
        )
        fig.suptitle(
            f"{'Placement-greedy' if placed else 'Measured'} {title} at 90% joint attainment",
            x=0.035,
            y=0.97,
            ha="left",
            fontsize=20,
            weight="bold",
            color=INK,
        )
        fig.text(
            0.035,
            0.87 if compact else 0.895,
            f"Values in {unit}  •  first ten arrivals at Jan’s rate  •  "
            "each bound has a companion threshold met by the same nine requests",
            color=MUTED,
            fontsize=11,
        )
        for ax, (w, p) in zip(axs, CASES.items()):
            cells = {}
            for i, (row, modes) in enumerate(roles):
                for j, col in enumerate(cols):
                    column = COLS[1 if row[0] == "G" else 2] if compact and j else col
                    arch, slots = placement(row, column)
                    cells[i, j] = [ix[w, arch, slots, m] for m in modes]
            values = {}
            for loc, modes in cells.items():
                eligible = [
                    r[f"min_{metric}_ms"] / divisor
                    for r in modes
                    if r["status"] == "measured"
                ]
                if eligible:
                    values[loc] = round(min(eligible), 2)
            ranks = sorted(set(values.values()))
            for (i, j), modes in cells.items():
                value = values.get((i, j))
                if value is not None:
                    face = PALETTE(ranks.index(value) / max(1, len(ranks) - 1))
                elif any(r["status"] == "token mismatch" for r in modes):
                    face = "#f1c9ba"
                elif any(r["status"] == "unverified" for r in modes):
                    face = "#eee0c5"
                else:
                    face = "#eef0f0"
                ax.add_patch(
                    Rectangle(
                        (j - 0.5, i - 0.5),
                        1,
                        1,
                        facecolor=face,
                        edgecolor="white",
                        lw=2,
                    )
                )
                if not any(r["recorded"] for r in modes):
                    ax.text(j, i, "—", ha="center", va="center", color="#859499")
                    continue
                for r, dy in zip(modes, (0,) if compact else (-0.2, 0.2)):
                    status = r["status"]
                    bold = False
                    if status == "measured":
                        number = round(r[f"min_{metric}_ms"] / divisor, 2)
                        label = f"{number:,.2f}"
                        if placed and r["native_token_matches"] < r["recorded"]:
                            label += "†"
                        bold = not compact and number == value
                    elif status == "token mismatch":
                        label = f"{r['token_matches']}/{r['recorded']} exact"
                    elif status == "incomplete":
                        label = f"{r['recorded']}/{N} run"
                    elif status == "unmeasured":
                        label = "—"
                    else:
                        label = "AR pending" if placed else "unverified"
                    ax.text(
                        j,
                        i + dy,
                        label if compact else f"{r['mode']}  {label}",
                        ha="center",
                        va="center",
                        color=INK,
                        fontsize=12 if compact else 9,
                        weight="bold" if bold else "normal",
                    )
            ax.set(xlim=(-0.5, len(cols) - 0.5), ylim=(len(roles) - 0.5, -0.5))
            ax.set_xticks(range(len(cols)), cols, fontsize=9)
            ax.set_yticks(range(len(roles)), yticks if ax is axs[0] else [], fontsize=9)
            panel_title = (
                f"{w}   {p['isl']:,} in / {p['osl']:,} out  ·  {p['rate']:g}/s"
            )
            if not compact:
                if placed:
                    valid = sum(
                        all(r["status"] == "measured" for r in modes)
                        for modes in cells.values()
                    )
                    panel_title += (
                        f"\n{valid}/{len(cells)} match placement AR in both modes"
                    )
                else:
                    complete = sum(
                        all(r["recorded"] == N for r in modes)
                        for modes in cells.values()
                    )
                    panel_title += f"\n{complete}/{len(cells)} tested in both modes"
            ax.set_title(
                panel_title, fontsize=11.4, pad=10, loc="left", weight="bold", color=INK
            )
            ax.tick_params(length=0, pad=6)
            for spine in ax.spines.values():
                spine.set_visible(False)
        if compact:
            positions = (0.145, 0.085, 0.03)
            notes = (
                "Each row uses four chips of one hardware type. Together keeps draft prefill and decode on one chip. Split uses a dedicated draft-prefill chip.",
                "Darker cells rank faster within a workload. The TTFT and TPOT charts can select different joint threshold pairs.",
                "A dash marks an unmeasured run. Coral cells show how many outputs matched frozen greedy decoding.",
            )
        else:
            positions = (0.115, 0.073, 0.031)
            notes = (
                "Rows give target prefill / draft decode / target verify. Columns give draft prefill placement. G = A100. T = TPU v6e.",
                "Bold marks the faster eligible mode at the displayed precision. Darker cells rank faster within a workload.",
                "A dash marks an unmeasured run. A fraction labelled exact counts outputs matching frozen greedy decoding. Latency requires ten matches.",
            )
        if placed:
            notes = (
                notes[0],
                "Latency requires ten outputs matching greedy AR on the same prefill and verifier chips. † marks disagreement with verifier-native greedy.",
                "Darker ranks faster within a workload. AR pending = incomplete control coverage. A dash marks an unmeasured run.",
            )
        if all(r["recorded"] == N for r in rows):
            if placed:
                footer = f"All {len(rows)} runs used physical chips. Bold marks the faster mode in a cell. Darker shades rank faster within a workload."
            elif compact:
                footer = "Each displayed latency comes from ten measured outputs matching frozen greedy decoding."
            else:
                footer = f"All {len(rows)} runs used physical chips. Coral cells show how many outputs matched frozen greedy. Latency requires ten matches."
            notes = (*notes[:2], footer)
        for y, note in zip(positions, notes):
            fig.text(0.035, y, note, size=9.3, color=MUTED)
        prefix = "measured-full" if full else "measured"
        if placed:
            prefix = "measured-placement"
        fig.savefig(out / f"{prefix}-{metric}.png", dpi=160, facecolor="white")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "inputs", nargs="*", type=input_path, default=[RUNS / "token-audits/measured-requests.jsonl.gz"]
    )
    ap.add_argument("--oracle", type=input_path, default=RUNS / "token-audits/exact-native.jsonl.gz")
    ap.add_argument(
        "--placement-ar",
        type=input_path,
        help="score the full matrix against loaded AR on the same physical prefill/verifier chips",
    )
    ap.add_argument("--out", type=Path, help="Write both scores and figures to this directory.")
    ap.add_argument(
        "--full",
        action="store_true",
        help="display all four-chip placements; default figures compare homogeneous hardware",
    )
    opts = ap.parse_args()
    placed = placed_controls(opts.placement_ar) if opts.placement_ar else None
    groups, sources = audit(records(opts.inputs), references(opts.oracle), placed)
    if not groups:
        ap.error("no physical serving measurements supplied")
    rows, frontiers = scores(groups, sources)
    data_dir = opts.out or RESULTS / "token-audits"
    figure_dir = opts.out or HERE / "figures" / "token-audits"
    data_dir.mkdir(parents=True, exist_ok=True)
    if placed is not None:
        for r in rows:
            key = r["workload"], r["architecture"], r["slots"], r["mode"].lower()
            r["native_token_matches"] = sum(
                v["native_exact"] is True for v in groups.get(key, {}).values()
            )
            if r["recorded"] and r["recorded"] == r["unverified"]:
                for field in ("slo_passes", "slo_pct", "pair_passes"):
                    r[field] = ""
        if not any(
            r["status"] == "measured" and r["native_token_matches"] < N for r in rows
        ):
            return
        write_table(data_dir / "measured-placement-serving.csv", rows)
        write_table(data_dir / "measured-placement-frontiers.csv.gz", frontiers)
        figures(rows, figure_dir, True, placed=True)
        return
    write_table(data_dir / "measured-serving.csv", rows)
    if frontiers:
        write_table(data_dir / "measured-frontiers.csv.gz", frontiers)
    else:
        with gzip.open(data_dir / "measured-frontiers.csv.gz", "wt", newline="") as f:
            f.write(
                "workload,architecture,slots,mode,status,ttft_ms,tpot_ms,joint_passes,offered\n"
            )
    figures(rows, figure_dir, opts.full)


if __name__ == "__main__":
    main()
