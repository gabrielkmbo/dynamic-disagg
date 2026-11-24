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

from plot_joint import CASES, COLS, HERE, INK, MUTED, ROLES
from score import summarize, write_table
from spec_replay import DRAFT_KV, TARGET_KV, arrival_trace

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


def audit(rows, refs):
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
        groups[key][rid] = dict(
            rid=rid,
            ttft_ms=ttft,
            tpot_ms=tpot,
            exact=exact,
            prefill_exact=ids == pref if pref is not None else None,
            disagreement=disagreement,
            first_difference=difference,
            decode=decode,
            last=last,
            first_to_decode_ms=decode - first,
            active_decode_ms_per_token=(last - decode) / (r["osl"] - 1),
            proposed=r["proposed"],
            accepted=r["accepted"],
            forecasts=r["forecasts"],
            hits=r["hits"],
            target_kv_ms=r["target_kv_ms"],
            draft_kv_ms=r["draft_kv_ms"],
        )
        sources[key].add(r.get("source_file", path))
    for key, group in groups.items():
        previous_last = 0.0
        for rid, r in sorted(group.items()):
            if r["decode"] < previous_last:
                raise ValueError(f"Pinned decode lane overlaps {key}/{rid}")
            previous_last = r["last"]
    return groups, sources


def scores(groups, sources):
    # Include the full matrix even if today's hardware allocation covers only TPU.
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
    return summary, frontiers


def cell(index, w, roles, col, metric, modes=MODES):
    arch, slots = placement(roles, col)
    rs = [index[w, arch, slots, m.upper()] for m in modes]
    eligible = [r for r in rs if r["status"] == "measured"]
    status = {r["status"] for r in rs}
    if eligible:
        other = "tpot" if metric == "ttft" else "ttft"
        r = min(
            eligible,
            key=lambda x: (x[f"min_{metric}_ms"], x[f"at_{other}_ms"], x["mode"]),
        )
        return r, r["mode"] + (
            " †"
            if "token mismatch" in status
            else (" only" if len(eligible) < len(modes) else "")
        )
    if "token mismatch" in status:
        return None, "Token mismatch"
    if "unverified" in status:
        return None, "Unverified"
    if "incomplete" in status:
        return None, f"Partial {max(r['recorded'] for r in rs)}/{N}"
    return None, "Unmeasured"


def figures(rows, out, full):
    ix = {(r["workload"], r["architecture"], r["slots"], r["mode"]): r for r in rows}
    measured_slots = {r["slots"] for r in rows if r["recorded"]}
    tpu = measured_slots == {"TTTT"} and not full
    roles, cols = (MODES, [COLS[0], COLS[2]]) if tpu else (ROLES, COLS)
    for metric in ("ttft", "tpot"):
        ttft = metric == "ttft"
        unit = "s" if ttft else "ms/token"
        divisor = 1000 if ttft else 1
        fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.7 if tpu else 8))
        fig.subplots_adjust(
            left=0.125,
            right=0.98,
            top=0.68 if tpu else 0.77,
            bottom=0.30 if tpu else 0.19,
            wspace=0.15,
        )
        fig.suptitle(
            f"Measured {'time to first token' if ttft else 'time per output token'} at 90% joint attainment",
            x=0.035,
            y=0.97,
            ha="left",
            fontsize=20,
            weight="bold",
            color=INK,
        )
        fig.text(
            0.035,
            0.84 if tpu else 0.895,
            ("First ten Jan arrivals at the published rate • lower is faster • "
             "each bound covers at least nine of the same ten requests")
            if tpu else (
                f"{'Seconds' if ttft else 'Milliseconds per output token'} • "
                "first ten arrivals at Jan’s rate • each bound has a companion "
                "threshold met by the same nine requests"
            ),
            color=MUTED,
            fontsize=11,
        )
        for ax, (w, p) in zip(axs, CASES.items()):
            cells = {
                (i, j): cell(ix, w, "TTT", c, metric, (r,))
                if tpu
                else cell(ix, w, r, c, metric)
                for i, r in enumerate(roles)
                for j, c in enumerate(cols)
            }
            vals = [
                r[f"min_{metric}_ms"] / divisor
                for r, _ in cells.values()
                if r is not None
            ]
            digits = 2
            ranks = sorted(set(round(v, digits) for v in vals))
            for (i, j), (r, label) in cells.items():
                if r is None:
                    face = {"Token mismatch": "#f1c9ba", "Unverified": "#eee0c5"}.get(
                        label, "#eef0f0"
                    )
                    txt = "—" if not tpu and label == "Unmeasured" else label
                else:
                    v = r[f"min_{metric}_ms"] / divisor
                    face = PALETTE(
                        ranks.index(round(v, digits)) / max(1, len(ranks) - 1)
                    )
                    txt = f"{v:,.{digits}f} {unit}"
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
                if not tpu and r is not None:
                    arch, slots = placement(roles[i], cols[j])
                    for mode, dy in zip(MODES, (-0.20, 0.20)):
                        result = ix[w, arch, slots, mode.upper()]
                        value = result["status"]
                        if value == "measured":
                            value = f"{result[f'min_{metric}_ms'] / divisor:,.2f}"
                        ax.text(
                            j, i + dy, f"{mode.upper()}  {value}", ha="center",
                            va="center", color=INK, fontsize=9,
                            weight="bold" if result is r else "normal",
                        )
                else:
                    ax.text(
                        j, i, txt, ha="center", va="center",
                        color="#859499" if txt == "—" else INK,
                        fontsize=(14 if r else 10) if tpu else 9,
                    )
            ax.set(xlim=(-0.5, len(cols) - 0.5), ylim=(len(roles) - 0.5, -0.5))
            ax.set_xticks(range(len(cols)), cols, fontsize=9)
            ax.set_yticks(
                range(len(roles)),
                [(r.upper() if tpu else " / ".join(r)) for r in roles]
                if ax is axs[0]
                else [],
            )
            ax.set_title(
                f"{w}   {p['isl']:,} in / {p['osl']:,} out  ·  {p['rate']:g}/s"
                + ("" if tpu else f"\n{len(vals)} of {len(cells)} placements measured"),
                fontsize=11.4,
                pad=10,
                loc="left",
                color=INK,
                weight="bold",
            )
            ax.tick_params(length=0, pad=6)
            for spine in ax.spines.values():
                spine.set_visible(False)
        if tpu:
            positions = (0.182, 0.117, 0.052)
            notes = (
                "All four chips are TPU v6e. Together uses one chip for draft prefill and decode. Split uses a dedicated chip for draft prefill.",
                "Darker cells rank faster within each workload. TTFT and TPOT can select different points on the joint frontier.",
                "GPU and mixed placements have no measurements in this run. Gray cells show missing or partial runs. Coral flags a token mismatch.",
            )
        else:
            positions = (0.115, 0.073, 0.031)
            notes = (
                "Rows give target prefill / draft decode / target verify. Columns give draft prefill placement. G = A100. T = TPU v6e.",
                f"Values in {unit}. Bold marks the faster measured mode. Darker cells rank faster within each workload.",
                "A dash marks an unmeasured placement. Each metric has its own companion threshold for joint 90% attainment.",
            )
        for y, note in zip(positions, notes):
            fig.text(0.035, y, note, size=9.3, color=MUTED)
        prefix = "measured-full" if full else "measured"
        fig.savefig(out / f"{prefix}-{metric}.png", dpi=160, facecolor="white")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "inputs", nargs="*", type=Path, default=[HERE / "measured-requests.jsonl.gz"]
    )
    ap.add_argument("--oracle", type=Path, default=HERE / "exact-native.jsonl.gz")
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument(
        "--full",
        action="store_true",
        help="display all GPU/TPU placements even in a homogeneous TPU-only sweep",
    )
    opts = ap.parse_args()
    groups, sources = audit(records(opts.inputs), references(opts.oracle))
    if not groups:
        ap.error("no physical serving measurements supplied")
    rows, frontiers = scores(groups, sources)
    opts.out.mkdir(parents=True, exist_ok=True)
    write_table(opts.out / "measured-serving.csv", rows)
    if frontiers:
        write_table(opts.out / "measured-frontiers.csv.gz", frontiers)
    else:
        with gzip.open(opts.out / "measured-frontiers.csv.gz", "wt", newline="") as f:
            f.write(
                "workload,architecture,slots,mode,status,ttft_ms,tpot_ms,joint_passes,offered\n"
            )
    figures(rows, opts.out, opts.full)


if __name__ == "__main__":
    main()
